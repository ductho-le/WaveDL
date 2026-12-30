"""
Vision Mamba: Efficient Visual Representation Learning with State Space Models
===============================================================================

Vision Mamba (Vim) adapts the Mamba selective state space model for vision tasks.
Provides O(n) linear complexity vs O(n²) for transformers, making it efficient
for long sequences and high-resolution images.

**Key Features**:
    - Bidirectional SSM for image understanding
    - O(n) linear complexity
    - Portable pure-PyTorch implementation; performance depends on hardware
    - Works for 1D (time-series) and 2D (images)

**Variants**:
    - mamba_1d: ~3.4M params for 1D time-series (alternative to TCN)
    - vim_tiny: ~6.6M params for 2D images
    - vim_small: ~51.1M params for 2D images
    - vim_base: ~201.4M params for 2D images

**Dependencies**:
    - PyTorch only; this module does not automatically dispatch to mamba-ssm

Reference:
    Zhu, L., et al. (2024). Vision Mamba: Efficient Visual Representation
    Learning with Bidirectional State Space Model. ICML 2024.
    https://arxiv.org/abs/2401.09417

Author: Ductho Le (ductho.le@outlook.com)
"""

import copy
import math
import warnings
from numbers import Integral
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from wavedl.models.base import (
    BaseModel,
    SpatialShape1D,
    SpatialShape2D,
    validate_dropout_rate,
)
from wavedl.models.registry import register_model


# Type alias for Mamba models (1D and 2D only)
SpatialShape = SpatialShape1D | SpatialShape2D

__all__ = [
    "Mamba1D",
    "Mamba1DBase",
    "MambaBlock",
    "VimBase",
    "VimSmall",
    "VimTiny",
    "VisionMambaBase",
]


# =============================================================================
# SELECTIVE SSM CORE (Pure PyTorch Implementation)
# =============================================================================

# Recommended maximum for this pure-PyTorch implementation
# For longer sequences, consider using the optimized mamba-ssm package
MAX_RECOMMENDED_SEQUENCE_LENGTH = 2048


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model (S6) - Core of Mamba.

    The key innovation is making the SSM parameters (B, C, Δ) input-dependent,
    allowing the model to selectively focus on or ignore inputs.

    This is a pure-PyTorch implementation with a stable associative scan.
    For long sequences, a separate implementation using the optimized
    mamba-ssm CUDA kernels may be faster; installing that package alone does
    not change this implementation.

    Args:
        d_model: Model dimension
        d_state: SSM state dimension (default: 16)
        d_conv: Local convolution width (default: 4)
        expand: Expansion factor for inner dimension (default: 2)
        chunk_size: Chunk size for the stable associative scan (default: 256).
            Controls the size of intermediate tensors for long sequences.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        chunk_size: int = 256,
    ):
        super().__init__()

        for param_name, param_val in (
            ("d_model", d_model),
            ("d_state", d_state),
            ("d_conv", d_conv),
            ("expand", expand),
            ("chunk_size", chunk_size),
        ):
            if (
                not isinstance(param_val, Integral)
                or isinstance(param_val, bool)
                or param_val <= 0
            ):
                raise ValueError(f"{param_name} must be a positive integer.")

        d_model = int(d_model)
        d_state = int(d_state)
        d_conv = int(d_conv)
        expand = int(expand)
        chunk_size = int(chunk_size)

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.chunk_size = chunk_size
        self._warned_long_seq = False
        self.register_buffer("scan_version", torch.tensor(2, dtype=torch.int64))

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Conv for local context
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )

        # SSM parameters (input-dependent)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)

        # Learnable SSM matrices
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        # Initialize dt_proj so softplus(dt_proj(dt_in)) spans log-uniform
        # [0.001, 0.1] at init (Gu & Dao, 2023), preventing excessive initial
        # decay that otherwise suppresses distant tokens/image borders.
        dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4
        dt_scale = 0.1
        with torch.no_grad():
            nn.init.uniform_(self.dt_proj.weight, -dt_scale, dt_scale)
            dt = torch.exp(
                torch.rand(
                    self.d_inner,
                    device=self.dt_proj.bias.device,
                    dtype=torch.float32,
                )
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_proj.bias.copy_(inv_dt.to(dtype=self.dt_proj.bias.dtype))
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32))
        )
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        version = state_dict.get(prefix + "scan_version")
        if version is None or version.numel() != 1 or version.item() != 2:
            error_msgs.append(
                f"{prefix} uses an unversioned or unsupported Mamba selective scan. "
                "Published legacy weights use a different numerical recurrence. "
                "Use the original WaveDL version for legacy inference/resume, or "
                "retrain with --fresh in this version. Weights cannot be migrated "
                "by adding a version marker."
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) input sequence

        Returns:
            y: (B, L, D) output sequence
        """
        _B, L, _D = x.shape

        # Warn once outside torch.compile traces for very long sequences
        if (
            not torch.compiler.is_compiling()
            and not self._warned_long_seq
            and L > MAX_RECOMMENDED_SEQUENCE_LENGTH
            and self.training
        ):
            self._warned_long_seq = True
            warnings.warn(
                f"Sequence length {L} > {MAX_RECOMMENDED_SEQUENCE_LENGTH}. "
                "This pure-PyTorch scan may be expensive; a separate implementation "
                "using mamba-ssm CUDA kernels may offer better performance.",
                UserWarning,
                stacklevel=2,
            )

        # Input projection and split
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # Each: (B, L, d_inner)

        # Conv for local context
        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]  # Causal
        x = x.transpose(1, 2)  # (B, L, d_inner)
        x = F.silu(x)

        # SSM parameters from input
        orig_dtype = x.dtype
        x_proj = self.x_proj(x)  # (B, L, d_state*2 + 1)
        dt_in = x_proj[:, :, :1]
        B_param = x_proj[:, :, 1 : self.d_state + 1]  # (B, L, d_state)
        C_param = x_proj[:, :, self.d_state + 1 :]  # (B, L, d_state)

        # Run discretization and associative scan in at least float32 so half/bf16
        # activations cannot overflow delta * B * x or quantize decay states.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scan_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
            x_scan = x.to(dtype=scan_dtype)
            delta = F.softplus(
                F.linear(
                    dt_in.to(dtype=scan_dtype),
                    self.dt_proj.weight.to(dtype=scan_dtype),
                    self.dt_proj.bias.to(dtype=scan_dtype)
                    if self.dt_proj.bias is not None
                    else None,
                )
            ).clamp(min=1e-6)
            B_scan = B_param.to(dtype=scan_dtype)
            C_scan = C_param.to(dtype=scan_dtype)
            A = -torch.exp(self.A_log.to(dtype=scan_dtype).clamp(max=20.0))
            D_scan = self.D.to(dtype=scan_dtype)

            # Use chunked scan when sequence exceeds chunk_size, direct scan otherwise
            if self.chunk_size < L:
                y = self._chunked_selective_scan(
                    x_scan, delta, A, B_scan, C_scan, D_scan
                )
            else:
                y = self._selective_scan_single(
                    x_scan, delta, A, B_scan, C_scan, D_scan
                )

        # Gating
        y = y.to(dtype=orig_dtype) * F.silu(z)

        # Output projection
        return self.out_proj(y)

    @staticmethod
    def _scan_states(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute ``h[t] = a[t] * h[t-1] + b[t]`` with zero initial state.

        Pair adjacent affine recurrences, scan the pairs, then recover the even
        positions. This associative scan uses O(L) work and O(log L) depth,
        without dividing by cumulative products that underflow for ordinary
        Mamba decay rates. All operations remain differentiable.
        """
        length = b.shape[1]
        if length == 0:
            raise ValueError("Selective scan requires a nonempty sequence.")
        if length == 1:
            # Keep a zero gradient for transition parameters at length one,
            # including distributed training where unused parameters matter.
            return b + a * 0.0

        pairs = length // 2
        a_even, a_odd = a[:, : 2 * pairs : 2], a[:, 1 : 2 * pairs : 2]
        b_even, b_odd = b[:, : 2 * pairs : 2], b[:, 1 : 2 * pairs : 2]
        odd_states = SelectiveSSM._scan_states(a_odd * a_even, b_odd + a_odd * b_even)
        even_states = torch.cat(
            [b[:, :1], b[:, 2::2] + a[:, 2::2] * odd_states[:, : (length - 1) // 2]],
            dim=1,
        )
        states = torch.stack([even_states[:, :pairs], odd_states], dim=2).flatten(1, 2)
        if length % 2:
            states = torch.cat([states, even_states[:, -1:]], dim=1)
        return states

    def _selective_scan_single(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
    ) -> torch.Tensor:
        """Stable associative scan for short sequences."""
        A_bar = torch.exp(delta.unsqueeze(-1) * A)
        BX = delta.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)
        h = self._scan_states(A_bar, BX)
        return (C.unsqueeze(2) * h).sum(-1) + D * x

    @classmethod
    def _scan_chunk(
        cls,
        x_chunk: torch.Tensor,
        delta_chunk: torch.Tensor,
        A: torch.Tensor,
        B_chunk: torch.Tensor,
        C_chunk: torch.Tensor,
        D: torch.Tensor,
        h_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one associative-scan chunk and return ``(y_chunk, final_state)``."""
        A_bar = torch.exp(delta_chunk.unsqueeze(-1) * A)
        BX = delta_chunk.unsqueeze(-1) * B_chunk.unsqueeze(2) * x_chunk.unsqueeze(-1)
        # Fold the previous chunk's final state into this chunk's first input
        # contribution, then apply the zero-state associative scan.
        BX = torch.cat(
            [BX[:, :1] + A_bar[:, :1] * h_state.unsqueeze(1), BX[:, 1:]],
            dim=1,
        )
        h = cls._scan_states(A_bar, BX)
        y_chunk = (C_chunk.unsqueeze(2) * h).sum(-1) + D * x_chunk
        return y_chunk, h[:, -1]

    def _chunked_selective_scan(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
    ) -> torch.Tensor:
        """Scan bounded chunks with gradient checkpointing to cap peak VRAM."""
        batch_size, seq_len, d_inner = x.shape
        if seq_len == 0:
            raise ValueError("Selective scan requires a nonempty sequence.")
        state_dtype = torch.promote_types(x.dtype, A.dtype)
        h_state = torch.zeros(
            batch_size, d_inner, self.d_state, device=x.device, dtype=state_dtype
        )
        use_ckpt = (
            seq_len > self.chunk_size
            and torch.is_grad_enabled()
            and not torch.onnx.is_in_onnx_export()
        )
        y_chunks = []
        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            x_chunk = x[:, start:end]
            delta_chunk = delta[:, start:end]
            B_chunk = B[:, start:end]
            C_chunk = C[:, start:end]
            if use_ckpt:
                y_chunk, h_state = grad_checkpoint(
                    self._scan_chunk,
                    x_chunk,
                    delta_chunk,
                    A,
                    B_chunk,
                    C_chunk,
                    D,
                    h_state,
                    use_reentrant=False,
                )
            else:
                y_chunk, h_state = self._scan_chunk(
                    x_chunk, delta_chunk, A, B_chunk, C_chunk, D, h_state
                )
            y_chunks.append(y_chunk)
        return torch.cat(y_chunks, dim=1)


# =============================================================================
# MAMBA BLOCK
# =============================================================================


class MambaBlock(nn.Module):
    """
    Mamba Block with residual connection.

    Architecture:
        Input → Norm → SelectiveSSM → Residual
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand, chunk_size=chunk_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ssm(self.norm(x))


# =============================================================================
# BIDIRECTIONAL MAMBA (For Vision)
# =============================================================================


class BidirectionalMambaBlock(nn.Module):
    """
    Bidirectional Mamba Block for vision tasks.

    Processes sequence in both forward and backward directions
    to capture global context in images.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm_forward = SelectiveSSM(
            d_model, d_state, d_conv, expand, chunk_size=chunk_size
        )
        self.ssm_backward = SelectiveSSM(
            d_model, d_state, d_conv, expand, chunk_size=chunk_size
        )
        self.merge = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)

        # Forward pass
        y_forward = self.ssm_forward(x_norm)

        # Backward pass (flip, process, flip back)
        y_backward = self.ssm_backward(x_norm.flip(dims=[1])).flip(dims=[1])

        # Merge
        y = self.merge(torch.cat([y_forward, y_backward], dim=-1))

        return x + y


# =============================================================================
# MAMBA 1D (For Time-Series)
# =============================================================================


class Mamba1DBase(BaseModel):
    """
    Mamba for 1D time-series data.

    Alternative to TCN with theoretically infinite receptive field
    and linear complexity.
    """

    def __init__(
        self,
        in_shape: tuple[int],
        out_size: int,
        d_model: int = 256,
        n_layers: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout_rate: float = 0.1,
        chunk_size: int = 256,
        **kwargs,
    ):
        super().__init__(in_shape, out_size, **kwargs)

        if len(self.in_shape) != 1:
            raise ValueError(
                f"Mamba1D requires 1D input (L,), got {len(self.in_shape)}D"
            )
        for param_name, param_val in (
            ("d_model", d_model),
            ("n_layers", n_layers),
        ):
            if (
                not isinstance(param_val, Integral)
                or isinstance(param_val, bool)
                or param_val <= 0
            ):
                raise ValueError(
                    f"{param_name} must be a positive integer, got {param_val!r}"
                )
        dropout_rate = validate_dropout_rate(dropout_rate)

        self.d_model = int(d_model)
        self._warned_pos_len = False

        # Input projection
        self.input_proj = nn.Linear(1, self.d_model)

        # Positional encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.in_shape[0], self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Mamba blocks
        self.blocks = nn.ModuleList(
            [
                MambaBlock(self.d_model, d_state, d_conv, expand, chunk_size=chunk_size)
                for _ in range(int(n_layers))
            ]
        )

        # Final norm
        self.norm = nn.LayerNorm(self.d_model)

        # Regression head
        head_hidden = max(self.d_model // 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(head_hidden, out_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, L) input signal

        Returns:
            (B, out_size) regression output
        """
        _B, _C, L = x.shape

        # Validate positional encoding coverage (warn once outside torch.compile)
        pos_len = self.pos_embed.shape[1]
        if (
            not torch.compiler.is_compiling()
            and not self._warned_pos_len
            and pos_len < L
        ):
            self._warned_pos_len = True
            warnings.warn(
                f"Input length {L} exceeds pos_embed size "
                f"{pos_len} (from in_shape). "
                f"Positions beyond {pos_len} will have "
                f"no positional encoding.",
                UserWarning,
                stacklevel=2,
            )

        # Reshape to sequence
        x = x.transpose(1, 2)  # (B, L, 1)
        x = self.input_proj(x)  # (B, L, d_model)

        # Add positional encoding out-of-place to covered positions only;
        # positions beyond pos_embed length receive no encoding.
        if pos_len >= L:
            x = x + self.pos_embed[:, :L, :]
        else:
            x = torch.cat(
                [x[:, :pos_len, :] + self.pos_embed, x[:, pos_len:, :]],
                dim=1,
            )

        # Mamba blocks
        for block in self.blocks:
            x = block(x)

        # Global pooling (mean over sequence)
        x = x.mean(dim=1)  # (B, d_model)

        # Final norm and head
        x = self.norm(x)
        return self.head(x)

    @classmethod
    def get_default_config(cls) -> dict[str, Any]:
        return {
            "d_model": 256,
            "n_layers": 8,
            "d_state": 16,
            "d_conv": 4,
            "expand": 2,
            "dropout_rate": 0.1,
            "chunk_size": 256,
            **copy.deepcopy(getattr(cls, "_variant_defaults", {})),
        }


# =============================================================================
# VISION MAMBA (For 2D Images)
# =============================================================================


class VisionMambaBase(BaseModel):
    """
    Vision Mamba (Vim) for 2D images.

    Uses bidirectional SSM to capture global context efficiently.
    O(n) complexity instead of O(n²) for transformers.
    """

    def __init__(
        self,
        in_shape: tuple[int, int],
        out_size: int,
        patch_size: int = 16,
        d_model: int = 192,
        n_layers: int = 12,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout_rate: float = 0.1,
        chunk_size: int = 256,
        **kwargs,
    ):
        super().__init__(in_shape, out_size, **kwargs)

        if len(self.in_shape) != 2:
            raise ValueError(
                f"VisionMamba requires 2D input (H, W), got {len(self.in_shape)}D"
            )

        for param_name, param_val in (
            ("patch_size", patch_size),
            ("d_model", d_model),
            ("n_layers", n_layers),
        ):
            if (
                not isinstance(param_val, Integral)
                or isinstance(param_val, bool)
                or param_val <= 0
            ):
                raise ValueError(
                    f"{param_name} must be a positive integer, got {param_val!r}"
                )
        dropout_rate = validate_dropout_rate(dropout_rate)

        patch_size = int(patch_size)
        d_model = int(d_model)
        n_layers = int(n_layers)

        self.patch_size = patch_size
        self.d_model = d_model
        # Version 2 places cls_token at the sequence midpoint (Zhu et al., ICML 2024)
        # so both forward and backward SSM branches scan image patches into cls_token.
        # Legacy checkpoints without vim_version load with _cls_at_midpoint=False.
        self.register_buffer("vim_version", torch.tensor(2, dtype=torch.int64))
        self._cls_at_midpoint = True

        H, W = self.in_shape
        if patch_size > H or patch_size > W:
            raise ValueError(
                f"VisionMamba input shape ({H}, {W}) must be >= patch_size ({patch_size}) "
                f"along each axis."
            )
        h_rem, w_rem = H % patch_size, W % patch_size
        if h_rem != 0 or w_rem != 0:
            import warnings

            h_aligned = ((H + patch_size - 1) // patch_size) * patch_size
            w_aligned = ((W + patch_size - 1) // patch_size) * patch_size
            warnings.warn(
                f"Input shape ({H}, {W}) not divisible by patch_size "
                f"{patch_size}. Border pixels will be dropped "
                f"(H: {h_rem}, W: {w_rem}). Consider padding to "
                f"({h_aligned}, {w_aligned}).",
                UserWarning,
                stacklevel=2,
            )
        self.num_patches = (H // patch_size) * (W // patch_size)
        self.grid_size = (H // patch_size, W // patch_size)

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            1, d_model, kernel_size=patch_size, stride=patch_size
        )

        # CLS token for classification/regression
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Bidirectional Mamba blocks
        self.blocks = nn.ModuleList(
            [
                BidirectionalMambaBlock(
                    d_model, d_state, d_conv, expand, chunk_size=chunk_size
                )
                for _ in range(n_layers)
            ]
        )

        # Final norm
        self.norm = nn.LayerNorm(d_model)

        # Regression head
        head_hidden = max(d_model // 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(head_hidden, out_size),
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        ver_key = f"{prefix}vim_version"
        ver = state_dict.get(ver_key)
        has_vim_weights = (
            f"{prefix}cls_token" in state_dict or f"{prefix}pos_embed" in state_dict
        )
        inferred_legacy_v1 = ver is None and has_vim_weights
        err_before = len(error_msgs)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if len(error_msgs) == err_before:
            if inferred_legacy_v1:
                # Preserve bit-exact behavior for legacy VisionMamba checkpoints
                self._cls_at_midpoint = False
                self.vim_version.fill_(1)
                if ver_key in missing_keys:
                    missing_keys.remove(ver_key)
            elif ver is not None:
                self._cls_at_midpoint = ver.numel() == 1 and int(ver.item()) >= 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) input image

        Returns:
            (B, out_size) regression output
        """
        self.validate_input_shape(x, in_channels=1)
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (B, d_model, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, d_model)

        # Insert CLS token (midpoint in v2 so both causal & reverse scans reach CLS)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        if self._cls_at_midpoint:
            cls_idx = x.shape[1] // 2
            x = torch.cat([x[:, :cls_idx], cls_tokens, x[:, cls_idx:]], dim=1)
        else:
            cls_idx = 0
            x = torch.cat([cls_tokens, x], dim=1)

        if x.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(
                f"VisionMamba expected {self.num_patches} patches from in_shape={self.in_shape} "
                f"(patch_size={self.patch_size}), got {x.shape[1] - 1} patches."
            )

        # Add positional embedding
        x = x + self.pos_embed

        # Bidirectional Mamba blocks
        for block in self.blocks:
            x = block(x)

        # Extract CLS token
        cls_output = x[:, cls_idx]  # (B, d_model)

        # Final norm and head
        cls_output = self.norm(cls_output)
        return self.head(cls_output)

    @classmethod
    def get_default_config(cls) -> dict[str, Any]:
        return {
            "patch_size": 16,
            "d_model": 192,
            "n_layers": 12,
            "d_state": 16,
            "d_conv": 4,
            "expand": 2,
            "dropout_rate": 0.1,
            "chunk_size": 256,
            **copy.deepcopy(getattr(cls, "_variant_defaults", {})),
        }


# =============================================================================
# REGISTERED VARIANTS
# =============================================================================


@register_model("mamba_1d")
class Mamba1D(Mamba1DBase):
    """
    Mamba 1D: ~3.4M backbone parameters (for time-series regression).

    8 layers, 256 dim. Alternative to TCN for time-series.
    Pure PyTorch implementation.

    Example:
        >>> model = Mamba1D(in_shape=(4096,), out_size=3)
        >>> x = torch.randn(4, 1, 4096)
        >>> out = model(x)  # (4, 3)
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "d_model": 256,
        "n_layers": 8,
    }

    def __init__(self, in_shape: tuple[int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return f"Mamba1D(in_shape={self.in_shape}, out_size={self.out_size})"


@register_model("vim_tiny")
class VimTiny(VisionMambaBase):
    """
    Vision Mamba Tiny: ~6.6M backbone parameters.

    12 layers, 192 dim. For 2D images.
    Pure PyTorch implementation with O(n) complexity.

    Example:
        >>> model = VimTiny(in_shape=(224, 224), out_size=3)
        >>> x = torch.randn(4, 1, 224, 224)
        >>> out = model(x)  # (4, 3)
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "patch_size": 16,
        "d_model": 192,
        "n_layers": 12,
    }

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return f"VisionMamba_Tiny(in_shape={self.in_shape}, out_size={self.out_size})"


@register_model("vim_small")
class VimSmall(VisionMambaBase):
    """
    Vision Mamba Small: ~51.1M backbone parameters.

    24 layers, 384 dim. For 2D images.
    Pure PyTorch implementation with O(n) complexity.
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "patch_size": 16,
        "d_model": 384,
        "n_layers": 24,
    }

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return f"VisionMamba_Small(in_shape={self.in_shape}, out_size={self.out_size})"


@register_model("vim_base")
class VimBase(VisionMambaBase):
    """
    Vision Mamba Base: ~201.4M backbone parameters.

    24 layers, 768 dim. For 2D images.
    Pure PyTorch implementation with O(n) complexity.
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "patch_size": 16,
        "d_model": 768,
        "n_layers": 24,
    }

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return f"VisionMamba_Base(in_shape={self.in_shape}, out_size={self.out_size})"
