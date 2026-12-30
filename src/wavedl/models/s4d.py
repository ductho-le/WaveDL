"""
S4D: Diagonal Structured State Space Model for 1D Waveform Regression
======================================================================

Implements the S4D (Diagonal S4) model for learning long-range dependencies
in physical wave signals. The S4D kernel computes a diagonal state space
model (SSM) as a 1D convolution via FFT, yielding O(L log L) complexity
and full compatibility with torch.compile.

**Key Features**:
    - S4D-Lin kernel: diagonal SSM with HiPPO-LegS initialization and ZOH discretization
    - O(L log L) convolution via torch.fft (no recurrence at train time)
    - Fully vectorized: no Python loops over sequence length
    - Real/imag kernel parameterization (avoids complex parameter storage); FFT
      convolution uses ``torch.fft.rfft``/``irfft`` (depends on backend FFT support)
    - ONNX export falls back to causal depthwise ``F.conv1d`` with kernel length ``L``
      (exact parity, ``O(L^2 * d_model)`` complexity per layer — best for short/medium ``L``)
    - torch.compile-safe: no dynamic control flow

**Variants**:
    - s4d_small:  d_model=64,  n_layers=4, d_state=32  (~0.11M params)
    - s4d:        d_model=128, n_layers=6, d_state=64  (~0.66M params)
    - s4d_large:  d_model=256, n_layers=8, d_state=64  (~3.07M params)

**Note**: S4D is 1D-only. For 2D data use CNN, ResNet, or ViT.

References:
    Gu, A., et al. (2022). On the Parameterization and Initialization of
    Diagonal State Space Models. NeurIPS 2022.
    https://arxiv.org/abs/2206.11893

    Gu, A., et al. (2021). Efficiently Modeling Long Sequences with
    Structured State Spaces. ICLR 2022.
    https://arxiv.org/abs/2111.00396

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

from wavedl.models.base import BaseModel, validate_dropout_rate
from wavedl.models.registry import register_model


# =============================================================================
# S4D KERNEL
# =============================================================================


class S4DKernel(nn.Module):
    """
    Diagonal S4D-Lin kernel computed via FFT convolution.

    Implements the closed-form ZOH-discretized convolution kernel for a
    diagonal SSM:
        A_bar = exp(dt * A),   B_bar = (exp(dt * A) - 1) / A
        K[t]  = Re(sum_n C_n * B_bar_n * A_bar_n^t)

    where A = diag(A_0, ..., A_{N-1}) with HiPPO-LegS initialization:
        A_n = -1/2 + i*pi*n

    The full kernel is applied as a causal 1D FFT convolution in O(L log L)
    (falling back to direct causal ``F.conv1d`` of complexity ``O(L^2 * d_model)``
    during ONNX export).

    Complex parameters and ZOH arithmetic are represented as pairs of real
    tensors (real, imag) to avoid complex parameter storage issues on MPS/ONNX.

    Args:
        d_model: Number of channels (model dimension)
        d_state: Number of diagonal SSM states per channel
        dt_min: Minimum step size (log-uniformly sampled)
        dt_max: Maximum step size
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # Version 2 uses per-channel log_dt (d_model, 1) and ZOH B_bar scaling.
        # Legacy v1 checkpoints (absent s4d_version, log_dt shape (d_model, d_state))
        # load with _legacy_v1=True to preserve bit-exact legacy behavior.
        self.register_buffer("s4d_version", torch.tensor(2, dtype=torch.int64))
        self._legacy_v1 = False

        # Per-channel log step size (learnable), shape: (d_model, 1)
        log_dt = torch.rand(d_model, 1) * (
            math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

        # HiPPO-LegS initialization: A_n = -1/2 + i*pi*n
        # Shape: (d_state,)
        n = torch.arange(d_state, dtype=torch.float32)
        A_real = -0.5 * torch.ones(d_state)
        A_imag = math.pi * n
        # Store as learnable parameters (real and imag separately).
        # A_real is forced strictly negative in forward() to prevent
        # exponential growth of the SSM kernel (divergence -> NaN).
        self.A_real = nn.Parameter(A_real)  # (d_state,)
        self.A_imag = nn.Parameter(A_imag)  # (d_state,)

        # C parameters (complex, stored as real+imag)
        # Shape: (d_model, d_state)
        self.C_real = nn.Parameter(torch.randn(d_model, d_state) * 0.02)
        self.C_imag = nn.Parameter(torch.randn(d_model, d_state) * 0.02)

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
        ver_key = f"{prefix}s4d_version"
        log_dt_key = f"{prefix}log_dt"
        ver = state_dict.get(ver_key)
        inferred_legacy_v1 = ver is None and log_dt_key in state_dict
        explicit_legacy_v1 = (
            ver is not None and ver.numel() == 1 and int(ver.item()) < 2
        )
        explicit_v2 = ver is not None and ver.numel() == 1 and int(ver.item()) >= 2

        prev_log_dt_data = None
        prev_log_dt_grad = None
        prev_version = (
            int(self.s4d_version.item())
            if self.s4d_version.device.type != "meta" and self.s4d_version.numel() == 1
            else None
        )

        if inferred_legacy_v1 or explicit_legacy_v1:
            legacy_log_dt = state_dict.get(log_dt_key)
            if (
                legacy_log_dt is not None
                and legacy_log_dt.shape != self.log_dt.shape
                and legacy_log_dt.shape == (self.d_model, self.d_state)
            ):
                if (
                    self.log_dt.shape == (self.d_model, 1)
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    warnings.warn(
                        f"Resizing S4D parameter '{log_dt_key}' from "
                        f"{tuple(self.log_dt.shape)} to {tuple(legacy_log_dt.shape)} "
                        "for legacy v1 checkpoint compatibility while torch.distributed "
                        "is initialized. DDP gradient buckets were pre-allocated before "
                        "state_dict load; resume legacy v1 checkpoints on a single GPU "
                        "or retrain with --fresh.",
                        UserWarning,
                        stacklevel=2,
                    )
                prev_log_dt_data = self.log_dt.data
                prev_log_dt_grad = self.log_dt.grad
                self.log_dt.data = torch.empty_like(
                    legacy_log_dt,
                    device=self.log_dt.device,
                    dtype=self.log_dt.dtype,
                )
                if (
                    self.log_dt.grad is not None
                    and self.log_dt.grad.shape != self.log_dt.shape
                ):
                    self.log_dt.grad = None
        elif explicit_v2:
            v2_log_dt = state_dict.get(log_dt_key)
            if (
                v2_log_dt is not None
                and v2_log_dt.shape != self.log_dt.shape
                and v2_log_dt.shape == (self.d_model, 1)
            ):
                prev_log_dt_data = self.log_dt.data
                prev_log_dt_grad = self.log_dt.grad
                self.log_dt.data = torch.empty_like(
                    v2_log_dt,
                    device=self.log_dt.device,
                    dtype=self.log_dt.dtype,
                )
                if (
                    self.log_dt.grad is not None
                    and self.log_dt.grad.shape != self.log_dt.shape
                ):
                    self.log_dt.grad = None

        err_before = len(error_msgs)
        try:
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
        except Exception:
            if prev_log_dt_data is not None:
                self.log_dt.data = prev_log_dt_data
                self.log_dt.grad = prev_log_dt_grad
            if prev_version is not None:
                self.s4d_version.fill_(prev_version)
            raise
        if len(error_msgs) == err_before:
            if inferred_legacy_v1:
                self._legacy_v1 = True
                self.s4d_version.fill_(1)
                if ver_key in missing_keys:
                    missing_keys.remove(ver_key)
            elif explicit_legacy_v1:
                self._legacy_v1 = True
            elif explicit_v2:
                self._legacy_v1 = False
        else:
            if prev_log_dt_data is not None:
                self.log_dt.data = prev_log_dt_data
                self.log_dt.grad = prev_log_dt_grad
            if prev_version is not None:
                self.s4d_version.fill_(prev_version)

    # Maximum chunk size along L for kernel computation.
    # Limits peak intermediate memory to chunk_size * d_model * d_state * ~4 tensors.
    _KERNEL_CHUNK_SIZE: int = 1024

    @staticmethod
    def _compute_kernel_chunk(
        start: int,
        end: int,
        dA_real: torch.Tensor,
        dA_imag: torch.Tensor,
        C_r: torch.Tensor,
        C_i: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize one ``(chunk_len, d_model)`` block of the S4D kernel."""
        t = torch.arange(start, end, device=dA_real.device, dtype=dA_real.dtype)
        t = t.view(-1, 1, 1)  # (chunk_len, 1, 1)
        mag_t = (t * dA_real).exp()  # (chunk_len, d_model, d_state)
        cos_t = (t * dA_imag).cos()
        sin_t = (t * dA_imag).sin()
        # kernel_t = Re(sum_n C_eff_n * exp(dt * A_n)^t), where C_eff folds
        # ZOH B_bar in v2 (or uses raw C with B=1 for legacy v1 checkpoints).
        return (mag_t * (C_r * cos_t - C_i * sin_t)).sum(dim=-1)

    def forward(self, L: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Compute the S4D-Lin convolution kernel for sequence length L.

        Uses chunked computation (with gradient checkpointing during training
        for long sequences) to avoid retaining O(L * d_model * d_state) autograd
        intermediates when L is large.

        Returns:
            kernel: (d_model, L) real-valued convolution kernel
        """
        if L <= 0:
            raise ValueError(f"Sequence length L must be positive, got {L}.")
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        # Always synthesize the SSM kernel in at least float32: bfloat16/float16
        # quantizes integer indices t > 256/2048 and is unsupported by rfft.
        with torch.amp.autocast(device_type=self.log_dt.device.type, enabled=False):
            # Clamp log_dt to prevent exp() overflow/underflow during training
            dt = self.log_dt.to(dtype=work_dtype).clamp(-12.0, 4.0).exp()

            # Discretize: A_bar = exp(dt * A)
            # Use -abs(A_real).clamp(min=1e-4) instead of clamp(max=0) so poles
            # stay strictly stable without zero-gradient dead zones if A_real > 0.
            A_r = -self.A_real.to(dtype=work_dtype).abs().clamp(min=1e-4)
            A_i = self.A_imag.to(dtype=work_dtype)
            dA_real = dt * A_r
            dA_imag = dt * A_i

            # C coefficients (broadcast-ready)
            C_raw_r = self.C_real.to(dtype=work_dtype)  # (d_model, d_state)
            C_raw_i = self.C_imag.to(dtype=work_dtype)  # (d_model, d_state)
            if self._legacy_v1:
                C_r = C_raw_r.unsqueeze(0)
                C_i = C_raw_i.unsqueeze(0)
            else:
                # ZOH discretization: B_bar = (exp(dt * A) - 1) / A, computed in
                # real/imag arithmetic (MPS/ONNX safe). Using expm1 and half-angle
                # sin^2 avoids catastrophic cancellation for small dt * A.
                # ONNX opset 17 lacks aten::expm1, so use a Taylor fallback on export.
                half_sin = torch.sin(0.5 * dA_imag)
                if torch.onnx.is_in_onnx_export():
                    expm1_real = torch.where(
                        dA_real.abs() < 1e-4,
                        dA_real * (1.0 + 0.5 * dA_real + dA_real * dA_real / 6.0),
                        torch.exp(dA_real) - 1.0,
                    )
                else:
                    expm1_real = torch.expm1(dA_real)
                exp_m1_r = expm1_real * torch.cos(dA_imag) - 2.0 * half_sin * half_sin
                exp_m1_i = torch.exp(dA_real) * torch.sin(dA_imag)
                denom = (A_r * A_r + A_i * A_i).clamp(min=1e-12)
                B_r = (exp_m1_r * A_r + exp_m1_i * A_i) / denom
                B_i = (exp_m1_i * A_r - exp_m1_r * A_i) / denom
                C_r = (C_raw_r * B_r - C_raw_i * B_i).unsqueeze(0)
                C_i = (C_raw_r * B_i + C_raw_i * B_r).unsqueeze(0)

            chunk_size = self._KERNEL_CHUNK_SIZE
            seq_len = int(L)
            use_ckpt = (
                seq_len > chunk_size
                and torch.is_grad_enabled()
                and not torch.onnx.is_in_onnx_export()
            )
            kernel_chunks: list[torch.Tensor] = []

            for start in range(0, L, chunk_size):
                end = min(start + chunk_size, L)
                if use_ckpt:
                    chunk = grad_checkpoint(
                        self._compute_kernel_chunk,
                        start,
                        end,
                        dA_real,
                        dA_imag,
                        C_r,
                        C_i,
                        use_reentrant=False,
                    )
                else:
                    chunk = self._compute_kernel_chunk(
                        start, end, dA_real, dA_imag, C_r, C_i
                    )
                kernel_chunks.append(chunk)

            kernel = torch.cat(kernel_chunks, dim=0)  # (L, d_model)
            return kernel.permute(1, 0)  # (d_model, L)


# =============================================================================
# S4D LAYER
# =============================================================================


class S4DLayer(nn.Module):
    """
    S4D layer: SSM mixing + position-wise FFN with residual.

    Architecture:
        x → LayerNorm → S4D conv → GELU → Dropout
          → FFN (expand → GELU → contract) → + residual
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

        # SSM mixing (operates on sequence dim)
        self.kernel = S4DKernel(d_model, d_state)
        self.D = nn.Parameter(torch.ones(d_model))  # skip/feedthrough
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # FFN
        inner = d_model * expand
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model) — sequence-first format

        Returns:
            (B, L, d_model)
        """
        residual = x
        is_onnx = torch.onnx.is_in_onnx_export()
        L = int(x.shape[1]) if is_onnx else x.shape[1]

        # SSM mixing
        z = self.norm(x)  # (B, L, d_model)
        z = z.permute(0, 2, 1)  # (B, d_model, L)

        # Compute kernel and causal convolution in at least float32 (preserve float64;
        # FFT does not support bf16/non-pow2 fp16, and ONNX opset 17 lacks aten::fft_rfft).
        work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            k = self.kernel(L, dtype=work_dtype)  # (d_model, L)
            z_work = z.to(dtype=work_dtype)
            if is_onnx:
                y_work = F.conv1d(
                    F.pad(z_work, (L - 1, 0)),
                    k.flip(-1).unsqueeze(1),
                    groups=int(z_work.shape[1]),
                )
            else:
                # Pad FFT length to next power of 2 >= 2*L for optimal radix-2 FFT speed
                fft_len = 1 << (2 * L - 1).bit_length()
                k_f = torch.fft.rfft(k, n=fft_len)  # (d_model, fft_len//2 + 1)
                z_f = torch.fft.rfft(z_work, n=fft_len)  # (B, d_model, fft_len//2 + 1)
                y_f = k_f.unsqueeze(0) * z_f  # broadcast over batch
                y_work = torch.fft.irfft(y_f, n=fft_len)[..., :L]  # (B, d_model, L)
            y = (y_work + self.D.to(dtype=work_dtype).view(1, -1, 1) * z_work).to(
                dtype=z.dtype
            )

        y = y.permute(0, 2, 1)  # (B, L, d_model)
        y = self.act(y)
        y = self.dropout(y)
        y = self.out_proj(y)

        x = residual + y

        # FFN
        x = x + self.ffn(x)
        return x


# =============================================================================
# S4D BASE MODEL
# =============================================================================


class S4DBase(BaseModel):
    """
    S4D model for 1D regression.

    Architecture:
    1. Input projection (1 → d_model via Conv1d)
    2. N × S4D layers (SSM mixing + FFN)
    3. Global average pool
    4. Regression head
    """

    def __init__(
        self,
        in_shape: tuple[int],
        out_size: int,
        d_model: int,
        n_layers: int,
        d_state: int = 64,
        expand: int = 2,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        """
        Args:
            in_shape: (L,) input signal length
            out_size: Number of regression output targets
            d_model: Model (hidden) dimension
            n_layers: Number of S4D layers
            d_state: Number of SSM states per channel (default: 64)
            expand: FFN expansion factor (default: 2)
            dropout_rate: Dropout rate (default: 0.1)
        """
        super().__init__(in_shape, out_size, **kwargs)

        if len(self.in_shape) != 1:
            raise ValueError(
                f"S4D requires 1D input (L,), got {len(self.in_shape)}D. "
                "For 2D/3D data, use ResNet, EfficientNet, or Swin."
            )

        for param_name, param_val in (
            ("d_model", d_model),
            ("n_layers", n_layers),
            ("d_state", d_state),
            ("expand", expand),
        ):
            if (
                isinstance(param_val, bool)
                or not isinstance(param_val, Integral)
                or param_val <= 0
            ):
                raise ValueError(
                    f"{param_name} must be a positive integer, got {param_val!r}."
                )
        dropout_rate = validate_dropout_rate(dropout_rate)

        d_model = int(d_model)
        n_layers = int(n_layers)
        d_state = int(d_state)
        expand = int(expand)

        self.d_model = d_model
        self.n_layers = n_layers
        self.d_state = d_state

        # Input projection: (B, 1, L) → (B, d_model, L) → (B, L, d_model)
        self.input_proj = nn.Conv1d(1, d_model, kernel_size=1)

        # S4D layers
        self.layers = nn.ModuleList(
            [
                S4DLayer(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout_rate,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm_out = nn.LayerNorm(d_model)

        # Global aggregation + head
        head_hidden = max(d_model // 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(head_hidden, out_size),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    # Non-zero channel bias prevents all-zero h(t) on pre-arrival
                    # zero samples before layers[0].norm (LayerNorm) and avoids
                    # Layer-0 amplitude erasure (LayerNorm(w * x) == sign(x) * u).
                    nn.init.normal_(m.bias, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 1, L)

        Returns:
            Output tensor of shape (B, out_size)
        """
        # Input projection
        x = self.input_proj(x)  # (B, d_model, L)
        x = x.permute(0, 2, 1)  # (B, L, d_model)

        # S4D layers
        for layer in self.layers:
            x = layer(x)

        x = self.norm_out(x)  # (B, L, d_model)

        # Global average pool over sequence
        x = x.mean(dim=1)  # (B, d_model)

        return self.head(x)  # (B, out_size)

    @classmethod
    def get_default_config(cls) -> dict[str, Any]:
        return {
            "d_model": 128,
            "n_layers": 6,
            "d_state": 64,
            "expand": 2,
            "dropout_rate": 0.1,
            **copy.deepcopy(getattr(cls, "_variant_defaults", {})),
        }


# =============================================================================
# REGISTERED MODEL VARIANTS
# =============================================================================


@register_model("s4d_small")
class S4DSmall(S4DBase):
    """
    S4D-Small: Lightweight diagonal SSM for 1D waveform regression.

    ~0.11M parameters. d_model=64, n_layers=4, d_state=32.

    Recommended for:
        - Quick experiments with SSM architectures
        - Short to medium signals (≤ 4096 samples)
        - Memory-constrained environments

    Args:
        in_shape: (L,) input signal length
        out_size: Number of regression targets

    Example:
        >>> model = S4DSmall(in_shape=(2048,), out_size=3)
        >>> x = torch.randn(4, 1, 2048)
        >>> out = model(x)  # (4, 3)
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "d_model": 64,
        "n_layers": 4,
        "d_state": 32,
    }

    def __init__(self, in_shape: tuple[int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return (
            f"S4D_Small(d_model={self.d_model}, layers={self.n_layers}, "
            f"in_shape={self.in_shape}, out={self.out_size})"
        )


@register_model("s4d")
class S4D(S4DBase):
    """
    S4D: Standard diagonal SSM for 1D waveform regression.

    ~0.66M parameters. d_model=128, n_layers=6, d_state=64.

    Recommended for:
        - Ultrasonic waveform analysis (large receptive field)
        - Seismic and acoustic signals
        - Any 1D regression task benefiting from long-range dependencies
        - Complement to Mamba for comparing SSM families

    Args:
        in_shape: (L,) input signal length
        out_size: Number of regression targets

    Example:
        >>> model = S4D(in_shape=(4096,), out_size=3)
        >>> x = torch.randn(4, 1, 4096)
        >>> out = model(x)  # (4, 3)
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "d_model": 128,
        "n_layers": 6,
        "d_state": 64,
    }

    def __init__(self, in_shape: tuple[int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return (
            f"S4D(d_model={self.d_model}, layers={self.n_layers}, "
            f"in_shape={self.in_shape}, out={self.out_size})"
        )


@register_model("s4d_large")
class S4DLarge(S4DBase):
    """
    S4D-Large: High-capacity diagonal SSM for 1D waveform regression.

    ~3.07M parameters. d_model=256, n_layers=8, d_state=64.

    Recommended for:
        - Long sequences with complex temporal dynamics (> 8192 samples)
        - Large datasets requiring high model capacity
        - Research comparisons against Mamba-Large

    Args:
        in_shape: (L,) input signal length
        out_size: Number of regression targets

    Example:
        >>> model = S4DLarge(in_shape=(8192,), out_size=3)
        >>> x = torch.randn(4, 1, 8192)
        >>> out = model(x)  # (4, 3)
    """

    _variant_defaults: ClassVar[dict[str, Any]] = {
        "d_model": 256,
        "n_layers": 8,
        "d_state": 64,
    }

    def __init__(self, in_shape: tuple[int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            **{**copy.deepcopy(self._variant_defaults), **kwargs},
        )

    def __repr__(self) -> str:
        return (
            f"S4D_Large(d_model={self.d_model}, layers={self.n_layers}, "
            f"in_shape={self.in_shape}, out={self.out_size})"
        )
