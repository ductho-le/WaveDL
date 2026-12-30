"""
Base Model Abstract Class
==========================

Defines the interface contract that all models must implement for compatibility
with the training pipeline. Provides common utilities and enforces consistency.

Author: Ductho Le (ductho.le@outlook.com)
"""

from abc import ABC, abstractmethod
from math import isfinite
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn as nn


# =============================================================================
# TYPE ALIASES
# =============================================================================

# Spatial shape type aliases for model input dimensions
SpatialShape1D = tuple[int]
SpatialShape2D = tuple[int, int]
SpatialShape3D = tuple[int, int, int]
SpatialShape = SpatialShape1D | SpatialShape2D | SpatialShape3D


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def compute_num_groups(num_channels: int, preferred_groups: int = 32) -> int:
    """
    Compute valid num_groups for GroupNorm that divides num_channels evenly.

    GroupNorm requires num_channels to be divisible by num_groups. This function
    tries preferred_groups, then common divisors no larger than that value while
    keeping at least two channels per group whenever ``num_channels > 1`` so
    singleton spatial grids do not collapse to degenerate InstanceNorm.

    Args:
        num_channels: Number of channels to normalize (must be positive)
        preferred_groups: Preferred number of groups (default: 32)

    Returns:
        Valid num_groups that satisfies num_channels % num_groups == 0

    Example:
        >>> compute_num_groups(64)  # Returns 32
        >>> compute_num_groups(48)  # Returns 16 (48 % 32 != 0)
        >>> compute_num_groups(32)  # Returns 16 (keeps >= 2 channels/group)
        >>> compute_num_groups(7)  # Returns 1 (prime number)
    """
    for name, value in (
        ("num_channels", num_channels),
        ("preferred_groups", preferred_groups),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    # Preserve established power-of-2 group choices while respecting the requested
    # maximum and keeping >= 2 channels per group whenever num_channels > 1.
    cap = min(max(1, int(num_channels) // 2), int(preferred_groups))
    candidates = [int(preferred_groups)]
    power = 1 << (cap.bit_length() - 1)
    while power >= 2:
        if power not in candidates:
            candidates.append(power)
        power >>= 1

    for groups in candidates:
        if 2 <= groups <= cap and num_channels % groups == 0:
            return groups

    # Fallback: find largest valid divisor <= cap (returns 1 for prime channel counts)
    for groups in range(cap, 0, -1):
        if num_channels % groups == 0:
            return groups

    return 1  # Always valid


def validate_dropout_rate(value: Any, name: str = "dropout_rate") -> float:
    """Validate that a dropout probability is a finite number in ``[0, 1)``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number in [0, 1), got {value!r}.")
    try:
        rate = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be a finite number in [0, 1), got {value!r}."
        ) from exc
    if not isfinite(rate) or not (0.0 <= rate < 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1), got {value!r}.")
    return rate


def validate_drop_path_rate(value: Any, name: str = "drop_path_rate") -> float:
    """Validate that a stochastic-depth rate is a finite number in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}.")
    try:
        rate = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be a finite number in [0, 1], got {value!r}."
        ) from exc
    if not isfinite(rate) or not (0.0 <= rate <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}.")
    return rate


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all regression models.

    All models in this framework must inherit from BaseModel and implement
    the required abstract methods. This ensures compatibility with the
    training pipeline and provides a consistent interface.

    Supports any input dimensionality:
        - 1D: in_shape = (L,) for signals/waveforms
        - 2D: in_shape = (H, W) for images/spectrograms
        - 3D: in_shape = (D, H, W) for volumes

    Attributes:
        in_shape: Input spatial dimensions (varies by dimensionality)
        out_size: Number of vector targets or dense output channels
        supported_input_channels: Accepted input channel counts, or None for
            arbitrary counts. Defaults to (1,) for single-channel architectures.

    Example:
        from wavedl.models.base import BaseModel
        from wavedl.models.registry import register_model

        @register_model("my_model")
        class MyModel(BaseModel):
            def __init__(self, in_shape, out_size, **kwargs):
                super().__init__(in_shape, out_size)
                # Build layers...

            def forward(self, x):
                # Forward pass...
                return output
    """

    # Vector regression is the default contract. Dense-output architectures
    # opt in so the training/inference pipeline can reject incompatible model
    # and target combinations before a loss broadcasts silently.
    # None means arbitrary channel counts; built-in models default to one.
    supported_input_channels: tuple[int, ...] | None = (1,)
    supports_spatial_output = False
    requires_spatial_output = False
    in_shape: tuple[int, ...]
    out_size: int

    @abstractmethod
    def __init__(
        self,
        in_shape: tuple[int] | tuple[int, int] | tuple[int, int, int],
        out_size: int,
        **kwargs,
    ):
        """
        Initialize the model.

        Args:
            in_shape: Input spatial dimensions, excluding batch and channel dims:
                      - 1D: (L,) for signal length
                      - 2D: (H, W) for image dimensions
                      - 3D: (D, H, W) for volume dimensions
            out_size: Number of vector targets or dense output channels
            **kwargs: Model-specific hyperparameters
        """
        super().__init__()
        try:
            spatial_shape = tuple(in_shape)
        except TypeError as exc:
            raise ValueError(
                "in_shape must contain one, two or three positive integers."
            ) from exc
        if len(spatial_shape) not in (1, 2, 3):
            raise ValueError(f"Unsupported dimensionality: {len(spatial_shape)}D.")
        if any(
            not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
            for size in spatial_shape
        ):
            raise ValueError(
                f"in_shape dimensions must be positive integers, got {spatial_shape}."
            )
        if (
            not isinstance(out_size, Integral)
            or isinstance(out_size, bool)
            or out_size <= 0
        ):
            raise ValueError("out_size must be a positive integer.")
        in_channels = kwargs.pop("in_channels", None)
        if in_channels is not None:
            if (
                not isinstance(in_channels, Integral)
                or isinstance(in_channels, bool)
                or in_channels <= 0
            ):
                raise ValueError(
                    f"in_channels must be a positive integer, got {in_channels!r}."
                )
            in_channels = int(in_channels)
            supported = getattr(self, "supported_input_channels", (1,))
            if supported is not None and in_channels not in supported:
                raise ValueError(
                    f"{self.__class__.__name__} does not support "
                    f"in_channels={in_channels}; "
                    f"supported_input_channels={supported}."
                )
        # Allow no-op pipeline flags forwarded by build_model() for uniform dispatch,
        # while rejecting unsupported values (e.g. pretrained=True, out_shape=(...))
        # and all unrecognized keyword arguments.
        if "pretrained" in kwargs and kwargs["pretrained"] is False:
            kwargs.pop("pretrained")
        if "out_shape" in kwargs and kwargs["out_shape"] is None:
            kwargs.pop("out_shape")
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"{self.__class__.__name__}.__init__() got unexpected keyword "
                f"argument(s): {unexpected}"
            )
        self.in_shape = tuple(int(size) for size in spatial_shape)
        self.out_size = int(out_size)

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
            x: Input tensor of shape (B, C, *spatial_dims)
               - 1D: (B, C, L)
               - 2D: (B, C, H, W)
               - 3D: (B, C, D, H, W)

        Returns:
            Vector models return ``(B, out_size)``. Spatial-output models may
            return ``(B, out_size, *output_spatial_shape)``.
        """
        pass

    def validate_input_shape(
        self,
        x: torch.Tensor,
        *,
        in_channels: int | None = None,
        strict_spatial: bool = True,
    ) -> None:
        """
        Validate input tensor shape against model's expected shape.

        Call this at the start of forward() for explicit shape contract enforcement.
        Provides clear, actionable error messages instead of cryptic Conv layer errors.

        Args:
            x: Input tensor to validate
            in_channels: Expected channel count on axis 1 (optional)
            strict_spatial: Require spatial dimensions to match ``self.in_shape``

        Raises:
            ValueError: If shape doesn't match expected dimensions

        Example:
            def forward(self, x):
                self.validate_input_shape(x)  # Optional but recommended
                return self.model(x)
        """
        expected_ndim = len(self.in_shape) + 2  # +2 for (batch, channel)

        if x.ndim != expected_ndim:
            dim_names = {
                3: "1D (B, C, L)",
                4: "2D (B, C, H, W)",
                5: "3D (B, C, D, H, W)",
            }
            expected_name = dim_names.get(expected_ndim, f"{expected_ndim}D")
            actual_name = dim_names.get(x.ndim, f"{x.ndim}D")
            raise ValueError(
                f"Input shape mismatch: model expects {expected_name} input, "
                f"got {actual_name} with shape {tuple(x.shape)}.\n"
                f"Expected in_shape: {self.in_shape} -> input should be (B, C, {', '.join(map(str, self.in_shape))})\n"
                f"Hint: Check your data preprocessing - you may need to add/remove dimensions."
            )

        if in_channels is not None and x.shape[1] != in_channels:
            raise ValueError(
                f"Input channel mismatch: model expects C={in_channels}, "
                f"got C={x.shape[1]} with shape {tuple(x.shape)}."
            )

        # Validate spatial dimensions match
        if strict_spatial:
            spatial_dims = tuple(x.shape[2:])  # Skip batch and channel
            if spatial_dims != tuple(self.in_shape):
                raise ValueError(
                    f"Spatial dimension mismatch: model expects {self.in_shape}, "
                    f"got {spatial_dims}.\n"
                    f"Full input shape: {tuple(x.shape)} (B={x.shape[0]}, C={x.shape[1]})\n"
                    f"Hint: Ensure your data dimensions match the model's in_shape."
                )

    def _freeze_backbone_modules(self, trainable_heads: tuple[str, ...] = ()) -> None:
        """Freeze feature extraction, including running statistics and dropout.

        Head names are module paths relative to ``self.backbone``. Matching an
        entire path prevents names such as an SE block's ``fc1`` from being
        mistaken for the regression head ``fc``.
        """
        from wavedl.models._pretrained_utils import freeze_backbone

        backbone = self.backbone
        if not isinstance(backbone, nn.Module):
            raise AttributeError(
                f"{self.__class__.__name__}.backbone must be an nn.Module."
            )
        freeze_backbone(backbone, exclude_patterns=list(trainable_heads))
        self._backbone_trainable_heads = trainable_heads
        backbone.eval()
        for path in trainable_heads:
            backbone.get_submodule(path).train(self.training)

    def train(self, mode: bool = True):
        """Set training mode while keeping explicitly frozen features fixed."""
        super().train(mode)
        if getattr(self, "freeze_backbone", False) and hasattr(
            self, "_backbone_trainable_heads"
        ):
            backbone = self.backbone
            if isinstance(backbone, nn.Module):
                backbone.eval()
                for path in self._backbone_trainable_heads:
                    backbone.get_submodule(path).train(mode)
        return self

    def count_parameters(self, trainable_only: bool = True) -> int:
        """
        Count the number of parameters in the model.

        Args:
            trainable_only: If True, count only trainable parameters

        Returns:
            Number of parameters
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_summary(self) -> dict[str, Any]:
        """
        Generate a summary of model parameters.

        Returns:
            Dictionary with parameter statistics
        """
        total = self.count_parameters(trainable_only=False)
        trainable = self.count_parameters(trainable_only=True)
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
            "total_mb": total_bytes / (1024 * 1024),
        }

    @classmethod
    def get_default_config(cls) -> dict[str, Any]:
        """
        Return default configuration for this model.
        Override in subclasses to provide model-specific defaults.

        Returns:
            Dictionary of default hyperparameters
        """
        return {}

    def get_optimizer_groups(self, base_lr: float, weight_decay: float = 1e-4) -> list:
        """
        Get parameter groups for optimizer with optional layer-wise learning rates.
        Override in subclasses for custom parameter grouping (e.g., no decay on biases).

        Args:
            base_lr: Base learning rate
            weight_decay: Weight decay coefficient

        Returns:
            List of parameter group dictionaries
        """
        # Default: no weight decay on bias, normalization, 1D/scale, positional,
        # and state-space model pole/step-size parameters.
        norm_param_ids: set[int] = set()
        norm_types = (
            nn.modules.batchnorm._NormBase,
            nn.GroupNorm,
            nn.LayerNorm,
        )
        for module in self.modules():
            cls_name = type(module).__name__
            if isinstance(module, norm_types) or cls_name.endswith(
                ("Norm", "Norm1d", "Norm2d", "Norm3d", "NormNd")
            ):
                for p in module.parameters(recurse=False):
                    norm_param_ids.add(id(p))

        no_decay_tokens = {
            "bias",
            "norm",
            "bn",
            "ln",
            "gn",
            "gamma",
            "beta",
        }
        no_decay_suffixes = (
            "bias",
            "gamma",
            "beta",
            "res_scale",
            "layer_scale",
            "block_scale",
            "pos_embed",
            "cls_token",
            "relative_position_bias_table",
            "attention_biases",
            "a_log",
            "log_dt",
            "a_real",
            "a_imag",
        )
        explicit_no_decay: set[str] = set()
        for mod_prefix, module in self.named_modules():
            no_wd_fn = getattr(module, "no_weight_decay", None)
            if callable(no_wd_fn):
                for entry in no_wd_fn():
                    entry_lower = str(entry).lower()
                    explicit_no_decay.add(entry_lower)
                    if mod_prefix:
                        explicit_no_decay.add(f"{mod_prefix.lower()}.{entry_lower}")

        decay_params = []
        no_decay_params = []
        checkpoint_params = getattr(self, "_optimizer_checkpoint_parameters", ())

        for name, param in self.named_parameters():
            if not param.requires_grad and name not in checkpoint_params:
                continue
            name_lower = name.lower()
            parts = name_lower.split(".")
            leaf = parts[-1]
            tokens = set(name_lower.replace(".", "_").split("_"))
            if (
                id(param) in norm_param_ids
                or getattr(param, "_no_weight_decay", False)
                or param.ndim <= 1
                or name_lower in explicit_no_decay
                or leaf in explicit_no_decay
                or bool(tokens & no_decay_tokens)
                or name_lower in no_decay_suffixes
                or any(name_lower.endswith(f".{sfx}") for sfx in no_decay_suffixes)
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # Handle empty parameter lists gracefully
        groups = []
        if decay_params:
            groups.append(
                {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay}
            )
        if no_decay_params:
            groups.append(
                {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0}
            )

        return (
            groups
            if groups
            else [
                {
                    "params": [p for p in self.parameters() if p.requires_grad],
                    "lr": base_lr,
                    "weight_decay": 0.0,
                }
            ]
        )
