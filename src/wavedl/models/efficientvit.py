"""
EfficientViT: Memory-Efficient Vision Transformers
===================================================

Wraps ``timm`` EfficientViT backbones spanning both families:
- **EfficientViT-M** (Microsoft Research, Liu et al., CVPR 2023): Cascaded Group Attention (CGA)
- **EfficientViT-B/L** (MIT Han Lab, Cai et al., ICCV 2023): Multi-Scale Linear Attention

**Key Features**:
    - Linear-complexity or cascaded group attention for fast high-resolution vision
    - Memory-efficient design for edge and real-time NDE deployment
    - Faster than Swin Transformer with competitive accuracy

**Variants**:
    - efficientvit_m1: ~3.0M params (mobile, Cascaded Group Attention)
    - efficientvit_b1: ~9.1M params (small, Multi-Scale Linear Attention)
    - efficientvit_b2: ~24.3M params (medium, Multi-Scale Linear Attention)
    - efficientvit_l2: ~63.7M params (large, Multi-Scale Linear Attention)

**Requirements**:
    - timm >= 0.9.0 (for EfficientViT models)

References:
    - Liu, X., et al. (2023). EfficientViT: Memory Efficient Vision Transformer
      with Cascaded Group Attention. CVPR 2023. https://arxiv.org/abs/2305.07027
    - Cai, H., et al. (2023). EfficientViT: Multi-Scale Linear Attention for
      High-Resolution Dense Prediction. ICCV 2023. https://arxiv.org/abs/2205.14756

Author: Ductho Le (ductho.le@outlook.com)
"""

import torch

from wavedl.models._pretrained_utils import (
    build_regression_head,
    infer_backbone_features,
    make_batchnorm_singleton_safe,
)
from wavedl.models.base import BaseModel, validate_dropout_rate
from wavedl.models.registry import register_model


__all__ = [
    "EfficientViTB1",
    "EfficientViTB2",
    "EfficientViTBase",
    "EfficientViTL2",
    "EfficientViTM1",
]


# =============================================================================
# EFFICIENTVIT BASE CLASS
# =============================================================================


class EfficientViTBase(BaseModel):
    """
    EfficientViT base class wrapping timm implementation.

    Supports both Microsoft Research EfficientViT-M (Cascaded Group Attention)
    and MIT EfficientViT-B/L (Multi-Scale Linear Attention). 2D only due to
    attention structure.

    Args:
        in_shape: (H, W) input shape (2D only)
        out_size: Number of regression targets
        model_name: timm model name
        pretrained: Whether to load pretrained weights
        freeze_backbone: Whether to freeze backbone for fine-tuning
        dropout_rate: Dropout rate for regression head
    """

    def __init__(
        self,
        in_shape: tuple[int, int],
        out_size: int,
        model_name: str = "efficientvit_b0",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout_rate: float = 0.3,
        **kwargs,
    ):
        super().__init__(in_shape, out_size, **kwargs)

        if len(self.in_shape) != 2:
            raise ValueError(
                f"EfficientViT requires 2D input (H, W), got {len(self.in_shape)}D"
            )

        min_size = 16
        for i, s in enumerate(self.in_shape):
            if s < min_size:
                raise ValueError(
                    f"EfficientViT requires each spatial axis >= {min_size}, "
                    f"but axis {i} has size {s}."
                )
        dropout_rate = validate_dropout_rate(dropout_rate)

        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.model_name = model_name
        self.dropout_rate = dropout_rate
        self._target_size = None
        if model_name.startswith("efficientvit_m"):
            self._target_size = (224, 224)
            if self.in_shape != self._target_size:
                import warnings

                warnings.warn(
                    f"EfficientViT input {self.in_shape} will be interpolated to "
                    f"{self._target_size} for attention window compatibility.",
                    UserWarning,
                    stacklevel=3,
                )

        # Load from timm
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "timm >= 0.9.0 is required for EfficientViT. "
                "Install with: pip install timm>=0.9.0"
            ) from e

        try:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load EfficientViT model '{model_name}': {e}"
            ) from e

        # Adapt input channels (3 -> 1) and protect singleton spatial BN before probing
        self._adapt_input_channels()
        make_batchnorm_singleton_safe(self.backbone)
        first_param = next(self.backbone.parameters(), None)
        if first_param is not None and first_param.device.type == "meta":
            in_features = self._infer_meta_features()
        else:
            probe_shape = (
                self._target_size if self._target_size is not None else self.in_shape
            )
            in_features = infer_backbone_features(
                self.backbone, probe_shape, in_channels=1
            )

        # Regression head
        self.head = build_regression_head(in_features, out_size, dropout_rate)

        if freeze_backbone:
            self._freeze_backbone()

    def _infer_meta_features(self) -> int:
        """Infer backbone output width without running forward on meta tensors.

        MIT EfficientViT calls ``torch.autocast(device_type=...)`` inside
        attention (which fails on ``meta`` tensors) and projects features inside
        ``self.backbone.head`` when ``num_classes=0``.
        """
        head_hidden = getattr(self.backbone, "head_hidden_size", None)
        if isinstance(head_hidden, int) and not isinstance(head_hidden, bool):
            return head_hidden

        head = getattr(self.backbone, "head", None)
        if isinstance(head, torch.nn.Module):
            last_width: int | None = None
            for module in head.modules():
                if isinstance(module, torch.nn.Linear):
                    last_width = int(module.out_features)
                elif isinstance(module, torch.nn.Conv2d):
                    last_width = int(module.out_channels)
            if last_width is not None:
                return last_width

        num_features = getattr(self.backbone, "num_features", None)
        if isinstance(num_features, int) and not isinstance(num_features, bool):
            return num_features

        raise RuntimeError(
            f"Could not infer meta-device feature width for EfficientViT model "
            f"'{self.model_name}'."
        )

    def _adapt_input_channels(self):
        """Adapt first conv layer for single-channel input."""
        from wavedl.models._pretrained_utils import find_and_adapt_input_convs

        adapted_count = find_and_adapt_input_convs(
            self.backbone, pretrained=self.pretrained, adapt_all=False
        )

        if adapted_count == 0:
            raise RuntimeError(
                f"Could not adapt input channels for EfficientViT model '{self.model_name}'."
            )

    def _freeze_backbone(self):
        """Freeze feature extraction while retaining the regression head."""
        self._freeze_backbone_modules()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_target_size", None) is not None:
            _, _, h, w = x.shape
            if (h, w) != self._target_size:
                x = torch.nn.functional.interpolate(
                    x,
                    size=self._target_size,
                    mode="bilinear",
                    align_corners=False,
                )
        features = self.backbone(x)
        return self.head(features)

    @classmethod
    def get_default_config(cls) -> dict[str, bool | float]:
        return {"pretrained": True, "freeze_backbone": False, "dropout_rate": 0.3}


# =============================================================================
# MOBILE VARIANTS (Ultra-lightweight)
# =============================================================================


@register_model("efficientvit_m1")
class EfficientViTM1(EfficientViTBase):
    """
    EfficientViT-M1: ~2.6M backbone parameters. Mobile-tier representative.

    Ultra-lightweight, edge-deployable. Cascaded group attention for real-time
    NDE applications. 2D only.

    Example:
        >>> model = EfficientViTM1(in_shape=(224, 224), out_size=3)
        >>> x = torch.randn(4, 1, 224, 224)
        >>> out = model(x)  # (4, 3)
    """

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            model_name="efficientvit_m1",
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"EfficientViT_M1(in_shape={self.in_shape}, out_size={self.out_size}, "
            f"pretrained={self.pretrained})"
        )


# =============================================================================
# BALANCED VARIANTS (B-series)
# =============================================================================


@register_model("efficientvit_b1")
class EfficientViTB1(EfficientViTBase):
    """
    EfficientViT-B1: ~7.5M backbone parameters. Small-tier representative.

    Good accuracy-speed trade-off. 2D only.
    """

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            model_name="efficientvit_b1",
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"EfficientViT_B1(in_shape={self.in_shape}, out_size={self.out_size}, "
            f"pretrained={self.pretrained})"
        )


@register_model("efficientvit_b2")
class EfficientViTB2(EfficientViTBase):
    """
    EfficientViT-B2: ~21.8M backbone parameters. Medium-tier representative.

    Strong capacity for complex 2D wave patterns. 2D only.
    """

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            model_name="efficientvit_b2",
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"EfficientViT_B2(in_shape={self.in_shape}, out_size={self.out_size}, "
            f"pretrained={self.pretrained})"
        )


# =============================================================================
# LARGE VARIANTS (L-series)
# =============================================================================


@register_model("efficientvit_l2")
class EfficientViTL2(EfficientViTBase):
    """
    EfficientViT-L2: ~60.5M backbone parameters. Large-tier representative.

    Maximum accuracy for complex tasks with ample compute. 2D only.
    """

    def __init__(self, in_shape: tuple[int, int], out_size: int, **kwargs):
        super().__init__(
            in_shape=in_shape,
            out_size=out_size,
            model_name="efficientvit_l2",
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"EfficientViT_L2(in_shape={self.in_shape}, out_size={self.out_size}, "
            f"pretrained={self.pretrained})"
        )
