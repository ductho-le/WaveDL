"""
WaveDL - Testing & Inference Script
====================================
Target Environment: NVIDIA HPC GPUs (Single/Multi-GPU) | PyTorch 2.x | Python 3.11+

Production-grade inference script for evaluating trained WaveDL models:
  1. Model-Agnostic: Works with any registered architecture
  2. Flexible Data Loading: Supports NPZ/HDF5/MAT formats with auto-detection
  3. Comprehensive Metrics: Vector- or field-aware R², Pearson, and physical MAE
  4. Publication Plots: Vector diagnostics or dense target/prediction/error maps
  5. Batch Inference: Efficient GPU utilization for large test sets
  6. Model Export: ONNX format for deployment in production systems

Usage:
    # Basic inference
    wavedl-test --checkpoint ./best_checkpoint --data_path test_data.npz

    # With visualization and detailed output
    wavedl-test --checkpoint ./best_checkpoint --data_path test_data.npz \\
        --plot --plot_format png pdf --output_dir ./test_results --save_predictions

    # Export model to ONNX for deployment
    wavedl-test --checkpoint ./best_checkpoint --data_path test_data.npz \\
        --export onnx --export_path model.onnx

Author: Ductho Le (ductho.le@outlook.com)
"""

# ==============================================================================
# ENVIRONMENT CONFIGURATION (must be before matplotlib import)
# ==============================================================================
# Auto-configure writable cache directories when home is not writable.
# Uses current working directory as fallback - works on HPC and local machines.
import os

# Import and call HPC cache setup before any library imports
from wavedl.utils import setup_hpc_cache_dirs


setup_hpc_cache_dirs()

import argparse  # noqa: E402
import csv  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sized  # noqa: E402
from contextlib import ExitStack, contextmanager, suppress  # noqa: E402
from pathlib import Path  # noqa: E402
from tempfile import TemporaryDirectory, TemporaryFile  # noqa: E402
from typing import TYPE_CHECKING, Any, cast  # noqa: E402
from zipfile import ZIP_DEFLATED, ZipFile  # noqa: E402


if TYPE_CHECKING:
    from wavedl.models.base import BaseModel

# Force Agg backend before pyplot import (headless HPC nodes have no display)
import matplotlib  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

# Local imports
from wavedl.models import build_model, get_model, list_models  # noqa: E402
from wavedl.models.registry import validate_model_kwargs  # noqa: E402
from wavedl.utils import (  # noqa: E402
    FIGURE_DPI,
    SpatialTargetScaler,
    StreamingFieldMetrics,
    calc_pearson,
    canonicalize_targets,
    load_test_data,
    memmap_worker_init_fn,
    plot_bland_altman,
    plot_correlation_heatmap,
    plot_error_boxplot,
    plot_error_cdf,
    plot_error_histogram,
    plot_prediction_vs_index,
    plot_qq,
    plot_relative_error,
    plot_residuals,
    plot_scientific_scatter,
    scaler_target_shape,
)
from wavedl.utils.checkpoint_io import (  # noqa: E402
    load_scaler,
    load_training_meta,
)
from wavedl.utils.preprocessing import (  # noqa: E402
    ManifestInputs,
    ManifestTargets,
    configure_tf32,
    transform_inputs,
    validate_input_channels,
)


try:
    from safetensors.torch import load_file as load_safetensors

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


# ==============================================================================
# ARGUMENT PARSING
# ==============================================================================
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for testing."""
    parser = argparse.ArgumentParser(
        description="WaveDL Testing & Inference Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint directory (e.g., ./cnn_test/best_checkpoint)",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to test data (NPZ, HDF5, MAT, or paired-shard .txt manifest)",
    )

    # Model specification
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model architecture (auto-detect if not specified). Available: {list_models()}",
    )

    # Data format
    parser.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "npz", "mat", "hdf5", "manifest"],
        help="Data format (auto-detect by extension)",
    )
    parser.add_argument(
        "--input_key",
        type=str,
        default=None,
        help="Custom key name for input data in MAT/HDF5/NPZ files (e.g., 'X', 'waveforms')",
    )
    parser.add_argument(
        "--output_key",
        type=str,
        default=None,
        help="Custom key name for output data in MAT/HDF5/NPZ files (e.g., 'Y', 'labels')",
    )
    parser.add_argument(
        "--param_names",
        type=str,
        nargs="+",
        default=None,
        help="Parameter/channel names for output (e.g., 'h' 'v11' 'v12')",
    )
    parser.add_argument(
        "--input_channels",
        type=int,
        default=None,
        help="Explicit number of input channels. Bypasses auto-detection heuristics "
        "for ambiguous 4D shapes (e.g., 3D volumes with small depth).",
    )

    parser.add_argument(
        "--allow_pickle",
        action="store_true",
        help="Allow trusted legacy NPZ object arrays (can execute arbitrary code).",
    )

    parser.add_argument(
        "--import",
        dest="import_modules",
        nargs="+",
        default=[],
        help="Trusted custom model modules or Python files to import.",
    )

    # Inference options
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for inference"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers (-1=auto-detect based on CPU cores)",
    )

    # Output options
    parser.add_argument(
        "--output_dir", type=str, default=".", help="Directory for saving results"
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Save vector predictions to CSV or dense fields to compressed NPZ",
    )
    parser.add_argument("--plot", action="store_true", help="Generate diagnostic plots")
    parser.add_argument(
        "--plot_format",
        type=str,
        nargs="+",
        default=["png"],
        choices=["png", "pdf", "svg", "eps", "tiff"],
        help="Output format(s) for plots: png, pdf, svg, eps, tiff (default: png)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-sample predictions"
    )

    # Export options
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        choices=["onnx"],
        help="Export model format (onnx)",
    )
    parser.add_argument(
        "--export_path",
        type=str,
        default=None,
        help="Output path for exported model (default: {model_name}_model.onnx)",
    )
    parser.add_argument(
        "--export_opset",
        type=int,
        default=17,
        help="ONNX opset version (11-20, higher = newer ops)",
    )
    parser.add_argument(
        "--no_denorm",
        action="store_true",
        help="Disable de-normalization in ONNX (output normalized values instead)",
    )
    parser.add_argument(
        "--out_size",
        type=int,
        default=None,
        help=(
            "Override vector target count or field channel count "
            "(inferred from checkpoint scaler if targets are missing)"
        ),
    )
    parser.add_argument(
        "--no_tf32",
        action="store_true",
        help="Disable matmul and cuDNN TF32 for strict FP32 evaluation",
    )

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1.")
    if args.workers < -1:
        parser.error("--workers must be -1 (auto-detect) or >= 0.")
    if args.input_channels is not None and args.input_channels < 1:
        parser.error("--input_channels must be >= 1.")
    if args.out_size is not None and args.out_size < 1:
        parser.error("--out_size must be >= 1.")
    return args


# ==============================================================================
# DATA LOADING (delegated to utils.data.load_test_data)
# ==============================================================================
def load_data_for_inference(
    file_path: str,
    format: str = "auto",
    input_key: str | None = None,
    output_key: str | None = None,
    input_channels: int | None = None,
    *,
    allow_pickle: bool = False,
    load_targets: bool = True,
    lazy_targets: bool = False,
    max_samples: int | None = None,
) -> tuple[
    torch.Tensor | torch.utils.data.Dataset, torch.Tensor | ManifestTargets | None
]:
    """
    Load test data for inference using the unified data loading pipeline.

    This is a thin wrapper around utils.data.load_test_data that adds logging.

    Args:
        file_path: Data file (NPZ, HDF5, MAT, or paired-shard .txt manifest)
        format: Format hint ('auto', 'npz', 'mat', 'hdf5', 'manifest')
        input_key: Custom key for input data (overrides auto-detection)
        output_key: Custom key for output data (overrides auto-detection)
        input_channels: Explicit input channel count for ambiguous 4D inputs
        load_targets: If False, skip loading ground-truth targets (e.g. export-only)
        lazy_targets: If True on manifests, return a streaming ManifestTargets view
        max_samples: Optional sample limit (e.g. 1 sample for ONNX export tracing)

    Returns:
        Tuple of:
            - X: Input tensor (N, C, *spatial_dims), or lazy Dataset for .txt manifests
            - y: Target tensor ``(N,T)`` or ``(N,C,H,W)``, ManifestTargets, or None
    """
    from pathlib import Path

    file_path_obj = Path(file_path)
    if not file_path_obj.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    # Determine format for logging
    if format == "auto":
        suffix = file_path_obj.suffix.lower()
        format_name = {
            ".npz": "npz",
            ".mat": "mat",
            ".h5": "hdf5",
            ".hdf5": "hdf5",
            ".txt": "manifest",
        }.get(suffix, "npz")
    else:
        format_name = format

    logging.info(f"Loading test data from: {file_path} (format: {format_name})")
    if input_key:
        logging.info(f"   Using custom input key: '{input_key}'")
    if output_key and load_targets:
        logging.info(f"   Using custom output key: '{output_key}'")

    # Use the unified loader from utils.data
    extra_kwargs: dict[str, Any] = {}
    if not load_targets:
        extra_kwargs["load_targets"] = False
    if lazy_targets:
        extra_kwargs["lazy_targets"] = True
    if max_samples is not None:
        extra_kwargs["max_samples"] = max_samples
    X, y = load_test_data(
        file_path,
        format=format,
        input_key=input_key,
        output_key=output_key,
        input_channels=input_channels,
        allow_pickle=allow_pickle,
        **extra_kwargs,
    )

    # Log results
    n_samples: int | str = len(X) if isinstance(X, Sized) else "unknown"
    x_shape = getattr(X, "shape", None)
    if y is not None:
        lazy_note = " (streaming)" if isinstance(y, ManifestTargets) else ""
        logging.info(
            f"   ✔ Loaded {n_samples} samples | Input: {x_shape} | Target: {y.shape}{lazy_note}"
        )
    else:
        logging.info(
            f"   ✔ Loaded {n_samples} samples | Input: {x_shape} | Target: None (predictions only)"
        )

    return X, y


# ==============================================================================
# MODEL LOADING
# ==============================================================================
def load_checkpoint(
    checkpoint_dir: str | Path,
    in_shape: tuple[int, ...],
    out_size: int,
    model_name: str | None = None,
    out_shape: tuple[int, ...] | None = None,
    in_channels: int | None = None,
    *,
    allow_pickle: bool = False,
) -> tuple[nn.Module, Any]:
    """
    Load model and scaler from Accelerate checkpoint directory.

    Args:
        checkpoint_dir: Path to checkpoint directory
        in_shape: Input spatial shape - (L,) for 1D, (H, W) for 2D, or (D, H, W) for 3D
        out_size: Number of vector parameters or dense field channels
        model_name: Model architecture name (auto-detect if None)
        out_shape: Canonical dense output shape ``(C,H,W)`` when applicable

    Returns:
        model: Loaded model in eval mode
        scaler: Fitted vector or spatial target scaler for inverse transform
    """
    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a checkpoint directory (e.g., 'best_checkpoint/'), got file: {checkpoint_dir}"
        )

    # Load training metadata (prefers safe training_meta.json, falls back to legacy .pkl)
    meta = load_training_meta(checkpoint_dir, allow_pickle=allow_pickle)
    if meta is not None:
        best_val = meta.get("best_val_loss")
        val_str = f"{best_val:.6f}" if isinstance(best_val, (int, float)) else "N/A"
        logging.info(
            f"   Checkpoint from epoch {meta.get('epoch', 'unknown')}, "
            f"val_loss: {val_str}"
        )

        checkpoint_target_shape = meta.get("target_shape")
        if checkpoint_target_shape is not None:
            checkpoint_target_shape = tuple(int(v) for v in checkpoint_target_shape)
            if out_shape is None:
                out_shape = checkpoint_target_shape
            elif tuple(out_shape) != checkpoint_target_shape:
                raise ValueError(
                    f"Requested out_shape={tuple(out_shape)} does not match "
                    f"checkpoint target_shape={checkpoint_target_shape}."
                )

    # Auto-detect model architecture if not specified
    if model_name is None:
        # First, try to read from training_meta.json (or legacy training_meta.pkl)
        if meta is not None and meta.get("model_name"):
            model_name = meta["model_name"]
            logging.info(f"   Auto-detected model from checkpoint: {model_name}")

        # Fallback: try to detect from parent directory name (e.g., 'cnn_test' -> 'cnn')
        # Use longest-prefix matching since many model IDs contain underscores
        # (e.g., 'convnext_tiny', 'mobilenet_v3_small', 'resnet18_pretrained')
        if model_name is None:
            parent_dir = checkpoint_dir.parent.name
            known_models = list_models()
            # Sort by length descending so longer (more specific) names match first
            # e.g., 'resnet18_pretrained' matches before 'resnet18'
            candidates = sorted(known_models, key=len, reverse=True)
            detected_name = None
            for name in candidates:
                # Check that name is a proper prefix (followed by separator or end)
                if (
                    parent_dir == name
                    or parent_dir.startswith(name + "_")
                    or parent_dir.startswith(name + "-")
                ):
                    detected_name = name
                    break

            if detected_name is not None:
                model_name = detected_name
                logging.info(f"   Auto-detected model from folder: {model_name}")
            else:
                raise ValueError(
                    f"Could not auto-detect model architecture.\\n"
                    f"Checkpoint missing 'model_name' in training_meta.json/training_meta.pkl and folder '{parent_dir}' "
                    f"doesn't start with a known model name.\\n"
                    f"Please specify --model explicitly. Available models: {list_models()}"
                )

    if meta is not None:
        if meta.get("model_name") not in (None, model_name):
            raise ValueError(
                f"Requested model {model_name!r} differs from checkpoint {meta['model_name']!r}."
            )
        if meta.get("out_dim") not in (None, out_size):
            raise ValueError(
                f"Requested out_size={out_size} differs from checkpoint out_dim={meta['out_dim']}."
            )
        if meta.get("in_shape") is not None and tuple(meta["in_shape"]) != tuple(
            in_shape
        ):
            raise ValueError(
                f"Requested in_shape={in_shape} differs from checkpoint {tuple(meta['in_shape'])}."
            )

    logging.info(f"   Building model: {model_name}")
    model_class = get_model(model_name)
    is_field_output = out_shape is not None and len(out_shape) > 1
    if is_field_output and not getattr(model_class, "supports_spatial_output", False):
        raise ValueError(
            f"Model '{model_name}' cannot produce dense target shape {out_shape}. "
            "Use unet_field or another spatial-output model."
        )
    if not is_field_output and getattr(model_class, "requires_spatial_output", False):
        raise ValueError(
            f"Model '{model_name}' requires dense targets, but this checkpoint/data "
            "describes vector output. Dense checkpoints created by this version "
            "store target_shape in training_meta.json (or legacy training_meta.pkl)."
        )

    # Use pretrained=False: checkpoint weights will overwrite any pretrained weights,
    # so downloading ImageNet weights is wasteful and breaks offline/HPC inference.
    checkpoint_channels = (meta or {}).get("in_channels", 1)
    if in_channels is None:
        in_channels = checkpoint_channels
    elif in_channels != checkpoint_channels and meta is not None:
        raise ValueError(
            f"Requested in_channels={in_channels} differs from checkpoint in_channels={checkpoint_channels}."
        )
    validate_input_channels(model_class, in_channels, model_name)
    model_kwargs = validate_model_kwargs(model_name, (meta or {}).get("model_kwargs"))
    model_kwargs.update(pretrained=False, in_channels=in_channels)
    if out_shape is not None and len(out_shape) > 1:
        model_kwargs["out_shape"] = out_shape
    model = cast(
        "BaseModel",
        build_model(model_name, in_shape=in_shape, out_size=out_size, **model_kwargs),
    )

    # Load weights (prefer newest file if multiple formats exist, tie-breaking by format)
    weight_filenames = [
        "model.safetensors",
        "model.bin",
        "pytorch_model.bin",
        "model.pth",
        "model_weights.pth",
    ]
    existing_weights = [
        (idx, checkpoint_dir / fname)
        for idx, fname in enumerate(weight_filenames)
        if (checkpoint_dir / fname).exists()
    ]
    if not existing_weights:
        raise FileNotFoundError(
            f"No model weights found in {checkpoint_dir}. "
            "Expected one of: model.safetensors, model.bin, "
            "pytorch_model.bin, model.pth, model_weights.pth"
        )
    if len(existing_weights) == 1:
        weight_path = existing_weights[0][1]
    else:
        # Prefer significantly newer mtime (> 1.0s newer) so a retrain saved with
        # safe_serialization=False (pytorch_model.bin) is not shadowed by a stale
        # model.safetensors; break ties using the canonical format order.
        newest_mtime = max(p.stat().st_mtime for _, p in existing_weights)
        fresh_candidates = [
            (idx, p)
            for idx, p in existing_weights
            if newest_mtime - p.stat().st_mtime <= 1.0
        ]
        fresh_candidates.sort(key=lambda item: item[0])
        weight_path = fresh_candidates[0][1]
        logging.warning(
            "   ⚠️ Multiple weight files found in %s (%s); loading %s",
            checkpoint_dir,
            ", ".join(p.name for _, p in existing_weights),
            weight_path.name,
        )

    if HAS_SAFETENSORS and weight_path.suffix == ".safetensors":
        state_dict = load_safetensors(str(weight_path))
    elif weight_path.suffix == ".safetensors":
        # Safetensors file exists but library not installed
        raise ImportError(
            f"Checkpoint uses safetensors format ({weight_path.name}) but "
            f"'safetensors' package is not installed. Install it with:\n"
            f"    pip install safetensors\n"
            f"Or convert the checkpoint to PyTorch format (model.bin)."
        )
    else:
        state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)

    # Remove wrapper prefixes from checkpoints:
    # - 'module.' from DDP (DistributedDataParallel)
    # - '_orig_mod.' from torch.compile()
    # Iterative stripping handles any nesting order
    cleaned_dict = {}
    for k, v in state_dict.items():
        key = k
        changed = True
        while changed:
            changed = False
            if key.startswith("module."):
                key = key[7:]
                changed = True
            if key.startswith("_orig_mod."):
                key = key[10:]
                changed = True
        cleaned_dict[key] = v
    state_dict = cleaned_dict

    model.load_state_dict(state_dict)
    for attr_name, attr_val in (
        ("_wavedl_model_name", model_name),
        ("_wavedl_preprocessing", (meta or {}).get("preprocessing", {})),
        ("_wavedl_in_channels", in_channels),
    ):
        setattr(model, attr_name, attr_val)
    model.eval()

    logging.info(f"   ✔ Loaded weights from: {weight_path.name}")

    # Load scaler (prefers checkpoint-local scaler.json, falls back to legacy scaler.pkl)
    scaler, scaler_path = load_scaler(
        checkpoint_dir, fallback_parent=True, allow_pickle=allow_pickle
    )
    if scaler is None or scaler_path is None:
        raise FileNotFoundError(
            f"Scaler not found in {checkpoint_dir} or {checkpoint_dir.parent} "
            "(expected scaler.json or legacy scaler.pkl)"
        )

    if (
        isinstance(scaler, SpatialTargetScaler)
        and getattr(scaler, "normalization_version_", 0)
        != SpatialTargetScaler.NORMALIZATION_VERSION
    ):
        raise ValueError(
            "This dense checkpoint uses an older target normalization version. "
            "Retrain with --fresh or a new output directory before inference; "
            "using corrected normalization with its weights could change physical predictions."
        )

    expected_target_shape = tuple(out_shape) if out_shape is not None else (out_size,)
    loaded_target_shape = scaler_target_shape(scaler, out_size)
    if loaded_target_shape != expected_target_shape:
        raise ValueError(
            f"Scaler target shape {loaded_target_shape} does not match checkpoint "
            f"target shape {expected_target_shape}."
        )

    logging.info(f"   ✔ Loaded scaler from: {scaler_path.name}")

    param_info = model.parameter_summary()
    logging.info(
        f"   Model: {param_info['trainable_parameters']:,} parameters ({param_info['total_mb']:.2f} MB)"
    )

    return model, scaler


# ==============================================================================
# INFERENCE
# ==============================================================================
@torch.inference_mode()
def run_inference(
    model: nn.Module,
    X: torch.Tensor | torch.utils.data.Dataset,
    batch_size: int = 128,
    device: torch.device | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    """
    Run batch inference on test data.

    Args:
        model: Trained model in eval mode
        X: Input tensor (N, C, *spatial_dims), or a lazy manifest input view.
            Inputs are raw; saved checkpoint preprocessing is applied per batch.
        batch_size: Batch size for inference
        device: Target device (auto-detect if None)
        num_workers: DataLoader workers (0 for single-threaded)

    Returns:
        predictions: ``(N,T)`` vectors or ``(N,C,H,W)`` fields in normalized space
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    if num_workers < 0:
        if isinstance(X, Sized) and len(X) <= batch_size:
            num_workers = 0
        else:
            try:
                from multiprocessing.shared_memory import SharedMemory

                _probe = SharedMemory(create=True, size=64)
                _probe.close()
                _probe.unlink()
                num_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
            except Exception:
                num_workers = 0

    dataset = TensorDataset(X) if isinstance(X, torch.Tensor) else X
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=memmap_worker_init_fn if num_workers > 0 else None,
    )

    predictions = []
    preprocessing = getattr(model, "_wavedl_preprocessing", None) or {}
    has_input_transform = preprocessing.get("input_transform", "none") != "none"

    for batch in tqdm(loader, desc="Inference", leave=False):
        batch_x = batch[0] if isinstance(batch, (list, tuple)) else batch
        # Transfer pinned tensor asynchronously before any transform so
        # pin_memory + non_blocking=True is preserved and no-op .clone() is skipped.
        batch_x = batch_x.to(device, non_blocking=True)
        if has_input_transform:
            batch_x = transform_inputs(batch_x, preprocessing)
        output = model(batch_x)
        if (
            not isinstance(output, torch.Tensor)
            or output.ndim not in (2, 4)
            or len(output) != len(batch_x)
        ):
            raise ValueError(
                "Model must return a tensor of vectors (N,T) or fields (N,C,H,W), preserving batch size."
            )
        preds = output.detach().float().cpu().numpy()
        if not np.isfinite(preds).all():
            raise FloatingPointError("Model produced non-finite predictions.")
        predictions.append(preds)

    if not predictions:
        return np.empty((0, 0))
    return np.concatenate(predictions, axis=0)


# ==============================================================================
# ONNX EXPORT
# ==============================================================================
class ModelWithInputTransform(nn.Module):
    """Export wrapper accepting physical/raw inputs, matching run_inference."""

    def __init__(self, model: nn.Module, preprocessing: dict[str, Any]):
        super().__init__()
        self.model = model
        self.preprocessing = preprocessing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(transform_inputs(x, self.preprocessing))


class ModelWithDenormalization(nn.Module):
    """
    Wrapper that combines a trained model with scaler inverse transform.

    This embeds a vector or spatial target scaler's mean_ and scale_ as model
    buffers, allowing the ONNX export to include de-normalization directly.
    Users get original-scale predictions without manual post-processing.

    Args:
        model: Trained PyTorch model
        scaler_mean: Per-target means, shaped ``(T,)`` for vectors or
            ``(C,1,1)`` for dense fields.
        scaler_scale: Per-target scales with the same shape as ``scaler_mean``.
    """

    scaler_mean: torch.Tensor
    scaler_mean_residual: torch.Tensor
    scaler_scale: torch.Tensor

    def __init__(
        self, model: nn.Module, scaler_mean: np.ndarray, scaler_scale: np.ndarray
    ):
        super().__init__()
        self.model = model
        # Register as buffers (not trainable parameters, but saved with model)
        self.register_buffer(
            "scaler_mean", torch.tensor(scaler_mean, dtype=torch.float32)
        )
        # Retain the part of a large physical offset that float32 cannot
        # represent. Adding it before the leading mean avoids rounding the
        # mean twice, without float64 tensors (unsupported on MPS).
        mean_residual = np.asarray(scaler_mean, dtype=np.float64) - (
            self.scaler_mean.numpy().astype(np.float64)
        )
        self.register_buffer(
            "scaler_mean_residual", torch.tensor(mean_residual, dtype=torch.float32)
        )
        self.register_buffer(
            "scaler_scale", torch.tensor(scaler_scale, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with integrated de-normalization."""
        # Get normalized predictions from base model
        normalized_preds = self.model(x)
        scale = self.scaler_scale
        mean_residual = self.scaler_mean_residual
        mean = self.scaler_mean
        if normalized_preds.ndim == 4 and scale.ndim == 1:
            scale = scale.reshape(1, -1, 1, 1)
            mean_residual = mean_residual.reshape(1, -1, 1, 1)
            mean = mean.reshape(1, -1, 1, 1)
        # Apply inverse transform: original = normalized * scale + mean
        return (normalized_preds * scale + mean_residual) + mean


def export_to_onnx(
    model: nn.Module,
    sample_input: torch.Tensor,
    output_path: str,
    opset_version: int = 17,
    validate: bool = True,
    model_name: str = "WaveDL_Model",
    scaler: Any = None,
    include_denorm: bool = False,
) -> bool:
    """
    Export PyTorch model to ONNX format for production deployment.

    Features:
        - Dynamic batch size support
        - Comprehensive validation with numerical comparison
        - Embedded metadata (input/output names, descriptions)
        - Compatibility testing with ONNX runtime

    Args:
        model: Trained PyTorch model in eval mode
        sample_input: Sample input tensor for tracing (N, C, *spatial_dims)
        output_path: Path to save the ONNX model
        opset_version: ONNX opset version (11-20, default 17)
        validate: Whether to validate the exported model
        model_name: Model name embedded in ONNX metadata

    Returns:
        True if export and validation successful, False otherwise

    Example:
        >>> success = export_to_onnx(model, X_test[:1], "model.onnx")
        >>> if success:
        ...     print("Model exported successfully!")

    Note:
        For deployment in MATLAB/LabVIEW/C++, use the exported .onnx file
        with the appropriate ONNX runtime for your target platform.
    """
    import warnings

    preprocessing = getattr(model, "_wavedl_preprocessing", {})
    if preprocessing.get("input_transform", "none") != "none":
        model = ModelWithInputTransform(model, preprocessing)

    # Wrap model with de-normalization if requested
    if include_denorm:
        if scaler is None:
            raise ValueError("scaler must be provided when include_denorm=True")
        logging.info("   Wrapping model with de-normalization layer (scaler embedded)")
        model = ModelWithDenormalization(
            model=model, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_
        )

    # Validate opset up front (the documented supported range is 11-20) so a
    # bad --export_opset fails with a clear message rather than deep in the exporter.
    if not (11 <= opset_version <= 20):
        raise ValueError(
            f"export_opset must be between 11 and 20, got {opset_version}."
        )

    # Ensure model is in eval mode on CPU for consistent export
    model = model.cpu()
    model.eval()
    sample_input = sample_input.detach().cpu()

    # Determine input/output names based on dimensions
    input_dims = sample_input.ndim - 2  # Exclude batch and channel
    if input_dims == 1:
        spatial_desc = "1D signal (length)"
    elif input_dims == 2:
        spatial_desc = "2D image (height, width)"
    else:
        spatial_desc = f"{input_dims}D volume"

    # Build dynamic axes for variable batch size
    dynamic_axes = {"input": {0: "batch_size"}, "predictions": {0: "batch_size"}}

    logging.info(f"📦 Exporting model to ONNX (opset {opset_version})...")
    logging.info(f"   Input shape: {tuple(sample_input.shape)} ({spatial_desc})")

    import tempfile

    output = Path(output_path)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".wavedl-export-", dir=output.parent
        ) as staging_dir:
            staged_path = str(Path(staging_dir) / output.name)
            return _export_staged_onnx(
                model,
                sample_input,
                staged_path,
                output,
                opset_version,
                dynamic_axes,
                validate,
                model_name,
                include_denorm,
                preprocessing,
            )
    except Exception as e:
        logging.error(f"   ✘ ONNX export failed: {e}")
        return False


def _export_staged_onnx(
    model,
    sample_input,
    staged_path,
    output,
    opset_version,
    dynamic_axes,
    validate,
    model_name,
    include_denorm,
    preprocessing=None,
):
    import warnings

    import onnx

    # Export with comprehensive settings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # PyTorch 2.9 made the dynamo exporter the default. Its
        # ``dynamic_axes`` compatibility path can leave dense output batch
        # metadata fixed, and Resize models may remain at opset 18 after a
        # failed conversion to the requested opset. The TorchScript exporter
        # honors both contracts across WaveDL's supported PyTorch versions.
        export_kwargs = {}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        torch.onnx.export(
            model,
            sample_input,
            staged_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,  # Optimize for inference
            input_names=["input"],
            output_names=["predictions"],
            dynamic_axes=dynamic_axes,
            verbose=False,
            **export_kwargs,
        )

    has_embedded_input_transform = (preprocessing or {}).get(
        "input_transform", "none"
    ) != "none"
    onnx_model = onnx.load(staged_path)
    onnx.helper.set_model_props(
        onnx_model,
        {
            "model_name": model_name,
            "output_units": "physical" if include_denorm else "normalized",
            "input_shape": str(tuple(sample_input.shape[1:])),
            "preprocessing": json.dumps(preprocessing or {}, sort_keys=True),
            "input_units": "raw",
            "input_transform_embedded": "true"
            if has_embedded_input_transform
            else "false",
        },
    )
    onnx.checker.check_model(onnx_model)
    # Re-save with embedded tensors, avoiding dangling temporary external-data files.
    onnx.save_model(onnx_model, staged_path, save_as_external_data=False)

    # Validate exported model
    if validate and not _validate_onnx_export(model, sample_input, staged_path):
        return False
    os.replace(staged_path, output)
    logging.info(f"   ✔ Export completed: {output}")
    return True


def _validate_onnx_export(
    pytorch_model: nn.Module,
    sample_input: torch.Tensor,
    onnx_path: str,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> bool:
    """
    Validate ONNX model by comparing outputs with PyTorch model.

    Args:
        pytorch_model: Original PyTorch model
        sample_input: Input tensor for comparison
        onnx_path: Path to exported ONNX model
        rtol: Relative tolerance for numerical comparison
        atol: Absolute tolerance for numerical comparison

    Returns:
        True if validation passes, False otherwise
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        logging.warning(
            "   ⚠ ONNX validation requires onnx and onnxruntime; install both or explicitly use validate=False."
        )
        return False

    logging.info("   Validating ONNX model...")

    try:
        # 1. Check ONNX model structure
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        logging.info("   ✔ ONNX model structure valid")

        # 2. Compare numerical outputs
        # PyTorch inference
        pytorch_model.eval()
        with torch.inference_mode():
            pytorch_output = pytorch_model(sample_input.cpu()).numpy()

        # ONNX Runtime inference
        ort_session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        onnx_output = ort_session.run(None, {"input": sample_input.numpy()})[0]

        # Numerical comparison (scale absolute tolerance per target/channel when
        # physical-unit de-normalization is embedded so large scales like GPa
        # do not trigger false positives near zero without blinding small-scale
        # targets/channels).
        scaler_scale = getattr(pytorch_model, "scaler_scale", None)
        if isinstance(scaler_scale, torch.Tensor) and scaler_scale.numel() > 0:
            scale_np = np.abs(scaler_scale.detach().cpu().numpy()).astype(np.float64)
            if not np.isfinite(scale_np).all():
                logging.warning("   ⚠ Non-finite scaler_scale during ONNX validation")
                return False
            atol_arr = atol * np.maximum(1.0, scale_np)
            if pytorch_output.ndim == 4 and atol_arr.ndim == 1:
                atol_arr = atol_arr.reshape(1, -1, 1, 1)
            elif atol_arr.ndim == pytorch_output.ndim - 1:
                atol_arr = np.expand_dims(atol_arr, axis=0)
            diff = np.abs(pytorch_output - onnx_output)
            max_diff = float(diff.max()) if diff.size else 0.0
            is_close = bool(
                np.all(
                    np.isfinite(pytorch_output)
                    & np.isfinite(onnx_output)
                    & (diff <= atol_arr + rtol * np.abs(onnx_output))
                )
            )
        else:
            diff = np.abs(pytorch_output - onnx_output)
            max_diff = float(diff.max()) if diff.size else 0.0
            is_close = bool(
                np.allclose(pytorch_output, onnx_output, rtol=rtol, atol=atol)
            )

        if is_close:
            logging.info(f"   ✔ Numerical validation passed (max diff: {max_diff:.2e})")
            return True
        else:
            logging.warning(f"   ⚠ Numerical mismatch (max diff: {max_diff:.2e})")
            return False

    except Exception as e:
        logging.warning(f"   ⚠ Validation error: {e}")
        return False


def get_onnx_model_info(onnx_path: str) -> dict:
    """
    Get metadata from exported ONNX model.

    Returns:
        Dictionary with model information
    """
    try:
        import onnx

        model = onnx.load(onnx_path)

        input_info = model.graph.input[0]
        output_info = model.graph.output[0]

        return {
            "opset_version": model.opset_import[0].version,
            "input_name": input_info.name,
            "input_shape": [
                d.dim_value or "dynamic" for d in input_info.type.tensor_type.shape.dim
            ],
            "output_name": output_info.name,
            "output_shape": [
                d.dim_value or "dynamic" for d in output_info.type.tensor_type.shape.dim
            ],
            "file_size_mb": Path(onnx_path).stat().st_size / (1024 * 1024),
        }
    except Exception as e:
        return {"error": str(e)}


# ==============================================================================
# METRICS & VISUALIZATION
# ==============================================================================
_FIELD_METRIC_CHUNK_BYTES = 32 * 1024 * 1024


def _compute_field_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Score dense ``(N, C, *spatial)`` fields in bounded-memory float64 chunks.

    Per-channel statistics pool samples and spatial positions, matching
    ``r2_score``/``calc_pearson`` on ``flatten_targets_by_channel`` output.
    """
    channels = y_true.shape[1]
    values_per_sample = max(1, int(np.prod(y_true.shape[1:])))
    chunk = max(1, _FIELD_METRIC_CHUNK_BYTES // (values_per_sample * 8))
    tracker = StreamingFieldMetrics(channels, track_relative_l2=True)
    for start in range(0, len(y_true), chunk):
        # float64 before squaring: physical fields may overflow float32 squares.
        true_chunk = np.asarray(y_true[start : start + chunk], dtype=np.float64)
        pred_chunk = np.asarray(y_pred[start : start + chunk], dtype=np.float64)
        if not np.isfinite(true_chunk).all() or not np.isfinite(pred_chunk).all():
            raise ValueError("Regression metrics require finite values.")
        tracker.update(true_chunk, pred_chunk)

    r2_values, correlation_values = tracker.per_channel()
    count = tracker.count
    with np.errstate(invalid="ignore", divide="ignore"):
        mae_per_channel = tracker.sum_absolute_physical_error / count
        mse_per_channel = tracker.sum_squared_error / count
        relative_l2_per_channel = tracker.sum_relative_l2 / tracker.sample_count
    metrics = {
        "r2_score": float(np.mean(r2_values)) if count >= 2 else float("nan"),
        "pearson_corr": (
            float(np.mean(correlation_values)) if count >= 3 else float("nan")
        ),
        # Every channel has the same element count, so channel means pool.
        "mae_avg": float(np.mean(mae_per_channel)),
        "rmse": float(np.sqrt(np.mean(mse_per_channel))),
        "relative_l2": float(np.mean(relative_l2_per_channel)),
    }
    for i in range(channels):
        metrics[f"mae_p{i}"] = float(mae_per_channel[i])
        metrics[f"rmse_p{i}"] = float(np.sqrt(mse_per_channel[i]))
        metrics[f"relative_l2_p{i}"] = float(relative_l2_per_channel[i])
    return metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute comprehensive regression metrics."""
    y_true = canonicalize_targets(y_true)
    y_pred = canonicalize_targets(y_pred)
    if np.iscomplexobj(y_true) or np.iscomplexobj(y_pred):
        raise ValueError("Regression metrics require real-valued data.")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}."
        )

    if y_true.ndim > 2:
        return _compute_field_metrics(y_true, y_pred)

    # Physical quantities can exceed float32's safe range for squaring even
    # though each individual value remains finite.
    y_true = y_true.astype(np.float64, copy=False)
    y_pred = y_pred.astype(np.float64, copy=False)
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Regression metrics require finite values.")

    # Handle single-sample case
    if len(y_true) == 1:
        metrics = {
            "r2_score": float("nan"),  # R² undefined for single sample
            "pearson_corr": float("nan"),  # Correlation undefined for single sample
            "mae_avg": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(np.mean((y_true - y_pred) ** 2)),
        }
    else:
        metrics = {
            "r2_score": r2_score(y_true.astype(np.float64), y_pred.astype(np.float64)),
            "pearson_corr": calc_pearson(y_true, y_pred),
            "mae_avg": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(np.mean((y_true - y_pred) ** 2)),
        }

    # Per-parameter MAE
    for i in range(y_true.shape[1]):
        metrics[f"mae_p{i}"] = mean_absolute_error(y_true[:, i], y_pred[:, i])

    return metrics


def _needs_float64_physical(scaler: Any, y_true: np.ndarray | None = None) -> bool:
    """Return True when float32 physical outputs would lose precision on large offsets."""
    if y_true is not None and np.asarray(y_true).dtype == np.float64:
        return True
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    if mean is None or scale is None:
        return False
    mean_arr = np.asarray(mean, dtype=np.float64)
    scale_arr = np.maximum(np.abs(np.asarray(scale, dtype=np.float64)), 1e-12)
    f32_eps = float(np.finfo(np.float32).eps)
    return bool(np.any(np.abs(mean_arr) * f32_eps > 1e-4 * scale_arr))


def _denormalize_predictions(
    scaler: Any,
    y_pred_scaled: np.ndarray,
    y_true: np.ndarray | None = None,
) -> np.ndarray:
    """Inverse-transform normalized model predictions, preserving float64 precision when needed."""
    arr = np.asarray(y_pred_scaled)
    # Vector targets are compact so float64 is essentially free; dense fields
    # promote when ground truth is float64 or the physical offset exceeds float32 resolution.
    if arr.ndim <= 2 or _needs_float64_physical(scaler, y_true):
        arr = arr.astype(np.float64, copy=False)
    return scaler.inverse_transform(arr)


def _metrics_from_streaming_tracker(
    tracker: StreamingFieldMetrics, *, is_field: bool
) -> dict[str, float]:
    """Format a ``StreamingFieldMetrics`` accumulator into the standard metrics dict."""
    channels = tracker.channels
    r2_values, correlation_values = tracker.per_channel()
    count = tracker.count
    with np.errstate(invalid="ignore", divide="ignore"):
        mae_per_channel = tracker.sum_absolute_physical_error / count
        mse_per_channel = tracker.sum_squared_error / count
        if is_field:
            relative_l2_per_channel = tracker.sum_relative_l2 / tracker.sample_count

    metrics: dict[str, float] = {
        "r2_score": float(np.mean(r2_values)) if count >= 2 else float("nan"),
        "pearson_corr": (
            float(np.mean(correlation_values)) if count >= 3 else float("nan")
        ),
        "mae_avg": float(np.mean(mae_per_channel)),
        "rmse": float(np.sqrt(np.mean(mse_per_channel))),
    }
    if is_field:
        metrics["relative_l2"] = float(np.mean(relative_l2_per_channel))
    for i in range(channels):
        metrics[f"mae_p{i}"] = float(mae_per_channel[i])
        if is_field:
            metrics[f"rmse_p{i}"] = float(np.sqrt(mse_per_channel[i]))
            metrics[f"relative_l2_p{i}"] = float(relative_l2_per_channel[i])
    return metrics


@contextmanager
def _atomic_csv_file(path: Path):
    """Write CSV output to a sibling temp file and atomically replace on success."""
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def _dense_prediction_archive(
    path: Path,
    shape: tuple[int, ...],
    channel_names: list[str],
    target_dtype: np.dtype,
    prediction_dtype: np.dtype,
):
    """Write dense NPZ members incrementally and publish the completed archive."""
    with (
        TemporaryDirectory(prefix=".wavedl-predictions-", dir=path.parent) as scratch,
        TemporaryFile(dir=scratch) as prediction_file,
        TemporaryFile(dir=scratch) as error_file,
    ):
        staged = Path(scratch) / path.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            # A zip archive can write one member at a time. Stream the targets
            # directly into it and spool predictions and errors on disk.
            with archive.open("target.npy", "w", force_zip64=True) as target_file:
                for file, dtype in (
                    (target_file, target_dtype),
                    (prediction_file, prediction_dtype),
                    (error_file, np.result_type(target_dtype, prediction_dtype)),
                ):
                    np.lib.format.write_array_header_2_0(
                        file,
                        {
                            "descr": np.lib.format.dtype_to_descr(dtype),
                            "fortran_order": False,
                            "shape": shape,
                        },
                    )
                yield target_file, prediction_file, error_file
            for file, name in (
                (prediction_file, "prediction.npy"),
                (error_file, "error.npy"),
            ):
                file.seek(0)
                with archive.open(name, "w", force_zip64=True) as member:
                    shutil.copyfileobj(file, member)
            with archive.open("channel_names.npy", "w") as member:
                np.save(
                    member, np.asarray(channel_names, dtype=str), allow_pickle=False
                )
        staged.replace(path)


@torch.inference_mode()
def _run_streaming_manifest_evaluation(
    model: nn.Module,
    scaler: Any,
    X_test: ManifestInputs,
    y_test: ManifestTargets,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int,
    target_shape: tuple[int, ...],
    output_dir: Path,
    param_names: list[str] | None,
    save_predictions_flag: bool,
    plot_flag: bool,
    verbose_flag: bool,
) -> tuple[dict[str, float], float, np.ndarray | None, np.ndarray | None, Path | None]:
    """Stream manifest inference and scoring in bounded O(batch_size) memory.

    Denormalizes every batch in float64 so large-offset physical quantities never
    suffer float32 quantization, accumulates exact metrics via
    ``StreamingFieldMetrics``, streams prediction outputs to disk, and
    keeps only bounded previews for console display and dense field plots.
    """
    import time

    model = model.to(device)
    model.eval()

    resolved_workers = num_workers
    if resolved_workers < 0:
        if len(X_test) <= batch_size:
            resolved_workers = 0
        else:
            try:
                from multiprocessing.shared_memory import SharedMemory

                _probe = SharedMemory(create=True, size=64)
                _probe.close()
                _probe.unlink()
                resolved_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
            except Exception:
                resolved_workers = 0

    loader = DataLoader(
        X_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=resolved_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=memmap_worker_init_fn if resolved_workers > 0 else None,
    )

    is_field = len(target_shape) > 1
    channels = target_shape[0]
    if param_names is None or len(param_names) != channels:
        prefix = "C" if is_field else "P"
        resolved_names = [f"{prefix}{i}" for i in range(channels)]
    else:
        resolved_names = list(param_names)

    if hasattr(scaler, "scale_") and len(scaler.scale_) != channels:
        raise ValueError(
            f"Scaler output dimension ({len(scaler.scale_)}) doesn't match "
            f"target channel dimension ({channels}). "
            "This may indicate a mismatched checkpoint or scaler."
        )

    preprocessing = getattr(model, "_wavedl_preprocessing", None) or {}
    has_input_transform = preprocessing.get("input_transform", "none") != "none"

    tracker = StreamingFieldMetrics(channels, track_relative_l2=is_field)

    # Preview buffers for --verbose (<= 20 samples) and --plot (<= 3 for dense fields)
    if plot_flag and not is_field:
        preview_limit: int | None = (
            None  # Retain vector points for scatter/diagnostic plots
        )
    else:
        preview_limit = max(20 if verbose_flag else 0, 3 if plot_flag else 0)
    preview_true_chunks: list[np.ndarray] = []
    preview_pred_chunks: list[np.ndarray] = []
    preview_collected = 0

    saved_path: Path | None = None
    csv_writer = None
    dense_files = None

    inference_start = time.time()
    with ExitStack() as outputs:
        if save_predictions_flag and is_field:
            saved_path = output_dir / "predictions.npz"
            target_dtype = y_test.dtype
            prediction_dtype = (
                np.dtype(np.float64)
                if target_dtype == np.float64 or _needs_float64_physical(scaler)
                else np.dtype(np.float32)
            )
            dense_files = outputs.enter_context(
                _dense_prediction_archive(
                    saved_path,
                    y_test.shape,
                    resolved_names,
                    target_dtype,
                    prediction_dtype,
                )
            )
        elif save_predictions_flag:
            saved_path = output_dir / "predictions.csv"
            csv_file = outputs.enter_context(_atomic_csv_file(saved_path))
            csv_writer = csv.writer(csv_file)
            header = (
                [f"True_{name}" for name in resolved_names]
                + [f"Pred_{name}" for name in resolved_names]
                + [
                    col
                    for name in resolved_names
                    for col in (f"Error_{name}", f"AbsError_{name}")
                ]
            )
            csv_writer.writerow(header)

        target_iter = iter(y_test.iter_batches(batch_size=batch_size))
        for batch in tqdm(loader, desc="Inference", leave=False):
            batch_x = batch[0] if isinstance(batch, (list, tuple)) else batch
            batch_x = batch_x.to(device, non_blocking=True)
            if has_input_transform:
                batch_x = transform_inputs(batch_x, preprocessing)
            output = model(batch_x)
            if (
                not isinstance(output, torch.Tensor)
                or output.ndim not in (2, 4)
                or len(output) != len(batch_x)
            ):
                raise ValueError(
                    "Model must return a tensor of vectors (N,T) or fields (N,C,H,W), preserving batch size."
                )
            preds_scaled = output.detach().float().cpu().numpy()
            if not np.isfinite(preds_scaled).all():
                raise FloatingPointError("Model produced non-finite predictions.")
            if tuple(preds_scaled.shape[1:]) != tuple(target_shape):
                raise ValueError(
                    f"Model produced target shape {tuple(preds_scaled.shape[1:])}, "
                    f"expected {tuple(target_shape)} from checkpoint/data metadata."
                )

            try:
                batch_true = next(target_iter)
            except StopIteration as exc:
                raise ValueError(
                    "Manifest target stream ended before input batches completed."
                ) from exc
            if len(batch_true) != len(preds_scaled):
                raise ValueError(
                    f"Manifest input/target batch mismatch: {len(preds_scaled)} vs {len(batch_true)}."
                )

            batch_pred = scaler.inverse_transform(preds_scaled.astype(np.float64))
            if not np.isfinite(batch_pred).all():
                raise FloatingPointError(
                    "De-normalization produced non-finite predictions."
                )

            batch_true64 = np.asarray(batch_true, dtype=np.float64)
            batch_pred64 = np.asarray(batch_pred, dtype=np.float64)
            tracker.update(batch_true64, batch_pred64)

            if csv_writer is not None:
                errors = batch_pred64 - batch_true64
                abs_errors = np.abs(errors)
                for row_idx in range(len(batch_true64)):
                    row = (
                        batch_true64[row_idx].tolist()
                        + batch_pred64[row_idx].tolist()
                        + [
                            val
                            for col_idx in range(channels)
                            for val in (
                                float(errors[row_idx, col_idx]),
                                float(abs_errors[row_idx, col_idx]),
                            )
                        ]
                    )
                    csv_writer.writerow(row)
            elif dense_files is not None:
                target = np.ascontiguousarray(batch_true, dtype=target_dtype)
                prediction = np.ascontiguousarray(batch_pred, dtype=prediction_dtype)
                target_file, prediction_file, error_file = dense_files
                target_file.write(target)
                prediction_file.write(prediction)
                error_file.write(prediction - target)

            if preview_limit is None:
                preview_true_chunks.append(batch_true64)
                preview_pred_chunks.append(batch_pred64)
            elif preview_collected < preview_limit:
                take = min(len(batch_true64), preview_limit - preview_collected)
                preview_true_chunks.append(batch_true64[:take])
                preview_pred_chunks.append(batch_pred64[:take])
                preview_collected += take
    inference_time = time.time() - inference_start

    if saved_path is not None:
        logging.info(f"   ✔ Predictions saved to: {saved_path}")

    metrics = _metrics_from_streaming_tracker(tracker, is_field=is_field)
    preview_true = (
        np.concatenate(preview_true_chunks, axis=0) if preview_true_chunks else None
    )
    preview_pred = (
        np.concatenate(preview_pred_chunks, axis=0) if preview_pred_chunks else None
    )
    return metrics, inference_time, preview_true, preview_pred, saved_path


def print_results(
    y_true: np.ndarray | None,
    y_pred: np.ndarray | None,
    metrics: dict[str, float],
    param_names: list | None = None,
    verbose: bool = False,
    *,
    total_samples: int | None = None,
    target_shape: tuple[int, ...] | None = None,
):
    """Print formatted test results."""
    if y_true is not None and y_pred is not None:
        y_true = canonicalize_targets(y_true)
        y_pred = canonicalize_targets(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}."
            )
        n_params = y_true.shape[1]
        is_field = y_true.ndim > 2
        n_samples = total_samples if total_samples is not None else len(y_true)
    else:
        if target_shape is None:
            raise ValueError(
                "target_shape must be provided when y_true/y_pred are omitted."
            )
        n_params = target_shape[0]
        is_field = len(target_shape) > 1
        n_samples = total_samples or 0

    if param_names is None or len(param_names) != n_params:
        param_names = [f"P{i}" for i in range(n_params)]

    # Overall metrics
    print("\n" + "=" * 80)
    print("OVERALL FIELD TEST RESULTS" if is_field else "OVERALL TEST RESULTS")
    print("=" * 80)
    print(f"Samples:          {n_samples}")
    print(f"R² Score:         {metrics['r2_score']:.6f}")
    print(f"Pearson Corr:     {metrics['pearson_corr']:.6f}")
    print(f"RMSE:             {metrics['rmse']:.6f}")
    print(f"MAE (Avg):        {metrics['mae_avg']:.6f}")
    if is_field:
        print(f"Relative L2:      {metrics['relative_l2']:.6f}")
    print("=" * 80)

    # Per-parameter MAE
    print("\nPER-CHANNEL MAE:" if is_field else "\nPER-PARAMETER MAE:")
    print("-" * 80)
    for i, name in enumerate(param_names):
        print(f"  {name:12s}: {metrics[f'mae_p{i}']:.6f}")
    print("-" * 80)

    # Sample-wise predictions (if verbose)
    if verbose and y_true is not None and y_pred is not None and is_field:
        print("\nSAMPLE-WISE FIELD SUMMARY:")
        print("-" * 80)
        for sample_idx in range(min(len(y_true), 20)):
            for channel_idx, name in enumerate(param_names):
                true_map = y_true[sample_idx, channel_idx]
                pred_map = y_pred[sample_idx, channel_idx]
                mae = np.mean(np.abs(pred_map - true_map))
                print(
                    f"  sample={sample_idx:<4d} channel={name:<12s} "
                    f"true=[{true_map.min():.4g}, {true_map.max():.4g}] "
                    f"pred=[{pred_map.min():.4g}, {pred_map.max():.4g}] "
                    f"mae={mae:.4g}"
                )
        print("-" * 80)
    elif verbose and y_true is not None and y_pred is not None:
        print("\nSAMPLE-WISE PREDICTIONS:")
        print("=" * 80)
        header = "ID   | " + " | ".join([f"{name:>8s}" for name in param_names])
        print(header)
        print("-" * 80)

        for i in range(min(len(y_true), 20)):  # Limit to first 20 samples
            true_str = " | ".join([f"{val:8.4f}" for val in y_true[i]])
            pred_str = " | ".join([f"{val:8.4f}" for val in y_pred[i]])
            print(f"TRUE | {true_str}")
            print(f"PRED | {pred_str}")
            print("-" * 80)

        if n_samples > 20:
            print(f"... ({n_samples - 20} more samples)")


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
    param_names: list | None = None,
):
    """Save vectors to CSV or dense fields to compressed NPZ."""
    y_true = canonicalize_targets(y_true)
    y_pred = canonicalize_targets(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}."
        )
    if param_names is None or len(param_names) != y_true.shape[1]:
        prefix = "C" if y_true.ndim > 2 else "P"
        param_names = [f"{prefix}{i}" for i in range(y_true.shape[1])]
    if y_true.ndim > 2:
        path = Path(output_path)
        if path.suffix.lower() != ".npz":
            path = path.with_suffix(".npz")
        names = np.asarray(param_names, dtype=str)
        np.savez_compressed(
            path,
            target=y_true,
            prediction=y_pred,
            error=y_pred - y_true,
            channel_names=names,
        )
        logging.info(f"   ✔ Dense predictions saved to: {path}")
        return

    # Create DataFrame
    columns = [f"True_{name}" for name in param_names] + [
        f"Pred_{name}" for name in param_names
    ]
    data = np.hstack([y_true, y_pred])
    df = pd.DataFrame(data, columns=columns)

    # Add error columns
    for i, name in enumerate(param_names):
        df[f"Error_{name}"] = df[f"Pred_{name}"] - df[f"True_{name}"]
        df[f"AbsError_{name}"] = np.abs(df[f"Error_{name}"])

    df.to_csv(output_path, index=False)
    logging.info(f"   ✔ Predictions saved to: {output_path}")


def plot_field_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path,
    param_names: list[str] | None = None,
    formats: list[str] | None = None,
    max_samples: int = 3,
) -> None:
    """Plot target, prediction, and error maps for representative samples."""

    y_true = canonicalize_targets(y_true)
    y_pred = canonicalize_targets(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 4:
        raise ValueError(
            "Field plotting expects matching (N,C,H,W) arrays, got "
            f"{y_true.shape} and {y_pred.shape}."
        )

    formats = formats or ["png"]
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    channel_count = y_true.shape[1]
    names = (
        param_names
        if param_names is not None and len(param_names) == channel_count
        else [f"C{i}" for i in range(channel_count)]
    )
    shown_channels = min(channel_count, 6)

    for sample_idx in range(min(len(y_true), max_samples)):
        fig, axes = plt.subplots(
            shown_channels,
            3,
            figsize=(10, max(3.0, 2.8 * shown_channels)),
            squeeze=False,
            constrained_layout=True,
        )
        for channel_idx in range(shown_channels):
            truth = y_true[sample_idx, channel_idx]
            prediction = y_pred[sample_idx, channel_idx]
            error = prediction - truth
            value_min = float(min(np.nanmin(truth), np.nanmin(prediction)))
            value_max = float(max(np.nanmax(truth), np.nanmax(prediction)))
            error_limit = float(np.nanmax(np.abs(error)))
            if value_min == value_max:
                value_max = value_min + 1e-12
            error_limit = max(error_limit, 1e-12)

            true_image = axes[channel_idx, 0].imshow(
                truth, cmap="viridis", vmin=value_min, vmax=value_max, aspect="auto"
            )
            axes[channel_idx, 1].imshow(
                prediction,
                cmap="viridis",
                vmin=value_min,
                vmax=value_max,
                aspect="auto",
            )
            error_image = axes[channel_idx, 2].imshow(
                error,
                cmap="RdBu_r",
                vmin=-error_limit,
                vmax=error_limit,
                aspect="auto",
            )
            axes[channel_idx, 0].set_ylabel(names[channel_idx])
            fig.colorbar(true_image, ax=axes[channel_idx, :2], shrink=0.8)
            fig.colorbar(error_image, ax=axes[channel_idx, 2], shrink=0.8)
            for axis in axes[channel_idx]:
                axis.set_xticks([])
                axis.set_yticks([])

        axes[0, 0].set_title("Target")
        axes[0, 1].set_title("Prediction")
        axes[0, 2].set_title("Error")
        fig.suptitle(f"Dense output sample {sample_idx}")

        try:
            for fmt in formats:
                normalized_format = fmt.lower().strip(".")
                path = (
                    output_path / f"field_sample_{sample_idx:03d}.{normalized_format}"
                )
                fig.savefig(path, dpi=FIGURE_DPI, format=normalized_format)
        finally:
            plt.close(fig)

    if channel_count > shown_channels:
        logging.warning(
            f"Field plots show the first {shown_channels}/{channel_count} channels."
        )
    logging.info(
        f"   ✔ Saved dense field plots for {min(len(y_true), max_samples)} sample(s)"
    )


def plot_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path,
    param_names: list | None = None,
    formats: list | None = None,
):
    """Generate and save publication-quality plots with consistent LaTeX styling.

    Generates 10 plot types:
    1. Scatter plot (predictions vs ground truth)
    2. Error histogram (error distribution)
    3. Residual plot (residual vs predicted)
    4. Bland-Altman plot (method comparison)
    5. Q-Q plot (normality of errors)
    6. Correlation heatmap (error correlations between parameters)
    7. Relative error plot (% error vs true value)
    8. Cumulative error distribution (CDF)
    9. Prediction vs sample index
    10. Error box plot

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        output_dir: Directory to save plots
        param_names: Optional parameter names for labels
        formats: List of output formats (png, pdf, svg, eps, tiff)
    """
    y_true = canonicalize_targets(y_true)
    y_pred = canonicalize_targets(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}."
        )
    if y_true.ndim > 2:
        plot_field_results(
            y_true,
            y_pred,
            output_dir,
            param_names=param_names,
            formats=formats,
        )
        return

    n_params = y_true.shape[1]

    if formats is None:
        formats = ["png"]

    if param_names is None or len(param_names) != n_params:
        param_names = [f"P{i}" for i in range(n_params)]

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    def save_figure(fig, basename):
        """Save figure in all requested formats."""
        saved_formats = []
        try:
            for fmt in formats:
                fmt = fmt.lower().strip(".")
                filepath = output_dir / f"{basename}.{fmt}"
                fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight", format=fmt)
                saved_formats.append(fmt)
        finally:
            plt.close(fig)
        logging.info(f"   ✔ Saved: {basename} ({', '.join(saved_formats)})")

    # 1. Scatter plot - predictions vs ground truth
    fig = plot_scientific_scatter(y_true, y_pred, param_names=param_names)
    save_figure(fig, "scatter_all")

    # 2. Error histogram - error distribution per parameter
    fig = plot_error_histogram(y_true, y_pred, param_names=param_names)
    save_figure(fig, "error_histogram")

    # 3. Residual plot - residual vs predicted value
    fig = plot_residuals(y_true, y_pred, param_names=param_names)
    save_figure(fig, "residuals")

    # 4. Bland-Altman plot - method agreement analysis
    fig = plot_bland_altman(y_true, y_pred, param_names=param_names)
    save_figure(fig, "bland_altman")

    # 5. Q-Q plot - check error normality
    fig = plot_qq(y_true, y_pred, param_names=param_names)
    save_figure(fig, "qq_plot")

    # 6. Correlation heatmap - error correlations (if multi-output)
    if n_params >= 2:
        fig = plot_correlation_heatmap(y_true, y_pred, param_names=param_names)
        save_figure(fig, "error_correlation")

    # 7. Relative error plot - % error vs true value
    fig = plot_relative_error(y_true, y_pred, param_names=param_names)
    save_figure(fig, "relative_error")

    # 8. Cumulative error distribution (CDF)
    fig = plot_error_cdf(y_true, y_pred, param_names=param_names)
    save_figure(fig, "error_cdf")

    # 9. Prediction vs sample index
    fig = plot_prediction_vs_index(y_true, y_pred, param_names=param_names)
    save_figure(fig, "prediction_vs_index")

    # 10. Error box plot
    fig = plot_error_boxplot(y_true, y_pred, param_names=param_names)
    save_figure(fig, "error_boxplot")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    for _stream in (sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if callable(_reconfigure):
            with suppress(Exception):
                _reconfigure(errors="replace")

    args = parse_args()
    configure_tf32(args)
    from wavedl.models import import_model_modules

    import_model_modules(args.import_modules)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("Tester")

    # Device (CUDA > MPS > CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Peek training metadata (prefers safe training_meta.json, falls back to legacy .pkl)
    # before loading data so shallow 3D volumes (D <= 16 or W <= 4) automatically
    # receive input_channels=1 instead of being misclassified as multi-channel 2D.
    meta_in_shape = None
    meta_target_shape = None
    meta_model_name = None
    meta_in_channels = None
    try:
        _meta = load_training_meta(args.checkpoint, allow_pickle=args.allow_pickle)
        if isinstance(_meta, dict):
            meta_in_shape = _meta.get("in_shape")
            meta_in_channels = _meta.get("in_channels")
            meta_model_name = _meta.get("model_name")
            if _meta.get("target_shape") is not None:
                meta_target_shape = tuple(_meta["target_shape"])
    except ValueError as meta_err:
        if "--allow_pickle" in str(meta_err):
            raise
    except Exception:
        pass

    if args.input_channels is not None:
        effective_input_channels = args.input_channels
    elif meta_in_channels is not None and meta_in_channels > 1:
        effective_input_channels = meta_in_channels
    elif meta_in_shape is not None and len(meta_in_shape) == 3:
        effective_input_channels = 1
    else:
        effective_input_channels = None

    export_only = (
        args.export == "onnx"
        and not args.save_predictions
        and not args.plot
        and not args.verbose
    )
    is_manifest_input = (
        str(args.data_path).lower().endswith(".txt") or args.format == "manifest"
    )

    # Load test data: skip target loading in export-only mode and keep manifest
    # targets lazy so large-scale evaluations stream in bounded memory.
    load_kwargs: dict[str, Any] = {
        "format": args.format,
        "input_key": args.input_key,
        "output_key": args.output_key,
        "input_channels": effective_input_channels,
        "allow_pickle": args.allow_pickle,
    }
    if export_only:
        load_kwargs["load_targets"] = False
        load_kwargs["max_samples"] = 1
    elif is_manifest_input:
        load_kwargs["lazy_targets"] = True

    X_test, y_test = load_data_for_inference(args.data_path, **load_kwargs)

    data_in_shape = tuple(X_test.shape[2:])

    if meta_in_shape is not None:
        in_shape = tuple(meta_in_shape)
        # Ensure data tensor matches training-time channel expectations.
        # If checkpoint says 3D (e.g., in_shape=(8,64,64)) but load_test_data
        # treated it as multi-channel 2D, add the missing channel dimension.
        expected_ndim = len(in_shape) + 2  # batch + channel + spatial
        if isinstance(X_test, torch.Tensor) and X_test.ndim == expected_ndim - 1:
            X_test = X_test.unsqueeze(1)
            logger.info(
                f"   Added channel dim to match checkpoint: {tuple(X_test.shape)}"
            )
        elif (
            isinstance(X_test, torch.Tensor)
            and X_test.ndim == expected_ndim + 1
            and X_test.shape[1] == 1
            and X_test.shape[2] == 1
            and tuple(X_test.shape[3:]) == in_shape
        ):
            X_test = X_test.squeeze(2)
            logger.info(
                f"   Removed redundant singleton dim to match checkpoint: {tuple(X_test.shape)}"
            )
        if in_shape != tuple(X_test.shape[2:]):
            raise ValueError(
                f"Input spatial shape from data {tuple(X_test.shape[2:])} does not match "
                f"checkpoint in_shape {in_shape}. Pass --input_channels to override "
                f"channel detection or verify test data dimensions."
            )
    else:
        in_shape = data_in_shape

    # Determine if we have ground truth targets
    has_targets = y_test is not None
    data_target_shape = tuple(y_test.shape[1:]) if has_targets else None
    if (
        meta_target_shape is not None
        and data_target_shape is not None
        and meta_target_shape != data_target_shape
    ):
        raise ValueError(
            f"Checkpoint expects target shape {meta_target_shape}, but test data "
            f"contains {data_target_shape}."
        )
    target_shape = meta_target_shape or data_target_shape

    # Determine output size: from targets, from --out_size, or from scaler
    if args.out_size is not None:
        if has_targets and args.out_size != y_test.shape[1]:
            raise ValueError(
                f"--out_size={args.out_size} conflicts with the {y_test.shape[1]} "
                f"target parameter/channel(s) present in the data file. Omit "
                f"--out_size to use the detected count, or fix the mismatch."
            )
        out_size = args.out_size
        logger.info(f"   Using explicit --out_size={out_size}")
    elif has_targets:
        out_size = y_test.shape[1]
    else:
        # Infer from checkpoint scaler (prefers safe scaler.json, falls back to legacy .pkl)
        temp_scaler, temp_scaler_path = load_scaler(
            args.checkpoint, fallback_parent=True, allow_pickle=args.allow_pickle
        )
        if temp_scaler is not None and temp_scaler_path is not None:
            out_size = len(temp_scaler.scale_)
            target_shape = target_shape or scaler_target_shape(temp_scaler, out_size)
            logger.info(f"   Inferred out_size={out_size} from {temp_scaler_path.name}")
        else:
            raise ValueError(
                "Cannot determine output size. Provide targets, --out_size, "
                "or ensure scaler.json/scaler.pkl exists in checkpoint directory."
            )

    # Load model and scaler
    logger.info(f"Loading checkpoint from: {args.checkpoint}")
    if target_shape is None:
        shape_scaler, _ = load_scaler(
            args.checkpoint, fallback_parent=True, allow_pickle=args.allow_pickle
        )
        if shape_scaler is not None:
            target_shape = scaler_target_shape(shape_scaler, out_size)
    target_shape = target_shape or (out_size,)
    if args.input_channels is not None and int(X_test.shape[1]) != args.input_channels:
        raise ValueError(
            f"Requested --input_channels={args.input_channels}, "
            f"but test data has {int(X_test.shape[1])} channels."
        )
    streaming_manifest = isinstance(X_test, ManifestInputs) and isinstance(
        y_test, ManifestTargets
    )
    streaming_result = None
    try:
        model, scaler = load_checkpoint(
            args.checkpoint,
            in_shape,
            out_size,
            args.model,
            out_shape=target_shape,
            in_channels=int(X_test.shape[1]),
            allow_pickle=args.allow_pickle,
        )

        # Ensure output directory exists before any file operations (including ONNX export)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Handle ONNX export if requested
        if args.export == "onnx":
            resolved_model_name = (
                args.model
                or getattr(model, "_wavedl_model_name", None)
                or meta_model_name
                or Path(args.checkpoint).resolve().parent.name
                or "wavedl"
            )
            # Determine output path
            if args.export_path:
                export_path = args.export_path
            else:
                export_path = str(
                    Path(args.output_dir) / f"{resolved_model_name}_model.onnx"
                )

            # Export with sample input for tracing
            if len(X_test) == 0:
                raise ValueError("ONNX export requires at least one input sample.")
            sample_input = X_test[:1]  # Single sample for tracing
            success = export_to_onnx(
                model=model,
                sample_input=sample_input,
                output_path=export_path,
                opset_version=args.export_opset,
                validate=True,
                scaler=scaler,
                include_denorm=not args.no_denorm,  # De-normalization ON by default
                model_name=args.model
                or getattr(model, "_wavedl_model_name", None)
                or meta_model_name
                or type(model).__name__,
            )

            if success:
                # Print model info
                info = get_onnx_model_info(export_path)
                if "error" not in info:
                    logger.info(f"   📊 Model size: {info['file_size_mb']:.2f} MB")
                    logger.info(
                        f"   📊 Input: {info['input_name']} {info['input_shape']}"
                    )
                    logger.info(
                        f"   📊 Output: {info['output_name']} {info['output_shape']}"
                    )
                logger.info(f"✅ ONNX export completed: {export_path}")
            else:
                raise RuntimeError(
                    "ONNX export failed; no validated model was produced."
                )

            # If only export was requested (no other outputs), exit early
            if export_only:
                logger.info(
                    "Export-only mode. Use --save_predictions or --plot for inference."
                )
                return

        # Validate param_names length up front
        if args.param_names and len(args.param_names) != target_shape[0]:
            logger.warning(
                f"--param_names has {len(args.param_names)} names but model outputs "
                f"{target_shape[0]} parameters/channels. Using default names."
            )
            args.param_names = None  # Fall back to default

        # Run inference with timing (stream manifests in bounded memory)
        logger.info(f"Running inference on {len(X_test)} samples...")
        if streaming_manifest and len(X_test) > 0:
            assert isinstance(X_test, ManifestInputs) and isinstance(
                y_test, ManifestTargets
            )
            streaming_result = _run_streaming_manifest_evaluation(
                model,
                scaler,
                X_test,
                y_test,
                batch_size=args.batch_size,
                device=device,
                num_workers=args.workers,
                target_shape=tuple(target_shape),
                output_dir=output_dir,
                param_names=args.param_names,
                save_predictions_flag=args.save_predictions,
                plot_flag=args.plot,
                verbose_flag=args.verbose,
            )
            inference_time = streaming_result[1]
            y_pred_scaled = None
        else:
            import time

            inference_start = time.time()
            y_pred_scaled = run_inference(
                model, X_test, args.batch_size, device, num_workers=args.workers
            )
            inference_time = time.time() - inference_start
    finally:
        if hasattr(X_test, "close"):
            X_test.close()
        if y_test is not None and hasattr(y_test, "close"):
            y_test.close()

    # Calculate timing metrics
    n_samples = len(X_test)
    if n_samples > 0 and inference_time > 0:
        samples_per_sec = n_samples / inference_time
        ms_per_sample = (inference_time / n_samples) * 1000
    else:
        samples_per_sec = 0.0
        ms_per_sample = 0.0
    logger.info(
        f"   Inference time: {inference_time:.2f}s ({ms_per_sample:.2f} ms/sample, {samples_per_sec:.1f} samples/s)"
    )

    # Guard: empty dataset — nothing to evaluate or plot
    if n_samples == 0:
        logger.warning("No samples in test set — skipping evaluation.")
        return

    if streaming_result is not None:
        metrics, _, preview_true, preview_pred, _ = streaming_result
        print_results(
            preview_true,
            preview_pred,
            metrics,
            args.param_names,
            args.verbose,
            total_samples=n_samples,
            target_shape=tuple(target_shape),
        )
        if args.plot and preview_true is not None and preview_pred is not None:
            logger.info(f"Generating plots (formats: {', '.join(args.plot_format)})...")
            plot_results(
                preview_true,
                preview_pred,
                str(output_dir),
                args.param_names,
                formats=args.plot_format,
            )
        logger.info("✅ Testing completed successfully!")
        return

    assert y_pred_scaled is not None
    if tuple(y_pred_scaled.shape[1:]) != tuple(target_shape):
        raise ValueError(
            f"Model produced target shape {tuple(y_pred_scaled.shape[1:])}, "
            f"expected {tuple(target_shape)} from checkpoint/data metadata."
        )

    # Validate scaler dimensions match predictions
    if hasattr(scaler, "scale_") and len(scaler.scale_) != y_pred_scaled.shape[1]:
        raise ValueError(
            f"Scaler output dimension ({len(scaler.scale_)}) doesn't match "
            f"model output dimension ({y_pred_scaled.shape[1]}). "
            f"This may indicate a mismatched checkpoint or scaler."
        )

    y_true_np = (
        y_test.materialize()
        if isinstance(y_test, ManifestTargets)
        else y_test.numpy()
        if has_targets
        else None
    )

    # Inverse transform predictions (preserving float64 precision when needed)
    # and free scaled array to bound peak RAM.
    y_pred = _denormalize_predictions(scaler, y_pred_scaled, y_true=y_true_np)
    del y_pred_scaled
    if not np.isfinite(y_pred).all():
        raise FloatingPointError("De-normalization produced non-finite predictions.")

    if has_targets:
        assert y_true_np is not None
        # === MODE: With ground truth ===
        y_true = y_true_np

        # Compute metrics
        metrics = compute_metrics(y_true, y_pred)

        # Print results
        print_results(y_true, y_pred, metrics, args.param_names, args.verbose)

        # Save predictions (with targets)
        if args.save_predictions:
            output_path = output_dir / (
                "predictions.npz" if y_true.ndim > 2 else "predictions.csv"
            )
            save_predictions(y_true, y_pred, str(output_path), args.param_names)

        # Generate plots
        if args.plot:
            logger.info(f"Generating plots (formats: {', '.join(args.plot_format)})...")
            plot_results(
                y_true,
                y_pred,
                str(output_dir),
                args.param_names,
                formats=args.plot_format,
            )
    else:
        # === MODE: Predictions only (no ground truth) ===
        logger.info("No ground truth targets - skipping metrics and comparison plots")

        # Print prediction summary
        n_params = y_pred.shape[1]
        param_names = args.param_names or [f"P{i}" for i in range(n_params)]

        print("\n" + "=" * 80)
        print("PREDICTION SUMMARY (No Ground Truth)")
        print("=" * 80)
        print(f"Samples:          {len(y_pred)}")
        if y_pred.ndim > 2:
            print(f"Output field:     {tuple(y_pred.shape[1:])} (C,H,W)")
        else:
            print(f"Output params:    {n_params}")
        print("-" * 80)
        for i, name in enumerate(param_names):
            col_mean = float(y_pred[:, i].mean(dtype=np.float64))
            col_std = float(y_pred[:, i].std(dtype=np.float64))
            print(f"  {name:12s}: mean={col_mean:.6f}, std={col_std:.6f}")
        print("=" * 80)

        # Save predictions (without targets)
        if args.save_predictions:
            if y_pred.ndim > 2:
                output_path = output_dir / "predictions.npz"
                np.savez_compressed(
                    output_path,
                    prediction=y_pred,
                    channel_names=np.asarray(param_names, dtype=str),
                )
            else:
                output_path = output_dir / "predictions.csv"
                columns = [f"Pred_{name}" for name in param_names]
                df = pd.DataFrame(y_pred, columns=columns)
                df.to_csv(output_path, index=False)
            logger.info(f"   ✔ Predictions saved to: {output_path}")

        if args.plot:
            logger.warning(
                "Cannot generate comparison plots without ground truth targets"
            )

    logger.info("✅ Testing completed successfully!")


if __name__ == "__main__":
    main()
