"""
WaveDL - Deep Learning for Wave-based Inverse Problems
=======================================================
Target Environment: NVIDIA HPC GPUs (Multi-GPU DDP) | PyTorch 2.x | Python 3.11+

A modular training framework for wave-based inverse problems and regression:
  1. HPC-Grade DDP Training: BF16/FP16 mixed precision with torch.compile support
  2. Dynamic Model Selection: Use --model flag to select any registered architecture
  3. Zero-Copy Data Engine: Memmap-backed datasets for large-scale training
  4. Physics-Aware Metrics: Real-time physical MAE with proper unscaling
  5. Robust Checkpointing: Resume training, periodic saves, and training curves
  6. Deep Observability: WandB integration with scatter analysis

Usage:
    # Recommended: Universal training command (works on local machines and HPC)
    wavedl-train --model cnn --batch_size 128 --compile

    # Multi-GPU with explicit config
    wavedl-train --num_gpus 4 --model cnn --output_dir results

    # Resume from checkpoint
    wavedl-train --model cnn --output_dir results  # auto-resumes if interrupted

    # List available models
    wavedl-train --list_models

Note:
    wavedl-train automatically detects your environment:
    - HPC clusters (SLURM, PBS, etc.): Uses local caching, offline WandB
    - Local machines: Uses standard cache locations (~/.cache)

Author: Ductho Le (ductho.le@outlook.com)
"""

from __future__ import annotations

# =============================================================================
# HPC Environment Setup (MUST be before any library imports)
# =============================================================================
# Auto-configure writable cache directories when home is not writable.
# Uses current working directory as fallback - works on HPC and local machines.
import os

# Import and call HPC cache setup before any library imports
from wavedl.utils import setup_hpc_cache_dirs


setup_hpc_cache_dirs()


def _setup_per_rank_compile_cache(extra_tag: str | None = None) -> None:
    """Set per-GPU Triton/Inductor cache to prevent multi-process race warnings.

    When using torch.compile with multiple GPUs, all processes try to write to
    the same cache directory, causing 'Directory is not empty - skipping!' warnings.
    This gives each GPU rank its own isolated cache subdirectory, keyed by both
    hostname and global rank so multi-node shared filesystems remain collision-free.
    """
    import socket
    import tempfile

    host = socket.gethostname().split(".")[0] or "node"
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    rank_suffix = f"{host}_rank_{rank}"
    if extra_tag:
        rank_suffix = f"{rank_suffix}_{extra_tag}"

    for env_var, default_dir in (
        ("TRITON_CACHE_DIR", ".triton_cache"),
        ("TORCHINDUCTOR_CACHE_DIR", ".inductor_cache"),
    ):
        base = os.environ.get(env_var, os.path.join(os.getcwd(), default_dir))
        if os.path.basename(os.path.normpath(base)) != rank_suffix:
            target = os.path.join(base, rank_suffix)
        else:
            target = base
        try:
            os.makedirs(target, exist_ok=True)
        except OSError:
            target = os.path.join(
                tempfile.gettempdir(), f"wavedl_{default_dir.lstrip('.')}", rank_suffix
            )
            os.makedirs(target, exist_ok=True)
        os.environ[env_var] = target


# =============================================================================
# Standard imports (after environment setup)
# =============================================================================
import argparse
import contextlib
import inspect
import json
import logging
import math
import pickle
import shutil
import signal
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast


if TYPE_CHECKING:
    import optuna

    from wavedl.models.base import BaseModel


# Suppress Pydantic warnings from accelerate's internal Field() usage
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# Force non-interactive Agg backend BEFORE importing pyplot.
# On HPC compute nodes there is no $DISPLAY / Wayland compositor, so the default
# Tk/Qt/Wx backend raises an error at import time. Agg renders to in-memory
# buffers and fully supports savefig(), so training curves are saved correctly.
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import set_seed
from sklearn.metrics import r2_score
from tqdm.auto import tqdm

from wavedl.models import build_model, get_model, list_models
from wavedl.models.registry import validate_model_kwargs
from wavedl.utils import (
    FIGURE_DPI,
    MetricTracker,
    StreamingFieldMetrics,
    broadcast_early_stop,
    broadcast_value,
    calc_pearson,
    canonicalize_targets,
    create_training_curves,
    flatten_targets_by_channel,
    get_loss,
    get_lr,
    get_optimizer,
    get_scheduler,
    is_epoch_based,
    list_losses,
    list_optimizers,
    list_schedulers,
    plot_scientific_scatter,
    prepare_data,
    scaler_target_shape,
    sync_tensor,
    wait_for_everyone,
)
from wavedl.utils.config import parse_model_kwargs
from wavedl.utils.preprocessing import (
    add_preprocessing_arguments,
    configure_tf32,
    inverse_transform_inputs,
    preprocessing_from_args,
    uses_preprocessed_pipeline,
    validate_input_channels,
)


try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# ==============================================================================
# RUNTIME CONFIGURATION (post-import)
# ==============================================================================
# Note: matplotlib cache directory is already configured by setup_hpc_cache_dirs()
# called at module load time. No additional MPLCONFIGDIR setup needed here.

# Suppress warnings from known-noisy libraries, but preserve legitimate warnings
# from torch/numpy about NaN, dtype, and numerical issues.
# Scope suppression to known-noisy libraries instead of blanket suppression
for _mod in ("sklearn", "timm", "torchvision", "scipy"):
    warnings.filterwarnings("ignore", category=FutureWarning, module=_mod)
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=_mod)
# Pydantic v1/v2 compatibility warnings
warnings.filterwarnings("ignore", module="pydantic")
warnings.filterwarnings("ignore", message=".*UnsupportedFieldAttributeWarning.*")
# Transformer library warnings (loading configs, etc.)
warnings.filterwarnings("ignore", module="transformers")
# Accelerate verbose messages
warnings.filterwarnings("ignore", module="accelerate")
# torch.compile backend selection warnings
warnings.filterwarnings("ignore", message=".*TorchDynamo.*")
warnings.filterwarnings("ignore", message=".*Dynamo is not supported.*")
# Note: UserWarning from torch/numpy core is NOT suppressed to preserve
# legitimate warnings about NaN values, dtype mismatches, etc.

# ==============================================================================
# GPU PERFORMANCE OPTIMIZATIONS (Ampere/Hopper: A100, H100)
# ==============================================================================
# Enable TF32 for faster matmul/cuDNN ops (safe precision for training, ~2x speedup)
torch.set_float32_matmul_precision("high")  # Use TF32 for float32 matmul ops
torch.backends.cudnn.allow_tf32 = True

# Enable cuDNN autotuning for fixed-size inputs (CNN-like models benefit most)
# Note: First few batches may be slower due to benchmarking
torch.backends.cudnn.benchmark = True

WANDB_SCATTER_INTERVAL = 5


# ==============================================================================
# LOGGING UTILITIES
# ==============================================================================
from contextlib import contextmanager


@contextmanager
def suppress_accelerate_logging():
    """Temporarily suppress accelerate's verbose checkpoint save messages."""
    accelerate_logger = logging.getLogger("accelerate.checkpointing")
    original_level = accelerate_logger.level
    accelerate_logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        accelerate_logger.setLevel(original_level)


def _build_model_for_targets(
    model_name: str,
    in_shape: tuple[int, ...],
    out_dim: int,
    scaler: Any,
    *,
    model_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> tuple[BaseModel, tuple[int, ...]]:
    """Build a vector or field model from the fitted target scaler."""

    target_shape = scaler_target_shape(scaler, out_dim)
    build_kwargs = {**validate_model_kwargs(model_name, model_kwargs), **kwargs}
    model_class = get_model(model_name)
    in_channels = build_kwargs.get("in_channels", 1)
    validate_input_channels(model_class, in_channels, model_name)
    build_kwargs["in_channels"] = in_channels
    if len(target_shape) > 1 and not getattr(
        model_class, "supports_spatial_output", False
    ):
        raise ValueError(
            f"Model '{model_name}' produces vector outputs, but the dataset has "
            f"dense targets with shape {target_shape}. Use --model unet_field or "
            "register a model with supports_spatial_output=True."
        )
    if len(target_shape) == 1 and getattr(
        model_class, "requires_spatial_output", False
    ):
        raise ValueError(
            f"Model '{model_name}' produces dense fields, but the dataset has "
            f"vector targets with shape {target_shape}. Choose a vector model such "
            "as --model cnn, or provide (N,H,W)/(N,C,H,W) targets."
        )
    if len(target_shape) > 1:
        build_kwargs["out_shape"] = target_shape

    model = build_model(model_name, in_shape=in_shape, out_size=out_dim, **build_kwargs)
    return cast("BaseModel", model), target_shape


def _build_selection_objective(
    args: Any, loss_weights: list[float] | None = None
) -> dict[str, Any]:
    """Return a canonical descriptor of the validation selection objective."""
    selection_metric = getattr(args, "selection_metric", "loss") or "loss"
    objective: dict[str, Any] = {"selection_metric": selection_metric}
    if selection_metric == "loss":
        loss_name = getattr(args, "loss", "mse")
        objective["loss"] = loss_name
        if loss_name == "huber":
            objective["huber_delta"] = float(getattr(args, "huber_delta", 1.0))
        if loss_name == "weighted_mse":
            objective["loss_weights"] = (
                [float(w) for w in loss_weights] if loss_weights else None
            )
    return objective


def _compute_run_data_fingerprints(
    args: Any, mode: str | None = None
) -> dict[str, Any]:
    """Compute portable content fingerprints for training and validation datasets."""
    from wavedl.utils.data import _compute_dataset_fingerprint

    hash_mode = mode or getattr(args, "cache_validate", "sha256") or "sha256"
    data_path = getattr(args, "data_path", None)
    data_fp = (
        _compute_dataset_fingerprint(data_path, mode=hash_mode)
        if data_path and os.path.exists(data_path)
        else None
    )
    val_path = getattr(args, "val_data_path", None)
    val_fp = (
        _compute_dataset_fingerprint(val_path, mode=hash_mode)
        if val_path and os.path.exists(val_path)
        else None
    )
    return {
        "data_fingerprint_mode": hash_mode,
        "data_fingerprint": data_fp,
        "val_data_fingerprint": val_fp,
        "val_split": None if val_path else 0.2,
        "seed": getattr(args, "seed", None),
    }


def _validate_resume_metadata(
    metadata: dict[str, Any],
    model_name: str,
    in_shape: tuple[int, ...],
    out_dim: int,
    target_shape: tuple[int, ...],
    in_channels: int | None = None,
    preprocessing: dict[str, Any] | None = None,
    scheduler_name: str | None = None,
    optimizer_name: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
    data_fingerprint: str | None = None,
    val_data_fingerprint: str | None = None,
    uses_fixed_val: bool | None = None,
    val_split: float | None = None,
    seed: int | None = None,
    selection_objective: dict[str, Any] | None = None,
) -> None:
    """Reject checkpoints that describe a different model, data, or selection contract."""

    mismatches = []
    if metadata.get("model_name") not in (None, model_name):
        mismatches.append(
            f"model_name={metadata['model_name']!r} (current {model_name!r})"
        )
    if metadata.get("in_shape") is not None and tuple(metadata["in_shape"]) != tuple(
        in_shape
    ):
        mismatches.append(
            f"in_shape={tuple(metadata['in_shape'])} (current {tuple(in_shape)})"
        )
    if metadata.get("out_dim") not in (None, out_dim):
        mismatches.append(f"out_dim={metadata['out_dim']} (current {out_dim})")
    if metadata.get("target_shape") is not None and tuple(
        metadata["target_shape"]
    ) != tuple(target_shape):
        mismatches.append(
            f"target_shape={tuple(metadata['target_shape'])} "
            f"(current {tuple(target_shape)})"
        )
    if in_channels is not None and metadata.get("in_channels", 1) != in_channels:
        mismatches.append(
            f"in_channels={metadata.get('in_channels', 1)} (current {in_channels})"
        )
    if preprocessing is not None:
        saved_preprocessing = metadata.get("preprocessing")
        if saved_preprocessing is not None and saved_preprocessing != preprocessing:
            mismatches.append("preprocessing changed")
        elif saved_preprocessing is None and (
            preprocessing.get("input_transform", "none") != "none"
            or preprocessing.get("target_scaling", "standard") != "standard"
        ):
            mismatches.append("preprocessing differs from legacy defaults")
    if model_kwargs is not None:
        saved_kwargs = metadata.get("model_kwargs") or {}
        if saved_kwargs != model_kwargs:
            model_class = get_model(model_name)
            get_defaults = getattr(model_class, "get_default_config", None)
            defaults = get_defaults() if callable(get_defaults) else {}
            if not defaults:
                defaults = {
                    key: param.default
                    for key, param in inspect.signature(model_class).parameters.items()
                    if param.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                    and param.default is not inspect.Parameter.empty
                    and not key.startswith("_")
                }
            if {**defaults, **saved_kwargs} != {**defaults, **model_kwargs}:
                mismatches.append(
                    f"model_kwargs={saved_kwargs!r} (current {model_kwargs!r})"
                )
    if scheduler_name is not None and metadata.get("scheduler") not in (
        None,
        scheduler_name,
    ):
        mismatches.append(
            f"scheduler={metadata['scheduler']!r} (current {scheduler_name!r})"
        )
    if optimizer_name is not None and metadata.get("optimizer") not in (
        None,
        optimizer_name,
    ):
        mismatches.append(
            f"optimizer={metadata['optimizer']!r} (current {optimizer_name!r})"
        )
    if data_fingerprint is not None and metadata.get("data_fingerprint") not in (
        None,
        data_fingerprint,
    ):
        mismatches.append("training dataset changed")
    if "val_data_fingerprint" in metadata:
        saved_val_fp = metadata.get("val_data_fingerprint")
        if uses_fixed_val is not None:
            if (saved_val_fp is not None) != bool(uses_fixed_val):
                mismatches.append(
                    "validation split changed (fixed --val_data_path vs random split)"
                )
            elif (
                saved_val_fp is not None
                and val_data_fingerprint is not None
                and saved_val_fp != val_data_fingerprint
            ):
                mismatches.append("validation dataset changed")
            elif saved_val_fp is None:
                if val_split is not None and metadata.get("val_split") not in (
                    None,
                    val_split,
                ):
                    mismatches.append(
                        f"val_split={metadata['val_split']} (current {val_split})"
                    )
                if seed is not None and metadata.get("seed") not in (None, seed):
                    mismatches.append(f"seed={metadata['seed']} (current {seed})")
        elif val_data_fingerprint is not None and saved_val_fp not in (
            None,
            val_data_fingerprint,
        ):
            mismatches.append("validation dataset changed")
    if selection_objective is not None:
        saved_obj = metadata.get("selection_objective")
        if saved_obj is not None and saved_obj != selection_objective:
            mismatches.append(
                f"selection_objective={saved_obj!r} (current {selection_objective!r})"
            )
        elif saved_obj is None and metadata.get("selection_metric") not in (
            None,
            selection_objective.get("selection_metric"),
        ):
            mismatches.append(
                f"selection_metric={metadata['selection_metric']!r} "
                f"(current {selection_objective.get('selection_metric')!r})"
            )

    if mismatches:
        raise ValueError(
            "Checkpoint is incompatible with the current training run: "
            + "; ".join(mismatches)
            + ". Use the matching data/model configuration or start with --fresh."
        )


def _validate_emergency_resume(checkpoint_dir: str, scheduler_name: str) -> bool:
    """Reject batch schedules that cannot safely replay a partial epoch.

    Emergency checkpoints lack a resumable data-loader position and partial
    gradients. Their optimizer state can be reused for approximate recovery,
    but replaying batches would overrun OneCycle's fixed update budget.
    """
    if not os.path.isfile(os.path.join(checkpoint_dir, "model_weights.pth")):
        return False

    scheduler_path = os.path.join(checkpoint_dir, "scheduler.pt")
    saved_batch_schedule = False
    if os.path.isfile(scheduler_path):
        state = torch.load(scheduler_path, map_location="cpu", weights_only=True)
        # Identify legacy OneCycle checkpoints even when the caller changes
        # --scheduler; loading that state into an epoch scheduler is unsafe too.
        saved_batch_schedule = isinstance(state, dict) and "total_steps" in state

    if not is_epoch_based(scheduler_name) or saved_batch_schedule:
        raise ValueError(
            f"Cannot safely resume the emergency checkpoint '{checkpoint_dir}' "
            "with a OneCycle/per-batch scheduler: replaying its interrupted epoch "
            "can exhaust the saved schedule. Use --resume with an "
            "epoch_*_checkpoint or best_checkpoint saved at an epoch boundary, "
            "or use --fresh if no epoch-boundary checkpoint is available. "
            "The emergency checkpoint has been preserved."
        )
    return True


def _require_finite_loss(loss, phase, accelerator=None):
    valid = torch.isfinite(loss.detach()).all().to(dtype=torch.int32)
    if accelerator is not None:
        valid = accelerator.reduce(valid, reduction="sum")
        expected = accelerator.num_processes
    else:
        expected = 1
    if valid.item() != expected:
        raise FloatingPointError(f"{phase} loss is non-finite; training aborted.")


def _flag_nonfinite_loss(loss: torch.Tensor, nonfinite: torch.Tensor) -> torch.Tensor:
    """Record a non-finite micro-batch loss on device, without a host sync."""
    return nonfinite | ~torch.isfinite(loss.detach()).all()


def _rescale_accumulation_window(
    model: torch.nn.Module,
    samples: int,
    nominal_batch_size: int,
    accelerator: Accelerator,
) -> bool:
    """Rescale gradients only when an accumulation window is smaller than nominal.

    Micro-batch losses are back-propagated with weight ``batch / nominal``, so
    a full window already holds the sample-mean gradient. Standard full
    non-final windows require no GPU sync or collective; only partial windows
    (or the final window under DDP) reduce sample counts and unscale FP16
    gradients before rescaling to the true sample mean.

    Returns:
        True if ``accelerator.unscale_gradients()`` was invoked before rescaling
        a partial window (so gradient clipping must not unscale again).
    """
    expected_local = accelerator.gradient_accumulation_steps * nominal_batch_size
    if accelerator.num_processes <= 1:
        if samples == expected_local:
            return False
        total = samples
    else:
        end_of_dl = bool(
            getattr(
                getattr(accelerator, "gradient_state", None),
                "end_of_dataloader",
                False,
            )
        )
        if samples == expected_local and not end_of_dl:
            return False
        total = int(
            accelerator.reduce(
                torch.as_tensor(samples, device=accelerator.device, dtype=torch.int64),
                reduction="sum",
            ).item()
        )

    expected = accelerator.num_processes * expected_local
    if total != expected:
        # Unscale FP16 gradients BEFORE multiplying by factor > 1 so large
        # GradScaler factors cannot overflow FP16/FP32 gradient buffers.
        accelerator.unscale_gradients()
        factor = expected / total
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(factor)
        return True
    return False


def _archive_previous_run(output_dir):
    """Keep old artifacts recoverable while preventing stale auto-resume state."""
    import re
    from datetime import datetime
    from pathlib import Path

    output = Path(output_dir)
    names = {
        "best_checkpoint",
        "interrupted_checkpoint",
        "training_complete.flag",
        "best_model_weights.pth",
        "training_history.csv",
        "training_curves.png",
        "training_curves.svg",
    }
    artifacts = [
        path
        for path in output.iterdir()
        if path.name in names or re.fullmatch(r"epoch_\d+_checkpoint", path.name)
    ]
    if not artifacts:
        return None
    archive = output / "previous_runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    archive.mkdir(parents=True)
    for path in artifacts:
        path.rename(archive / path.name)
    if (output / "scaler.json").is_file():
        shutil.copy2(output / "scaler.json", archive / "scaler.json")
    if (output / "scaler.pkl").is_file():
        shutil.copy2(output / "scaler.pkl", archive / "scaler.pkl")
    return archive


# ==============================================================================
# ARGUMENT PARSING
# ==============================================================================
def parse_args() -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    """Parse command-line arguments with comprehensive options."""
    parser = argparse.ArgumentParser(
        description="Universal DDP Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model Selection
    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        help=f"Model architecture to train. Available: {list_models()}",
    )
    parser.add_argument(
        "--list_models", action="store_true", help="List all available models and exit"
    )
    parser.add_argument(
        "--import",
        dest="import_modules",
        type=str,
        nargs="+",
        default=[],
        help="Python modules to import before training (for custom models)",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet pretrained weights (only for *_pretrained model variants). "
        "Default: train from scratch.",
    )

    parser.add_argument(
        "--model_kwargs",
        type=parse_model_kwargs,
        default={},
        help='Architecture overrides as a JSON object, e.g. {"base_channels": 16}.',
    )

    # Configuration File
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file. CLI args override config values.",
    )

    # Hyperparameters
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size per GPU"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument(
        "--epochs", type=int, default=1000, help="Maximum training epochs"
    )
    parser.add_argument(
        "--patience", type=int, default=20, help="Early stopping patience"
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument(
        "--grad_clip", type=float, default=1.0, help="Gradient clipping norm"
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Effective batch = batch_size x grad_accum_steps x num_gpus",
    )

    # Loss Function
    parser.add_argument(
        "--loss",
        type=str,
        default="mse",
        choices=["mse", "mae", "huber", "smooth_l1", "log_cosh", "weighted_mse"],
        help=f"Loss function for training. Available: {list_losses()}",
    )
    parser.add_argument(
        "--huber_delta", type=float, default=1.0, help="Delta for Huber loss"
    )
    parser.add_argument(
        "--loss_weights",
        type=str,
        default=None,
        help="Comma-separated weights for weighted_mse (e.g., '1.0,2.0,1.0')",
    )

    parser.add_argument(
        "--selection_metric",
        choices=["loss", "mse"],
        default="loss",
        help="Validation metric for checkpoint selection and early stopping. HPO uses mse to compare different training losses.",
    )
    parser.add_argument(
        "--allow_pickle",
        action="store_true",
        help="Allow trusted legacy NPZ object arrays. Pickled data can execute arbitrary code.",
    )

    # Optimizer
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "adam", "sgd", "nadam", "radam", "rmsprop"],
        help=f"Optimizer for training. Available: {list_optimizers()}",
    )
    parser.add_argument(
        "--momentum", type=float, default=0.9, help="Momentum for SGD/RMSprop"
    )
    parser.add_argument(
        "--nesterov", action="store_true", help="Use Nesterov momentum (SGD)"
    )
    parser.add_argument(
        "--betas",
        type=str,
        default="0.9,0.999",
        help="Betas for Adam variants (comma-separated)",
    )

    # Learning Rate Scheduler
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=[
            "plateau",
            "cosine",
            "cosine_restarts",
            "onecycle",
            "step",
            "multistep",
            "exponential",
            "linear_warmup",
        ],
        help=f"LR scheduler. Available: {list_schedulers()}",
    )
    parser.add_argument(
        "--scheduler_patience",
        type=int,
        default=10,
        help="Patience for ReduceLROnPlateau",
    )
    parser.add_argument(
        "--min_lr", type=float, default=1e-6, help="Minimum learning rate"
    )
    parser.add_argument(
        "--scheduler_factor", type=float, default=0.5, help="LR reduction factor"
    )
    parser.add_argument(
        "--warmup_epochs", type=int, default=5, help="Warmup epochs for linear_warmup"
    )
    parser.add_argument(
        "--step_size", type=int, default=30, help="Step size for StepLR"
    )
    parser.add_argument(
        "--milestones",
        type=str,
        default=None,
        help="Comma-separated epochs for MultiStepLR (e.g., '30,60,90')",
    )

    # Data
    parser.add_argument(
        "--data_path",
        type=str,
        default="train_data.npz",
        help="Path to NPZ, HDF5, MAT dataset, or paired-shard .txt manifest",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="DataLoader workers per GPU (-1=auto-detect based on CPU cores)",
    )
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic mode for reproducibility (slower, disables TF32/cuDNN benchmark)",
    )
    parser.add_argument(
        "--cache_validate",
        type=str,
        default="sha256",
        choices=["sha256", "fast", "size"],
        help="Cache validation mode: sha256 (full hash), fast (partial), size (quick)",
    )
    parser.add_argument(
        "--single_channel",
        action="store_true",
        help="Confirm data is single-channel (suppress ambiguous shape warnings for shallow 3D volumes)",
    )

    # Cross-Validation
    parser.add_argument(
        "--cv",
        type=int,
        default=0,
        help="Enable K-fold cross-validation with K folds (0=disabled)",
    )
    parser.add_argument(
        "--cv_stratify",
        action="store_true",
        help="Use stratified splitting for cross-validation",
    )
    parser.add_argument(
        "--cv_bins",
        type=int,
        default=10,
        help="Number of bins for stratified CV (only with --cv_stratify)",
    )

    # Checkpointing & Resume
    parser.add_argument(
        "--resume", type=str, default=None, help="Checkpoint directory to resume from"
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50,
        help="Save checkpoint every N epochs (0=disable)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=".", help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory for memmap dataset cache (default: --output_dir)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Force fresh training, ignore existing checkpoints",
    )

    # Performance
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile (PyTorch 2.x)"
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "no"],
        help="Mixed precision mode",
    )
    # Alias for consistency with wavedl-train (--mixed_precision is passed to accelerate)
    parser.add_argument(
        "--mixed_precision",
        dest="precision",
        type=str,
        choices=["bf16", "fp16", "no"],
        help=argparse.SUPPRESS,  # Hidden: use --precision instead
    )

    # Physical Constraints
    parser.add_argument(
        "--constraint",
        type=str,
        nargs="+",
        default=[],
        help="Soft constraint expressions: 'y0 - y1*y2' (penalize violations)",
    )

    parser.add_argument(
        "--constraint_file",
        type=str,
        default=None,
        help="Python file with constraint(pred, inputs) function",
    )
    parser.add_argument(
        "--constraint_weight",
        type=float,
        nargs="+",
        default=[0.1],
        help="Weight(s) for soft constraints (one per constraint, or single shared weight)",
    )
    parser.add_argument(
        "--constraint_reduction",
        type=str,
        default="mse",
        choices=["mse", "mae"],
        help="Reduction mode for constraint penalties",
    )

    # Logging
    parser.add_argument(
        "--wandb", action="store_true", help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb_watch",
        action="store_true",
        help="Enable WandB gradient watching (adds overhead, useful for debugging)",
    )
    parser.add_argument(
        "--project_name", type=str, default="DL-Training", help="WandB project name"
    )
    parser.add_argument("--run_name", type=str, default=None, help="WandB run name")

    # Data preprocessing, fixed validation, and precision controls
    parser.add_argument(
        "--val_data_path",
        type=str,
        default=None,
        help="Fixed validation dataset instead of a random split",
    )
    parser.add_argument(
        "--input_channels",
        type=int,
        default=None,
        help="Channels-first 2D input channel count; use --single_channel for shallow 3D volumes",
    )
    parser.add_argument(
        "--no_tf32",
        action="store_true",
        help="Disable matmul and cuDNN TF32 for strict FP32 execution",
    )
    add_preprocessing_arguments(parser)

    args = parser.parse_args()
    return args, parser  # Returns (Namespace, ArgumentParser)


def _unwrap_compiled_model(accelerator, model):
    """Unwrap DDP and torch.compile wrappers to access clean base nn.Module."""
    try:
        unwrapped = accelerator.unwrap_model(model)
    except (KeyError, AttributeError):
        unwrapped = model
    seen: set[int] = set()
    while id(unwrapped) not in seen:
        seen.add(id(unwrapped))
        orig_mod = getattr(unwrapped, "_orig_mod", None)
        if isinstance(orig_mod, torch.nn.Module):
            unwrapped = orig_mod
            continue
        if isinstance(
            unwrapped,
            (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel),
        ):
            unwrapped = unwrapped.module
            continue
        break
    return unwrapped


def _atomic_pickle_dump(obj: Any, path: str) -> None:
    """Atomically serialize ``obj`` with pickle via temporary file replacement."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_torch_save(obj: Any, path: str) -> None:
    """Atomically save a PyTorch object via temporary file replacement."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _remove_stale_safetensors(ckpt_dir: str) -> None:
    """Remove stale model.safetensors when saving with safe_serialization=False."""
    stale = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(stale):
        try:
            os.remove(stale)
        except OSError:
            pass


def _clean_state_dict_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip DDP ('module.') and torch.compile ('_orig_mod.') prefixes from keys."""
    cleaned: dict[str, Any] = {}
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
        cleaned[key] = v
    return cleaned


def _atomic_to_csv(df: pd.DataFrame, path: str) -> None:
    """Write a DataFrame to CSV atomically via a temporary sibling file."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        raise


def _parse_training_lists(
    args: Any,
) -> tuple[tuple[float, float], list[float] | None, list[int] | None]:
    """Parse and validate --betas, --loss_weights, and --milestones upfront."""
    try:
        betas_list = [float(x.strip()) for x in str(args.betas).split(",")]
        if len(betas_list) != 2:
            raise ValueError(
                f"--betas must have exactly 2 values, got {len(betas_list)}"
            )
        if not all(math.isfinite(b) and 0.0 <= b < 1.0 for b in betas_list):
            raise ValueError(f"--betas values must be in [0, 1), got {betas_list}")
        betas = (betas_list[0], betas_list[1])
    except ValueError as e:
        raise ValueError(
            f"Invalid --betas format '{args.betas}': {e}. Expected format: '0.9,0.999'"
        ) from e

    loss_weights = None
    if args.loss_weights:
        try:
            loss_weights = [float(x.strip()) for x in str(args.loss_weights).split(",")]
        except ValueError as e:
            raise ValueError(
                f"Invalid --loss_weights format '{args.loss_weights}': {e}"
            ) from e
        if not loss_weights or any(
            not math.isfinite(w) or w <= 0.0 for w in loss_weights
        ):
            raise ValueError(
                f"--loss_weights values must be finite and > 0, got {loss_weights}"
            )

    milestones = None
    if args.milestones:
        try:
            milestones = [int(x.strip()) for x in str(args.milestones).split(",")]
        except ValueError as e:
            raise ValueError(
                f"Invalid --milestones format '{args.milestones}': {e}"
            ) from e
        if not milestones or any(m < 1 for m in milestones):
            raise ValueError(
                f"--milestones values must be positive integers (>= 1), got {milestones}"
            )

    return betas, loss_weights, milestones


_CHECKPOINT_WEIGHT_FILES = (
    "model.safetensors",
    "model.bin",
    "pytorch_model.bin",
    "model.pth",
    "model_weights.pth",
)


def _is_valid_checkpoint_dir(
    path: str | Path,
    *,
    allow_pickle: bool = False,
    parse_legacy_pickle: bool = True,
) -> bool:
    """Return True if ``path`` looks like a complete, readable checkpoint directory.

    When ``parse_legacy_pickle=False`` (used during structural staging recovery
    and ``--fresh`` archival), legacy ``training_meta.pkl`` presence is checked
    without unpickling so ``--fresh`` can archive legacy v1.x runs safely
    without requiring ``--allow_pickle``.
    """
    from wavedl.utils.checkpoint_io import (
        TRAINING_META_JSON,
        TRAINING_META_PKL,
        load_training_meta,
    )

    target = Path(path)
    if not target.is_dir():
        return False
    if not any((target / fname).is_file() for fname in _CHECKPOINT_WEIGHT_FILES):
        return False
    has_json = (target / TRAINING_META_JSON).is_file()
    has_pkl = (target / TRAINING_META_PKL).is_file()
    if has_json:
        try:
            meta = load_training_meta(target, allow_pickle=False)
            return isinstance(meta, dict)
        except Exception:
            return False
    if has_pkl:
        if not parse_legacy_pickle:
            try:
                return (target / TRAINING_META_PKL).stat().st_size > 0
            except OSError:
                return False
        try:
            meta = load_training_meta(target, allow_pickle=allow_pickle)
            return isinstance(meta, dict)
        except ValueError as exc:
            if "--allow_pickle" in str(exc):
                raise
            return False
        except Exception:
            return False
    return True


def _recover_staged_checkpoint(
    output_dir: str,
    name: str = "best_checkpoint",
    logger: logging.Logger | None = None,
    *,
    allow_pickle: bool = False,
) -> bool:
    """Recover a checkpoint interrupted mid-replacement between backup and swap.

    If a crash occurred after moving ``<name>`` to ``.<name>.prev`` and before
    promoting ``.<name>.staging``, restore ``.<name>.prev`` back to ``<name>``
    and discard the interrupted staging directory. When ``<name>`` is already
    valid, clean up any leftover ``.<name>.prev`` / ``.<name>.staging`` folders.
    """
    ckpt_dir = os.path.join(output_dir, name)
    staging_dir = os.path.join(output_dir, f".{name}.staging")
    backup_dir = os.path.join(output_dir, f".{name}.prev")

    if not os.path.exists(ckpt_dir):
        if _is_valid_checkpoint_dir(
            backup_dir, allow_pickle=allow_pickle, parse_legacy_pickle=False
        ):
            os.replace(backup_dir, ckpt_dir)
            shutil.rmtree(staging_dir, ignore_errors=True)
            if logger is not None:
                logger.warning(
                    f"⚠️  Recovered {name} from backup after interrupted checkpoint replacement."
                )
            return True
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        return False

    if _is_valid_checkpoint_dir(
        ckpt_dir, allow_pickle=allow_pickle, parse_legacy_pickle=False
    ):
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
    elif _is_valid_checkpoint_dir(
        backup_dir, allow_pickle=allow_pickle, parse_legacy_pickle=False
    ):
        # Corrupt/empty primary directory while a valid backup exists
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        os.replace(backup_dir, ckpt_dir)
        shutil.rmtree(staging_dir, ignore_errors=True)
        if logger is not None:
            logger.warning(
                f"⚠️  Replaced incomplete {name} with valid backup checkpoint."
            )
        return True
    return False


def _publish_staged_checkpoint(
    staging_dir: str, checkpoint_dir: str, backup_dir: str
) -> None:
    """Publish a staged checkpoint, retaining the backup if rollback fails."""
    had_existing = os.path.exists(checkpoint_dir)
    if had_existing:
        os.replace(checkpoint_dir, backup_dir)

    try:
        os.replace(staging_dir, checkpoint_dir)
    except BaseException as error:
        if had_existing and not os.path.exists(checkpoint_dir):
            try:
                os.replace(backup_dir, checkpoint_dir)
            except OSError as rollback_error:
                error.add_note(
                    f"Checkpoint rollback failed: {rollback_error}. "
                    f"The previous checkpoint is preserved at {backup_dir}."
                )
        raise
    if had_existing:
        shutil.rmtree(backup_dir, ignore_errors=True)


def _broadcast_rank0_error(
    error: BaseException | None, accelerator, context: str
) -> None:
    """Propagate a rank-0 exception across all DDP ranks before a barrier."""
    num_processes = getattr(accelerator, "num_processes", 1)
    if (
        isinstance(num_processes, int)
        and num_processes > 1
        and dist.is_available()
        and dist.is_initialized()
    ):
        err_sync = [f"{type(error).__name__}: {error}" if error is not None else None]
        dist.broadcast_object_list(err_sync, src=0)
        if err_sync[0] is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"Rank 0 failed while {context}: {err_sync[0]}")
    elif error is not None:
        raise error


def _sync_ddp_error(error: BaseException | None, accelerator, context: str) -> None:
    """Synchronize any-rank exception across all DDP ranks before a barrier."""
    num_processes = getattr(accelerator, "num_processes", 1)
    if (
        isinstance(num_processes, int)
        and num_processes > 1
        and dist.is_available()
        and dist.is_initialized()
    ):
        local_err = f"{type(error).__name__}: {error}" if error is not None else None
        gathered: list[str | None] = [None] * num_processes
        dist.all_gather_object(gathered, local_err)
        first_failure = next(
            ((rank, msg) for rank, msg in enumerate(gathered) if msg is not None),
            None,
        )
        if first_failure is not None:
            if error is not None:
                raise error
            failed_rank, msg = first_failure
            raise RuntimeError(f"Rank {failed_rank} failed while {context}: {msg}")
    elif error is not None:
        raise error


def _save_best_checkpoint(
    accelerator,
    model,
    args,
    epoch: int,
    best_val_loss: float,
    in_shape: tuple,
    out_dim: int,
    scaler,
    logger,
    target_shape: tuple | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save best checkpoint with safe JSON metadata atomically via a staging directory."""
    from wavedl.utils.checkpoint_io import copy_or_save_scaler, save_training_meta

    ckpt_dir = os.path.join(args.output_dir, "best_checkpoint")
    staging_dir = os.path.join(args.output_dir, ".best_checkpoint.staging")
    backup_dir = os.path.join(args.output_dir, ".best_checkpoint.prev")
    allow_pickle = bool(getattr(args, "allow_pickle", False))

    prep_error: BaseException | None = None
    if accelerator.is_main_process:
        try:
            # Never discard a recoverable backup if best_checkpoint went missing mid-swap.
            _recover_staged_checkpoint(
                args.output_dir, "best_checkpoint", logger, allow_pickle=allow_pickle
            )
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException as exc:
            prep_error = exc
    _broadcast_rank0_error(prep_error, accelerator, "preparing best checkpoint staging")
    wait_for_everyone(accelerator)

    state_error: BaseException | None = None
    try:
        with suppress_accelerate_logging():
            accelerator.save_state(staging_dir, safe_serialization=False)
    except BaseException as exc:
        state_error = exc
    try:
        _sync_ddp_error(state_error, accelerator, "saving best checkpoint state")
    except BaseException:
        if accelerator.is_main_process:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    wait_for_everyone(accelerator)

    save_error: BaseException | None = None
    if accelerator.is_main_process:
        try:
            os.makedirs(staging_dir, exist_ok=True)
            _remove_stale_safetensors(staging_dir)
            resolved_target_shape = (
                target_shape
                if target_shape is not None
                else scaler_target_shape(scaler, out_dim)
            )
            meta_payload: dict[str, Any] = {
                "epoch": epoch + 1,
                "best_val_loss": best_val_loss,
                "patience_ctr": 0,
                "model_name": args.model,
                "in_shape": in_shape,
                "in_channels": vars(args).get("in_channels", 1),
                "preprocessing": vars(args).get("preprocessing", {}),
                "model_kwargs": vars(args).get("model_kwargs", {}),
                "scheduler": vars(args).get("scheduler"),
                "optimizer": vars(args).get("optimizer"),
                "out_dim": out_dim,
                "target_shape": resolved_target_shape,
            }
            if extra_meta:
                meta_payload.update(extra_meta)
            save_training_meta(meta_payload, staging_dir)

            # Save/copy scaler for checkpoint portability (safe JSON for built-ins)
            copy_or_save_scaler(args.output_dir, staging_dir, scaler)

            _publish_staged_checkpoint(staging_dir, ckpt_dir, backup_dir)

            # Save standalone weights (clean of DDP / torch.compile prefixes)
            unwrapped = _unwrap_compiled_model(accelerator, model)
            _atomic_torch_save(
                _clean_state_dict_prefixes(unwrapped.state_dict()),
                os.path.join(args.output_dir, "best_model_weights.pth"),
            )
            logger.info(f"   💾 Best model saved (val_loss: {best_val_loss:.6f})")
        except BaseException as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            save_error = exc
    _broadcast_rank0_error(save_error, accelerator, "saving best checkpoint")
    wait_for_everyone(accelerator)


def _save_periodic_checkpoint(
    accelerator,
    args,
    ckpt_name: str,
    meta_payload: dict[str, Any],
    scaler,
    logger,
) -> None:
    """Save a periodic epoch checkpoint atomically via a staging directory."""
    from wavedl.utils.checkpoint_io import copy_or_save_scaler, save_training_meta

    ckpt_dir = os.path.join(args.output_dir, ckpt_name)
    staging_dir = os.path.join(args.output_dir, f".{ckpt_name}.staging")
    backup_dir = os.path.join(args.output_dir, f".{ckpt_name}.prev")
    allow_pickle = bool(getattr(args, "allow_pickle", False))

    prep_error: BaseException | None = None
    if accelerator.is_main_process:
        try:
            _recover_staged_checkpoint(
                args.output_dir, ckpt_name, logger, allow_pickle=allow_pickle
            )
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException as exc:
            prep_error = exc
    _broadcast_rank0_error(
        prep_error, accelerator, f"preparing periodic checkpoint {ckpt_name}"
    )
    wait_for_everyone(accelerator)

    state_error: BaseException | None = None
    try:
        with suppress_accelerate_logging():
            accelerator.save_state(staging_dir, safe_serialization=False)
    except BaseException as exc:
        state_error = exc
    try:
        _sync_ddp_error(
            state_error, accelerator, f"saving periodic checkpoint {ckpt_name} state"
        )
    except BaseException:
        if accelerator.is_main_process:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    wait_for_everyone(accelerator)

    save_error: BaseException | None = None
    if accelerator.is_main_process:
        try:
            os.makedirs(staging_dir, exist_ok=True)
            _remove_stale_safetensors(staging_dir)
            save_training_meta(meta_payload, staging_dir)
            copy_or_save_scaler(args.output_dir, staging_dir, scaler)
            _publish_staged_checkpoint(staging_dir, ckpt_dir, backup_dir)
            logger.info(f"   📁 Periodic checkpoint: {ckpt_name}")
        except BaseException as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            save_error = exc
    _broadcast_rank0_error(
        save_error, accelerator, f"saving periodic checkpoint {ckpt_name}"
    )
    wait_for_everyone(accelerator)


# ==============================================================================
# IN-PROCESS HPO TRAINING FUNCTION
# ==============================================================================


def train_single_trial(
    data_path: str,
    model_name: str = "cnn",
    lr: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 50,
    patience: int = 20,
    optimizer_name: str = "adamw",
    scheduler_name: str = "plateau",
    loss_name: str = "mse",
    weight_decay: float = 1e-4,
    seed: int = 2025,
    precision: str = "bf16",
    workers: int = 0,
    huber_delta: float = 1.0,
    momentum: float = 0.9,
    trial: optuna.trial.Trial | None = None,
    verbose: bool = False,
    selection_metric: str = "loss",
    allow_pickle: bool = False,
    timeout_seconds: float | None = None,
    *,
    grad_clip: float = 1.0,
    cache_dir: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
    input_channels: int | None = None,
    single_channel: bool = False,
) -> dict:
    """
    Single-trial training function for in-process HPO.

    This is a lightweight training loop designed for hyperparameter optimization
    that supports Optuna pruning callbacks. Unlike `main()`, this avoids
    Accelerator complexity for simpler single-GPU trials.

    Args:
        data_path: Path to training data (NPZ, HDF5, MAT)
        model_name: Model architecture name (from registry)
        model_kwargs: Optional model-specific architecture overrides
        lr: Learning rate
        batch_size: Batch size
        epochs: Maximum epochs
        patience: Early stopping patience
        optimizer_name: Optimizer name (from registry)
        scheduler_name: Scheduler name (from registry)
        loss_name: Loss function name (from registry)
        weight_decay: Weight decay for optimizer
        seed: Random seed
        precision: Mixed precision mode ("bf16", "fp16", "no")
        workers: DataLoader workers (0 for main process only)
        huber_delta: Delta for Huber loss
        momentum: Momentum for SGD optimizer
        grad_clip: Max gradient norm for clipping (0 to disable)
        trial: Optuna trial for pruning callbacks (None for standalone use)
        verbose: Print training progress

    Returns:
        dict with keys:
            - best_val_loss: Best validation loss achieved
            - epochs_trained: Number of epochs completed
            - final_val_loss: Validation loss at last epoch
            - pruned: Whether trial was pruned
    """
    import contextlib
    import tempfile

    import torch

    from wavedl.utils import (
        get_loss,
        get_optimizer,
        get_scheduler,
        is_epoch_based,
        prepare_data,
    )

    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

    # Set seed for reproducibility
    set_seed(seed)

    # Device setup (honor ACCELERATE_USE_CPU for reproducible CPU testing)
    force_cpu = os.environ.get("ACCELERATE_USE_CPU", "").lower() in ("1", "true", "yes")
    if not force_cpu and torch.cuda.is_available():
        device = torch.device("cuda")
    elif (
        not force_cpu
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Mixed precision setup (fall back from bf16 to fp16 on pre-Ampere CUDA GPUs)
    effective_precision = precision
    if (
        device.type == "cuda"
        and effective_precision == "bf16"
        and hasattr(torch.cuda, "is_bf16_supported")
        and not torch.cuda.is_bf16_supported()
    ):
        effective_precision = "fp16"
    use_amp = effective_precision != "no" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if effective_precision == "bf16" else torch.float16
    use_grad_scaler = use_amp and effective_precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    # Load and prepare data using caller-provided cache_dir or temporary directory.
    # ignore_cleanup_errors: on Windows the memmap cache (.dat) may still be held
    # open by the dataloaders when the block exits; tolerate the cleanup race
    # (the OS reclaims the temp dir) instead of crashing the trial.
    cache_ctx = (
        contextlib.nullcontext(cache_dir)
        if cache_dir is not None
        else tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    )
    with cache_ctx as tmpdir:
        from types import SimpleNamespace

        args = SimpleNamespace(
            data_path=data_path,
            batch_size=batch_size,
            workers=workers,
            cache_validate="fast",
            single_channel=single_channel,
            input_channels=input_channels,
            seed=seed,
            allow_pickle=allow_pickle,
        )

        # Create a dummy logger
        class DummyLogger(logging.Logger):
            def __init__(self) -> None:
                super().__init__("DummyLogger")

            def debug(self, msg, *args, **kwargs):
                pass

            def info(self, msg, *args, **kwargs):
                if verbose:
                    print(msg % args if args else msg)

            def warning(self, msg, *args, **kwargs):
                if verbose:
                    print(f"WARNING: {msg % args if args else msg}")

            def error(self, msg, *args, **kwargs):
                print(f"ERROR: {msg % args if args else msg}")

        # Create a dummy accelerator for prepare_data compatibility
        # Note: explicit device capture needed since class body scope differs from function scope
        _device_for_accelerator = device

        class DummyAccelerator:
            is_main_process = True
            device = _device_for_accelerator
            num_processes = 1

            @staticmethod
            def wait_for_everyone():
                pass  # No-op for single-process

        import gc

        train_dl = val_dl = model = optimizer = scheduler = criterion = None
        validation_criterion = x = y = pred = loss = None
        train_loss_sum = val_loss_sum = None
        try:
            train_dl, val_dl, target_scaler, in_shape, out_dim = prepare_data(
                args, DummyLogger(), DummyAccelerator(), cache_dir=tmpdir
            )

            # Build model
            model, _target_shape = _build_model_for_targets(
                model_name,
                in_shape,
                out_dim,
                target_scaler,
                model_kwargs=model_kwargs,
                pretrained=False,
                in_channels=getattr(args, "in_channels", 1),
            )
            model = model.to(device)

            # Create optimizer
            optimizer = get_optimizer(
                name=optimizer_name,
                params=model.get_optimizer_groups(lr, weight_decay),
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
            )

            # Create loss function
            criterion = get_loss(name=loss_name, delta=huber_delta)
            criterion = criterion.to(device)
            validation_criterion = (
                torch.nn.MSELoss() if selection_metric == "mse" else criterion
            )

            # Create scheduler
            scheduler = get_scheduler(
                name=scheduler_name,
                optimizer=optimizer,
                epochs=epochs,
                steps_per_epoch=len(train_dl),
                patience=patience
                // 2,  # Zero is valid: reduce after the first bad epoch
                gamma=0.95 if scheduler_name == "exponential" else 0.5,
            )
            scheduler_step_per_batch = not is_epoch_based(scheduler_name)

            # Training state
            best_val_loss = float("inf")
            patience_ctr = 0
            epochs_trained = 0
            final_val_loss = float("inf")

            # MPS does not support float64 tensors; use float32 accumulators on MPS
            acc_dtype = torch.float32 if device.type == "mps" else torch.float64

            # Training loop
            for epoch in range(epochs):
                epochs_trained = epoch + 1

                # === Training Phase ===
                model.train()
                train_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
                train_samples = 0

                for x, y in train_dl:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(f"Trial exceeded {timeout_seconds} seconds.")
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type="cuda", dtype=amp_dtype, enabled=use_amp
                    ):
                        pred = model(x)
                        if pred.shape != y.shape:
                            raise ValueError(
                                f"Model output shape {tuple(pred.shape)} does not match "
                                f"target shape {tuple(y.shape)}."
                            )
                        loss = criterion(pred, y)

                    optimizer.zero_grad(set_to_none=True)

                    if use_grad_scaler:
                        scaler.scale(loss).backward()
                        if grad_clip > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), grad_clip
                            )
                        old_scale = (
                            scaler.get_scale() if scheduler_step_per_batch else 0.0
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer_was_skipped = (
                            scheduler_step_per_batch and scaler.get_scale() < old_scale
                        )
                    else:
                        loss.backward()
                        if grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), grad_clip
                            )
                        optimizer.step()
                        optimizer_was_skipped = False

                    if scheduler_step_per_batch and not optimizer_was_skipped:
                        scheduler.step()

                    train_loss_sum += loss.detach().to(acc_dtype) * x.size(0)
                    train_samples += x.size(0)

                _require_finite_loss(train_loss_sum, "Training")
                avg_train_loss = float(train_loss_sum.item()) / train_samples

                # === Validation Phase ===
                model.eval()
                val_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
                val_samples = 0

                with torch.inference_mode():
                    for x, y in val_dl:
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Trial exceeded {timeout_seconds} seconds."
                            )
                        x = x.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)

                        with torch.amp.autocast(
                            device_type="cuda", dtype=amp_dtype, enabled=use_amp
                        ):
                            pred = model(x)
                            if pred.shape != y.shape:
                                raise ValueError(
                                    f"Model output shape {tuple(pred.shape)} does not match "
                                    f"target shape {tuple(y.shape)}."
                                )
                            loss = validation_criterion(pred.float(), y.float())

                        val_loss_sum += loss.detach().to(acc_dtype) * x.size(0)
                        val_samples += x.size(0)

                _require_finite_loss(val_loss_sum, "Validation")
                avg_val_loss = float(val_loss_sum.item()) / val_samples
                final_val_loss = avg_val_loss

                # === Early Stopping Tracking (update best_val_loss before pruning check) ===
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_ctr = 0
                else:
                    patience_ctr += 1

                # === Optuna Integration ===
                if trial is not None:
                    # Report intermediate result
                    trial.report(avg_val_loss, epoch)

                    # Check if trial should be pruned
                    if trial.should_prune():
                        return {
                            "best_val_loss": best_val_loss,
                            "epochs_trained": epochs_trained,
                            "final_val_loss": final_val_loss,
                            "pruned": True,
                        }

                if patience_ctr >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

                # === LR Scheduling ===
                if not scheduler_step_per_batch:
                    if scheduler_name == "plateau":
                        scheduler.step(avg_val_loss)  # type: ignore[arg-type]
                    else:
                        scheduler.step()

                if verbose:
                    print(
                        f"Epoch {epoch + 1}/{epochs}: "
                        f"train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}"
                    )

            return {
                "best_val_loss": best_val_loss,
                "epochs_trained": epochs_trained,
                "final_val_loss": final_val_loss,
                "pruned": False,
            }
        finally:
            for _dl in (train_dl, val_dl):
                _ds = getattr(_dl, "dataset", None)
                if _ds is not None and hasattr(_ds, "close"):
                    with contextlib.suppress(Exception):
                        _ds.close()
            del (
                model,
                optimizer,
                scheduler,
                criterion,
                validation_criterion,
                train_dl,
                val_dl,
                x,
                y,
                pred,
                loss,
                train_loss_sum,
                val_loss_sum,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()


# ==============================================================================
# MAIN TRAINING FUNCTION
# ==============================================================================
def main():
    for _stream in (sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if callable(_reconfigure):
            with contextlib.suppress(Exception):
                _reconfigure(errors="replace")

    args, parser = parse_args()

    # Track whether --scheduler_factor was explicitly supplied via CLI or config.
    # ExponentialLR needs a gentle per-epoch decay (0.95) by default rather than
    # ReduceLROnPlateau's 0.5 step factor.
    raw_config: dict[str, Any] = {}
    cli_has_scheduler_factor = any(
        arg == "--scheduler_factor" or arg.startswith("--scheduler_factor=")
        for arg in sys.argv[1:]
    )

    # Load and merge config file if provided
    if args.config:
        from wavedl.utils.config import (
            load_config,
            merge_config_with_args,
            validate_config,
        )

        print(f"📄 Loading config from: {args.config}")
        raw_config = load_config(args.config)

        # Merge config with CLI args (CLI takes precedence; warn on unknown YAML keys)
        args = merge_config_with_args(
            raw_config, args, parser=parser, ignore_unknown=False
        )

    from wavedl.utils.config import _strip_known_section_prefix

    args._explicit_scheduler_factor = cli_has_scheduler_factor or any(
        k == "scheduler_factor" or _strip_known_section_prefix(k) == "scheduler_factor"
        for k in raw_config
    )

    from wavedl.models import import_model_modules

    import_model_modules(args.import_modules)

    # Handle --list_models flag
    if args.list_models:
        print("Available models (output contract):")
        for name in list_models():
            ModelClass = get_model(name)
            supports_field = getattr(ModelClass, "supports_spatial_output", False)
            requires_field = getattr(ModelClass, "requires_spatial_output", False)
            if requires_field:
                output_contract = "dense 2D field"
            elif supports_field:
                output_contract = "vector + dense 2D field"
            else:
                output_contract = "vector"
            # Get first non-empty docstring line
            if ModelClass.__doc__:
                lines = [
                    l.strip() for l in ModelClass.__doc__.splitlines() if l.strip()
                ]
                doc_first_line = lines[0] if lines else "No description"
            else:
                doc_first_line = "No description"
            print(f"  - {name} [{output_contract}]: {doc_first_line}")
        sys.exit(0)

    from wavedl.utils.config import validate_config

    invalid_options = []
    if raw_config:
        invalid_options.extend(validate_config(raw_config, parser=parser))
    for issue in validate_config(vars(args), parser=parser):
        if issue not in invalid_options:
            invalid_options.append(issue)
    if invalid_options:
        parser.error("; ".join(invalid_options))
    if args.fresh and args.resume:
        parser.error("--fresh and --resume are mutually exclusive.")
    try:
        args.model_kwargs = validate_model_kwargs(args.model, args.model_kwargs)
        parsed_betas, parsed_loss_weights, parsed_milestones = _parse_training_lists(
            args
        )
    except ValueError as exc:
        parser.error(str(exc))
    args._parsed_betas = parsed_betas
    args._parsed_loss_weights = parsed_loss_weights
    args._parsed_milestones = parsed_milestones

    configure_tf32(args)
    try:
        args.preprocessing = preprocessing_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.cv > 0 and uses_preprocessed_pipeline(args, args.preprocessing):
        parser.error(
            "Cross-validation does not yet support shard manifests, custom "
            "preprocessing, or fixed validation sets. Use standard training."
        )

    # Handle --cv flag (cross-validation mode)
    if args.cv > 0:
        if args.resume:
            parser.error("Cross-validation does not support --resume.")
        if args.selection_metric != "loss":
            parser.error(
                "Cross-validation does not support --selection_metric mse; it selects using the configured loss."
            )
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            parser.error(
                "Cross-validation requires a single process; launch with --num_gpus 1."
            )
        if args.constraint or args.constraint_file:
            parser.error(
                "Cross-validation does not support physical constraints. "
                "Use standard training for constrained regression."
            )
        if args.grad_accum_steps != 1:
            parser.error(
                "Cross-validation does not support gradient accumulation. "
                "Use --grad_accum_steps 1 or standard training."
            )
        if args.wandb:
            print("⚠️  Note: --wandb is ignored during cross-validation.")
        set_seed(args.seed)
        if args.deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True, warn_only=True)
            print("🔒 Deterministic mode enabled (slower but reproducible)")
        print(f"🔄 Cross-Validation Mode: {args.cv} folds")
        from wavedl.utils.cross_validation import run_cross_validation

        # Load data for CV using memory-efficient loader
        from wavedl.utils.data import DataSource, get_data_source

        data_format = DataSource.detect_format(args.data_path)
        source = get_data_source(data_format, allow_pickle=args.allow_pickle)

        # Use memory-mapped loading when available (now returns LazyDataHandle for all formats)
        _cv_handle = None
        if hasattr(source, "load_mmap"):
            if data_format == "npz":
                _cv_handle = source.load_mmap(args.data_path, keep_sparse=True)
            else:
                _cv_handle = source.load_mmap(args.data_path)
            X, y = _cv_handle.inputs, _cv_handle.outputs
        else:
            X, y = source.load(args.data_path)

        cv_interrupted = False
        try:
            # Keep object arrays of per-sample sparse matrices lazy so CV does
            # not blow up RAM (e.g., 131k x 500x500 int64 = 262 GB).
            from scipy.sparse import issparse

            is_sparse_seq = (
                isinstance(X, np.ndarray)
                and X.dtype == object
                and len(X) > 0
                and hasattr(X[0], "toarray")
            )
            if issparse(X):
                X = X.toarray()

            # Normalize MATLAB v7.3 (1, N) row-vector targets to (N, 1)
            if data_format == "mat" and getattr(y, "ndim", 0) == 2:
                y_arr = np.asarray(y[:])
                if (y_arr.shape[0] == 1 and y_arr.shape[1] == len(X)) or (
                    y_arr.shape[1] == 1 and y_arr.shape[0] != len(X)
                ):
                    y = y_arr.T
                else:
                    y = y_arr

            y = canonicalize_targets(y)
            cv_target_shape = tuple(y.shape[1:])

            # Validate and determine input shape (consistent with prepare_data)
            # Check for ambiguous shapes that could be multi-channel or shallow 3D volume
            sample_shape = tuple(X[0].shape) if is_sparse_seq else X.shape[1:]

            # Same heuristic as prepare_data: detect ambiguous 3D shapes
            is_ambiguous_shape = (
                len(sample_shape) == 3  # Exactly 3D: could be (C, H, W) or (D, H, W)
                and sample_shape[0] <= 16  # First dim looks like channels
                and sample_shape[1] > 16
                and sample_shape[2] > 16  # Both spatial dims are large
            )

            if is_ambiguous_shape and not args.single_channel:
                raise ValueError(
                    f"Ambiguous input shape detected: sample shape {sample_shape}. "
                    f"This could be either:\n"
                    f"  - Multi-channel 2D data (C={sample_shape[0]}, H={sample_shape[1]}, W={sample_shape[2]})\n"
                    f"  - Single-channel 3D volume (D={sample_shape[0]}, H={sample_shape[1]}, W={sample_shape[2]})\n\n"
                    f"If this is single-channel 3D/shallow volume data, use --single_channel flag.\n"
                    f"If this is multi-channel 2D data, reshape to (N*C, H, W) with adjusted targets."
                )

            # in_shape = spatial dimensions for model registry (channel added during training)
            in_shape = sample_shape

            if args.compile:
                cv_fold_env = os.environ.get("WAVEDL_CV_FOLD", "").strip()
                tag = (
                    f"cv_fold_{cv_fold_env}_pid_{os.getpid()}"
                    if cv_fold_env
                    else f"cv_pid_{os.getpid()}"
                )
                _setup_per_rank_compile_cache(extra_tag=tag)

            # Run cross-validation
            cv_results = run_cross_validation(
                X=X,
                y=y,
                model_name=args.model,
                in_shape=in_shape,
                out_size=y.shape[1],
                out_shape=cv_target_shape,
                folds=args.cv,
                stratify=args.cv_stratify,
                stratify_bins=args.cv_bins,
                batch_size=args.batch_size,
                lr=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                weight_decay=args.weight_decay,
                loss_name=args.loss,
                loss_weights=parsed_loss_weights,
                huber_delta=args.huber_delta,
                pretrained=args.pretrained,
                model_kwargs=args.model_kwargs,
                optimizer_name=args.optimizer,
                scheduler_name=args.scheduler,
                scheduler_patience=args.scheduler_patience,
                scheduler_factor=(
                    0.95
                    if args.scheduler == "exponential"
                    and not getattr(args, "_explicit_scheduler_factor", False)
                    else args.scheduler_factor
                ),
                min_lr=args.min_lr,
                betas=parsed_betas,
                momentum=args.momentum,
                output_dir=args.output_dir,
                workers=args.workers,
                seed=args.seed,
                grad_clip=args.grad_clip,
                nesterov=args.nesterov,
                step_size=args.step_size,
                milestones=parsed_milestones,
                warmup_epochs=args.warmup_epochs,
                precision=args.precision,
                compile_model=args.compile,
                fresh=args.fresh,
            )
            cv_interrupted = bool(
                isinstance(cv_results, dict) and cv_results.get("_interrupted")
            )
        finally:
            # Clean up file handle if HDF5/MAT
            if _cv_handle is not None and hasattr(_cv_handle, "close"):
                try:
                    _cv_handle.close()
                except Exception as e:
                    logging.debug(f"Failed to close CV data handle: {e}")
        if cv_interrupted:
            sys.exit(75)
        return

    # ==========================================================================
    # SYSTEM INITIALIZATION
    # ==========================================================================
    # Initialize Accelerator for DDP and mixed precision
    if args.grad_accum_steps < 1:
        raise ValueError(
            f"--grad_accum_steps must be >= 1, got {args.grad_accum_steps}"
        )

    # Gracefully fall back bf16 -> fp16 on pre-Ampere CUDA devices (V100/T4/P100)
    if (
        args.precision == "bf16"
        and torch.cuda.is_available()
        and not torch.cuda.is_bf16_supported()
    ):
        print(
            "⚠️  CUDA device does not support BF16; falling back to FP16 mixed precision."
        )
        args.precision = "fp16"

    is_cpu_run = os.environ.get("ACCELERATE_USE_CPU", "").lower() in (
        "1",
        "true",
        "yes",
    ) or (
        not torch.cuda.is_available()
        and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    )
    has_mpi_env = any(
        os.environ.get(var) for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")
    )
    accel_kwargs: dict[str, Any] = {}
    if is_cpu_run and "RANK" in os.environ and not has_mpi_env:
        accel_kwargs["kwargs_handlers"] = [InitProcessGroupKwargs(backend="gloo")]

    accelerator = Accelerator(
        mixed_precision=args.precision,
        gradient_accumulation_steps=args.grad_accum_steps,
        log_with="wandb" if args.wandb and WANDB_AVAILABLE else None,
        **accel_kwargs,
    )
    try:
        _run_training(args, accelerator)
    finally:
        try:
            accelerator.end_training()
        finally:
            accelerator.free_memory()
            if dist.is_initialized():
                dist.destroy_process_group()


def _run_training(args, accelerator):
    """Run training with cleanup guaranteed by the public entry point."""
    set_seed(args.seed)

    # Deterministic mode for scientific reproducibility
    # Disables TF32 and cuDNN benchmark for exact reproducibility (slower)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        accelerator.print("🔒 Deterministic mode enabled (slower but reproducible)")

    # Configure logging (rank 0 only prints to console)
    logging.basicConfig(
        level=logging.INFO if accelerator.is_main_process else logging.ERROR,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("Trainer")

    # Ensure output directory exists (critical for cache files, checkpoints, etc.)
    os.makedirs(args.output_dir, exist_ok=True)

    # Auto-detect optimal DataLoader workers if not specified
    if args.workers < 0:
        cpu_count = os.cpu_count() or 4
        num_gpus = accelerator.num_processes
        # Heuristic: 4-16 workers per GPU, bounded by available CPU cores
        # Increased cap from 8 to 16 for high-throughput GPUs (H100, A100)
        proposed = min(16, max(2, (cpu_count - 2) // num_gpus))

        # Probe shared memory: multi-worker DataLoaders use POSIX shm for
        # IPC. Environments with restricted /dev/shm (containers, CI, macOS
        # sandboxes) will crash with "torch_shm_manager ... Operation not
        # permitted".  Fall back to 0 workers (main-process loading) if shm
        # is unavailable.
        try:
            import multiprocessing.shared_memory as _shm

            test_block = _shm.SharedMemory(create=True, size=1)
            test_block.close()
            test_block.unlink()
            args.workers = proposed
        except (PermissionError, OSError):
            args.workers = 0
            if accelerator.is_main_process:
                logger.warning(
                    "⚠️  Shared memory unavailable — falling back to workers=0. "
                    "Multi-worker DataLoaders disabled."
                )

        if accelerator.is_main_process and args.workers > 0:
            logger.info(
                f"⚙️  Auto-detected workers: {args.workers} per GPU "
                f"(CPUs: {cpu_count}, GPUs: {num_gpus})"
            )

    if accelerator.is_main_process:
        logger.info(
            f"🚀 Training: {accelerator.num_processes} process(es) "
            f"on {accelerator.device.type.upper()}"
        )
        # Show the actual precision negotiated by Accelerator (may differ from
        # CLI default when launched via accelerate launch)
        actual_precision = accelerator.mixed_precision or "no"
        logger.info(
            f"   Model: {args.model} | Precision: {actual_precision} | Compile: {args.compile}"
        )
        logger.info(
            f"   Loss: {args.loss} | Optimizer: {args.optimizer} | Scheduler: {args.scheduler}"
        )
        logger.info(f"   Early Stopping Patience: {args.patience} epochs")
        if args.grad_accum_steps > 1:
            effective_bs = (
                args.batch_size * args.grad_accum_steps * accelerator.num_processes
            )
            logger.info(
                f"   Gradient Accumulation: {args.grad_accum_steps} steps "
                f"(effective batch size: {effective_bs})"
            )
        if args.save_every > 0:
            logger.info(f"   Periodic Checkpointing: Every {args.save_every} epochs")
        if args.resume:
            logger.info(f"   📂 Resuming from: {args.resume}")

    # ==========================================================================
    # AUTO-RESUME / RESUME FROM CHECKPOINT
    # ==========================================================================
    start_epoch = 0
    best_val_loss = float("inf")
    patience_ctr = 0
    history: list[dict[str, Any]] = []

    # Define checkpoint paths
    best_ckpt_path = os.path.join(args.output_dir, "best_checkpoint")
    interrupted_ckpt_path = os.path.join(args.output_dir, "interrupted_checkpoint")
    complete_flag_path = os.path.join(args.output_dir, "training_complete.flag")

    # Recover any checkpoint interrupted mid-replacement before --fresh archiving
    # or auto-resume discovery so a valid backup is never ignored or deleted.
    allow_pickle = bool(getattr(args, "allow_pickle", False))
    recovery_error: BaseException | None = None
    if accelerator.is_main_process:
        try:
            _recover_staged_checkpoint(
                args.output_dir, "best_checkpoint", logger, allow_pickle=allow_pickle
            )
            _recover_staged_checkpoint(
                args.output_dir,
                "interrupted_checkpoint",
                logger,
                allow_pickle=allow_pickle,
            )
            for entry in os.listdir(args.output_dir):
                if entry.startswith(".epoch_") and entry.endswith(
                    ("_checkpoint.prev", "_checkpoint.staging")
                ):
                    base_name = entry[1:].rsplit(".", 1)[0]
                    _recover_staged_checkpoint(
                        args.output_dir, base_name, logger, allow_pickle=allow_pickle
                    )
            if args.resume and not os.path.isdir(args.resume):
                resume_norm = os.path.normpath(args.resume)
                resume_base = os.path.basename(resume_norm)
                if resume_base in ("best_checkpoint", "interrupted_checkpoint") or (
                    resume_base.startswith("epoch_")
                    and resume_base.endswith("_checkpoint")
                ):
                    _recover_staged_checkpoint(
                        os.path.dirname(os.path.abspath(resume_norm)),
                        resume_base,
                        logger,
                        allow_pickle=allow_pickle,
                    )
        except BaseException as exc:
            recovery_error = exc
    _broadcast_rank0_error(recovery_error, accelerator, "recovering staged checkpoints")
    wait_for_everyone(accelerator)

    if args.fresh:
        fresh_error: BaseException | None = None
        if accelerator.is_main_process:
            try:
                archived = _archive_previous_run(args.output_dir)
                if archived is not None:
                    logger.info(f"Archived previous run to: {archived}")
            except BaseException as exc:
                fresh_error = exc
        _broadcast_rank0_error(fresh_error, accelerator, "archiving previous run")
        wait_for_everyone(accelerator)

    def _safe_read_ckpt_epoch(ckpt_path: str) -> int | None:
        from wavedl.utils.checkpoint_io import (
            TRAINING_META_JSON,
            TRAINING_META_PKL,
            load_training_meta,
        )

        if not _is_valid_checkpoint_dir(ckpt_path, allow_pickle=allow_pickle):
            return None
        has_meta = os.path.isfile(
            os.path.join(ckpt_path, TRAINING_META_JSON)
        ) or os.path.isfile(os.path.join(ckpt_path, TRAINING_META_PKL))
        if not has_meta:
            return 0
        try:
            meta_obj = load_training_meta(ckpt_path, allow_pickle=allow_pickle)
            if isinstance(meta_obj, dict):
                return int(meta_obj.get("epoch", 0))
        except ValueError as exc:
            if "--allow_pickle" in str(exc):
                raise
            logger.warning(
                f"⚠️  Skipping corrupt checkpoint metadata in {ckpt_path}: {exc}"
            )
        except (
            OSError,
            EOFError,
            json.JSONDecodeError,
            pickle.UnpicklingError,
            TypeError,
        ) as exc:
            logger.warning(
                f"⚠️  Skipping corrupt checkpoint metadata in {ckpt_path}: {exc}"
            )
        return None

    # Auto-resume logic (if not --fresh and no explicit --resume)
    # Compare epoch numbers across interrupted, best, and periodic checkpoints
    # so a stale older interrupted_checkpoint never rewinds a newer run.
    # Evaluate on rank 0 and broadcast to prevent DDP divergence under NFS cache lag.
    training_already_complete = False
    resume_discovery_error: BaseException | None = None
    if not args.fresh and args.resume is None and accelerator.is_main_process:
        try:
            if os.path.exists(complete_flag_path):
                training_already_complete = True
                logger.info(
                    "✅ Training already completed (early stopping). Use --fresh to retrain."
                )
            else:
                latest_ckpt = None
                latest_epoch = -1

                if os.path.isdir(best_ckpt_path):
                    ep = _safe_read_ckpt_epoch(best_ckpt_path)
                    if ep is not None and ep > latest_epoch:
                        latest_epoch = ep
                        latest_ckpt = best_ckpt_path

                for entry in os.listdir(args.output_dir):
                    if not entry.startswith("epoch_") or not entry.endswith(
                        "_checkpoint"
                    ):
                        continue
                    ckpt_candidate = os.path.join(args.output_dir, entry)
                    if not os.path.isdir(ckpt_candidate):
                        continue
                    ep = _safe_read_ckpt_epoch(ckpt_candidate)
                    if ep is not None and ep > latest_epoch:
                        latest_epoch = ep
                        latest_ckpt = ckpt_candidate

                if os.path.isdir(interrupted_ckpt_path):
                    interrupted_ep = _safe_read_ckpt_epoch(interrupted_ckpt_path)
                    if interrupted_ep is not None:
                        if not is_epoch_based(args.scheduler):
                            if latest_ckpt is not None:
                                logger.warning(
                                    f"⚠️  Ignoring emergency checkpoint (epoch {interrupted_ep}) "
                                    f"for per-batch scheduler '{args.scheduler}' in favor of "
                                    f"epoch-boundary checkpoint at epoch {latest_epoch}."
                                )
                            else:
                                # Preserve explicit error in _validate_emergency_resume when
                                # no epoch-boundary checkpoint exists.
                                latest_epoch = interrupted_ep
                                latest_ckpt = interrupted_ckpt_path
                        elif interrupted_ep > latest_epoch:
                            latest_epoch = interrupted_ep
                            latest_ckpt = interrupted_ckpt_path
                        else:
                            logger.warning(
                                f"⚠️  Ignoring emergency checkpoint (epoch {interrupted_ep}) "
                                f"in favor of exact epoch-boundary checkpoint at epoch {latest_epoch}."
                            )

                if latest_ckpt is not None:
                    args.resume = latest_ckpt
                    label = (
                        "interrupted checkpoint"
                        if latest_ckpt == interrupted_ckpt_path
                        else f"latest checkpoint (epoch {latest_epoch})"
                    )
                    logger.info(f"🔄 Auto-resuming from {label}: {latest_ckpt}")
        except BaseException as exc:
            resume_discovery_error = exc
    _broadcast_rank0_error(
        resume_discovery_error, accelerator, "discovering checkpoint for auto-resume"
    )

    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        resume_sync = [training_already_complete, args.resume]
        dist.broadcast_object_list(resume_sync, src=0)
        training_already_complete, args.resume = resume_sync

    if training_already_complete:
        return

    # Track whether we need to clean up a consumed interrupted checkpoint.
    # Resolve paths so relative/trailing-slash/absolute --resume paths match cleanly.
    _cleanup_interrupted_pending = False
    if args.resume and os.path.exists(interrupted_ckpt_path):
        try:
            _cleanup_interrupted_pending = (
                Path(args.resume).resolve() == Path(interrupted_ckpt_path).resolve()
            )
        except OSError:
            _cleanup_interrupted_pending = args.resume == interrupted_ckpt_path

    # Capture checkpoint normalization and metadata before prepare_data can invalidate a cache.
    # Legacy periodic/emergency checkpoints kept their scaler in the run folder.
    from wavedl.utils.checkpoint_io import (
        load_scaler,
        load_training_meta,
        save_scaler,
        save_training_meta,
    )

    resume_scaler = None
    if args.resume:
        if not os.path.isdir(args.resume):
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        if _validate_emergency_resume(args.resume, args.scheduler):
            logger.warning(
                "Resuming an emergency checkpoint replays the interrupted epoch "
                "from mid-epoch model/optimizer state. This recovery is not exact; "
                "partial gradients, RNG state, and AMP scaler state are not restored. "
                "Use an epoch-boundary checkpoint for reproducible continuation."
            )
        resume_scaler, _ = load_scaler(
            args.resume, fallback_parent=True, allow_pickle=allow_pickle
        )
        if resume_scaler is None:
            logger.warning(
                "Checkpoint scaler not found; normalization compatibility cannot "
                "be verified for this legacy checkpoint."
            )

    # ==========================================================================
    # DATA & MODEL LOADING
    # ==========================================================================
    effective_cache_dir = getattr(args, "cache_dir", None) or args.output_dir
    train_dl, val_dl, scaler, in_shape, out_dim = prepare_data(
        args,
        logger,
        accelerator,
        cache_dir=effective_cache_dir,
        expected_scaler=resume_scaler,
    )
    # Save scaler to output_dir (when using separate cache_dir) and compute dataset
    # fingerprints on rank 0, syncing any I/O error before broadcast_object_list.
    setup_io_error: BaseException | None = None
    run_fingerprints: dict[str, Any] = {}
    if accelerator.is_main_process:
        try:
            separate_cache = os.path.abspath(effective_cache_dir) != os.path.abspath(
                args.output_dir
            )
            if scaler is not None and separate_cache:
                save_scaler(scaler, args.output_dir)
            run_fingerprints = _compute_run_data_fingerprints(args)
        except BaseException as exc:
            setup_io_error = exc
    _broadcast_rank0_error(
        setup_io_error, accelerator, "saving scaler and computing dataset fingerprints"
    )
    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        fp_sync = [run_fingerprints]
        dist.broadcast_object_list(fp_sync, src=0)
        run_fingerprints = fp_sync[0]

    # Build model using registry
    model, target_shape = _build_model_for_targets(
        args.model,
        in_shape,
        out_dim,
        scaler,
        model_kwargs=getattr(args, "model_kwargs", {}),
        pretrained=args.pretrained,
        in_channels=getattr(args, "in_channels", 1),
    )

    if accelerator.is_main_process:
        param_info = model.parameter_summary()
        logger.info(
            f"   Model Parameters: {param_info['trainable_parameters']:,} trainable"
        )
        logger.info(f"   Model Size: {param_info['total_mb']:.2f} MB")

    # Initialize WandB after auto-resume completion check & data loading (so
    # completed runs don't spawn empty trackers and in_channels is recorded),
    # and BEFORE wandb.watch() / torch.compile().
    if args.wandb and WANDB_AVAILABLE:
        tracker_error: BaseException | None = None
        if accelerator.is_main_process:
            try:
                wandb_cfg = {
                    k: v for k, v in vars(args).items() if not k.startswith("_")
                }
                accelerator.init_trackers(
                    project_name=args.project_name,
                    config=wandb_cfg,
                    init_kwargs={
                        "wandb": {"name": args.run_name or f"{args.model}_run"}
                    },
                )
                # Optional WandB model watching (opt-in due to overhead on large models)
                if args.wandb_watch:
                    wandb.watch(model, log="gradients", log_freq=100)
                    logger.info("   📊 WandB gradient watching enabled")
            except BaseException as exc:
                tracker_error = exc
        _broadcast_rank0_error(
            tracker_error, accelerator, "initializing WandB trackers"
        )

    # Torch 2.0 compilation (requires compatible Triton on GPU)
    if args.compile:
        _setup_per_rank_compile_cache()
        try:
            # Test if Triton is available - just import the package
            # Different Triton versions have different internal APIs, so just check base import
            import triton

            model = torch.compile(model)
            if accelerator.is_main_process:
                logger.info("   ✔ torch.compile enabled (Triton backend)")
        except ImportError as e:
            if accelerator.is_main_process:
                if "triton" in str(e).lower():
                    logger.warning(
                        "   ⚠ Triton not installed or incompatible version - torch.compile disabled. "
                        "Training will proceed without compilation."
                    )
                else:
                    logger.warning(
                        f"   ⚠ torch.compile setup failed: {e}. Continuing without compilation."
                    )
        except Exception as e:
            if accelerator.is_main_process:
                logger.warning(
                    f"   ⚠ torch.compile failed: {e}. Continuing without compilation."
                )

    # ==========================================================================
    # OPTIMIZER, SCHEDULER & LOSS CONFIGURATION
    # ==========================================================================
    if hasattr(args, "_parsed_betas"):
        betas = args._parsed_betas
        loss_weights = args._parsed_loss_weights
        milestones = args._parsed_milestones
    else:
        betas, loss_weights, milestones = _parse_training_lists(args)

    selection_objective = _build_selection_objective(args, loss_weights)
    checkpoint_extra_meta: dict[str, Any] = {
        **run_fingerprints,
        "selection_metric": args.selection_metric,
        "selection_objective": selection_objective,
    }

    # Create optimizer using factory
    optimizer = get_optimizer(
        name=args.optimizer,
        params=model.get_optimizer_groups(args.lr, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        nesterov=args.nesterov,
        betas=betas,
    )

    # Create loss function using factory
    criterion = get_loss(
        name=args.loss,
        weights=loss_weights,
        delta=args.huber_delta,
    )

    # ==========================================================================
    # PHYSICAL CONSTRAINTS INTEGRATION
    # ==========================================================================
    from wavedl.utils.constraints import (
        PhysicsConstrainedLoss,
        build_constraints,
    )

    # Build soft constraints
    soft_constraints = build_constraints(
        expressions=args.constraint,
        file_path=args.constraint_file,
        reduction=args.constraint_reduction,
    )

    # Wrap criterion with PhysicsConstrainedLoss if we have soft constraints
    if soft_constraints:
        # Pass output scaler so constraints can be evaluated in physical space
        output_mean = scaler.mean_ if hasattr(scaler, "mean_") else None
        output_std = scaler.scale_ if hasattr(scaler, "scale_") else None
        criterion = PhysicsConstrainedLoss(
            criterion,
            soft_constraints,
            weights=args.constraint_weight,
            output_mean=output_mean,
            output_std=output_std,
        )
        if accelerator.is_main_process:
            logger.info(
                f"   🔬 Physical constraints: {len(soft_constraints)} constraint(s) "
                f"with weight(s) {args.constraint_weight}"
            )
            if output_mean is not None:
                logger.info(
                    "   📐 Constraints evaluated in physical space (denormalized)"
                )

    # Move criterion to device AFTER constraint wrapping so denormalization
    # buffers and WeightedMSELoss weights reside on accelerator.device.
    criterion = criterion.to(accelerator.device)

    validation_criterion = (
        torch.nn.MSELoss()
        if args.selection_metric == "mse"
        else criterion.base_loss
        if isinstance(criterion, PhysicsConstrainedLoss)
        else criterion
    )

    # Track if scheduler should step per batch (OneCycleLR) or per epoch
    scheduler_step_per_batch = not is_epoch_based(args.scheduler)
    scheduler_gamma = (
        0.95
        if args.scheduler == "exponential"
        and not getattr(args, "_explicit_scheduler_factor", False)
        else args.scheduler_factor
    )

    # ==========================================================================
    # DDP Preparation Strategy:
    # - For batch-based schedulers (OneCycleLR): prepare DataLoaders first to get
    #   the correct sharded batch count, then create scheduler
    # - For epoch-based schedulers: create scheduler before prepare (no issue)
    # ==========================================================================
    if scheduler_step_per_batch:
        # BATCH-BASED SCHEDULER (e.g., OneCycleLR)
        # Prepare model, optimizer, dataloaders FIRST to get sharded loader length
        model, optimizer, train_dl, val_dl = accelerator.prepare(
            model, optimizer, train_dl, val_dl
        )
        if len(train_dl) == 0:
            raise ValueError(
                f"Training DataLoader produced 0 batches per rank "
                f"(batch_size={args.batch_size}, num_processes={accelerator.num_processes}). "
                "Reduce --batch_size or --num_gpus, or provide more training samples."
            )

        # Now create scheduler with the CORRECT sharded steps_per_epoch
        steps_per_epoch = math.ceil(len(train_dl) / args.grad_accum_steps)
        scheduler = get_scheduler(
            name=args.scheduler,
            optimizer=optimizer,
            epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
            min_lr=args.min_lr,
            patience=args.scheduler_patience,
            factor=args.scheduler_factor,
            gamma=scheduler_gamma,  # For Step/MultiStep/Exponential schedulers
            step_size=args.step_size,
            milestones=milestones,
            warmup_epochs=args.warmup_epochs,
        )
        # The schedule already counts optimizer updates per rank. Accelerate's
        # scheduler wrapper would multiply steps by the world size a second time.
        scheduler = accelerator.prepare(scheduler)
        scheduler.step_with_optimizer = False
    else:
        # EPOCH-BASED SCHEDULER (plateau, cosine, step, etc.)
        # Create scheduler before prepare (no batch count dependency)
        scheduler = get_scheduler(
            name=args.scheduler,
            optimizer=optimizer,
            epochs=args.epochs,
            steps_per_epoch=None,
            min_lr=args.min_lr,
            patience=args.scheduler_patience,
            factor=args.scheduler_factor,
            gamma=scheduler_gamma,  # For Step/MultiStep/Exponential schedulers
            step_size=args.step_size,
            milestones=milestones,
            warmup_epochs=args.warmup_epochs,
        )

        # DON'T include scheduler in accelerator.prepare() for any epoch-based
        # scheduler. We handle stepping on rank 0 only, then broadcast LR.
        # This prevents Accelerate's wrapper from interfering with step counts.
        model, optimizer, train_dl, val_dl = accelerator.prepare(
            model, optimizer, train_dl, val_dl
        )
        if len(train_dl) == 0:
            raise ValueError(
                f"Training DataLoader produced 0 batches per rank "
                f"(batch_size={args.batch_size}, num_processes={accelerator.num_processes}). "
                "Reduce --batch_size or --num_gpus, or provide more training samples."
            )
        # Register scheduler for checkpointing so state is saved/loaded on resume
        accelerator.register_for_checkpointing(scheduler)

    if args.resume:
        if os.path.exists(args.resume):
            logger.info(f"🔄 Loading checkpoint from: {args.resume}")

            resume_meta = load_training_meta(args.resume, allow_pickle=allow_pickle)
            if resume_meta is not None:
                # Recompute fingerprints under the checkpoint's hash mode if
                # different from current --cache_validate so comparison is apples-to-apples.
                saved_fp_mode = resume_meta.get("data_fingerprint_mode")
                compare_fps = run_fingerprints
                if saved_fp_mode is not None and saved_fp_mode != run_fingerprints.get(
                    "data_fingerprint_mode"
                ):
                    fp_error: BaseException | None = None
                    if accelerator.is_main_process:
                        try:
                            compare_fps = _compute_run_data_fingerprints(
                                args, mode=saved_fp_mode
                            )
                        except BaseException as exc:
                            fp_error = exc
                    _broadcast_rank0_error(
                        fp_error,
                        accelerator,
                        "recomputing dataset fingerprints for resume",
                    )
                    if (
                        accelerator.num_processes > 1
                        and dist.is_available()
                        and dist.is_initialized()
                    ):
                        cfp_sync = [compare_fps]
                        dist.broadcast_object_list(cfp_sync, src=0)
                        compare_fps = cfp_sync[0]
                _validate_resume_metadata(
                    resume_meta,
                    args.model,
                    in_shape,
                    out_dim,
                    target_shape,
                    in_channels=getattr(args, "in_channels", 1),
                    preprocessing=getattr(args, "preprocessing", None),
                    scheduler_name=args.scheduler,
                    optimizer_name=args.optimizer,
                    model_kwargs=getattr(args, "model_kwargs", {}),
                    data_fingerprint=compare_fps.get("data_fingerprint"),
                    val_data_fingerprint=compare_fps.get("val_data_fingerprint"),
                    uses_fixed_val=bool(getattr(args, "val_data_path", None)),
                    val_split=compare_fps.get("val_split"),
                    seed=compare_fps.get("seed"),
                    selection_objective=selection_objective,
                )

            # Detect checkpoint format: standalone (from KeyboardInterrupt)
            # vs accelerator-managed (from normal save_state)
            standalone_weights = os.path.join(args.resume, "model_weights.pth")
            if os.path.exists(standalone_weights):
                # Standalone format: model_weights.pth + optimizer.pt
                unwrapped = _unwrap_compiled_model(accelerator, model)
                raw_state = torch.load(
                    standalone_weights, map_location="cpu", weights_only=True
                )
                unwrapped.load_state_dict(_clean_state_dict_prefixes(raw_state))
                standalone_optim = os.path.join(args.resume, "optimizer.pt")
                if os.path.exists(standalone_optim):
                    optimizer.load_state_dict(
                        torch.load(
                            standalone_optim, map_location="cpu", weights_only=True
                        )
                    )
                # Restore scheduler state (prevents LR schedule restart on resume)
                standalone_scheduler = os.path.join(args.resume, "scheduler.pt")
                if os.path.exists(standalone_scheduler):
                    scheduler.load_state_dict(
                        torch.load(
                            standalone_scheduler,
                            map_location="cpu",
                            weights_only=True,
                        )
                    )
                    logger.info(
                        "   Loaded standalone checkpoint (emergency format, scheduler restored)"
                    )
                else:
                    logger.warning(
                        "   ⚠️ Loaded standalone checkpoint WITHOUT scheduler state — "
                        "LR schedule will restart from scratch"
                    )
            else:
                try:
                    accelerator.load_state(args.resume)
                except (RuntimeError, FileNotFoundError, KeyError) as load_err:
                    # Fallback for cross-topology (DDP/compile <-> single-GPU) or
                    # cross-precision (fp16 <-> bf16/no where scaler.pt is absent).
                    logger.warning(
                        f"   ⚠️ Exact accelerator.load_state failed ({load_err}); "
                        "falling back to prefix-cleaned component restoration."
                    )
                    unwrapped = _unwrap_compiled_model(accelerator, model)
                    ckpt_weights = None
                    for w_name in (
                        "pytorch_model.bin",
                        "model.safetensors",
                        "model.bin",
                        "model.pth",
                    ):
                        candidate = os.path.join(args.resume, w_name)
                        if os.path.isfile(candidate):
                            ckpt_weights = candidate
                            break
                    if ckpt_weights is None:
                        raise
                    if ckpt_weights.endswith(".safetensors"):
                        from safetensors.torch import load_file as _load_st

                        raw_state = _load_st(ckpt_weights)
                    else:
                        raw_state = torch.load(
                            ckpt_weights, map_location="cpu", weights_only=True
                        )
                    unwrapped.load_state_dict(_clean_state_dict_prefixes(raw_state))
                    for opt_name in ("optimizer.bin", "optimizer.pt"):
                        opt_path = os.path.join(args.resume, opt_name)
                        if os.path.isfile(opt_path):
                            optimizer.load_state_dict(
                                torch.load(
                                    opt_path, map_location="cpu", weights_only=True
                                )
                            )
                            break
                    sched_candidates = (
                        ("scheduler.bin", "scheduler.pt")
                        if scheduler_step_per_batch
                        else ("custom_checkpoint_0.pkl", "scheduler.pt")
                    )
                    for sched_name in sched_candidates:
                        sched_path = os.path.join(args.resume, sched_name)
                        if os.path.isfile(sched_path):
                            scheduler.load_state_dict(
                                torch.load(
                                    sched_path, map_location="cpu", weights_only=True
                                )
                            )
                            break
                    grad_scaler = getattr(accelerator, "scaler", None)
                    scaler_pt = os.path.join(args.resume, "scaler.pt")
                    if grad_scaler is not None and os.path.isfile(scaler_pt):
                        grad_scaler.load_state_dict(
                            torch.load(scaler_pt, map_location="cpu", weights_only=True)
                        )

            # Restore training metadata
            if resume_meta is not None:
                start_epoch = resume_meta.get("epoch", 0)
                best_val_loss = resume_meta.get("best_val_loss", float("inf"))
                patience_ctr = resume_meta.get("patience_ctr", 0)
                logger.info(
                    f"   ✅ Restored: Epoch {start_epoch}, Best Loss: {best_val_loss:.6f}"
                )
            else:
                logger.warning(
                    "   ⚠️ checkpoint training metadata not found, starting from epoch 0"
                )

            # OneCycle is a fixed-budget schedule. Preserve its saved phases;
            # changing only total_steps would extrapolate beyond the final phase.
            if scheduler_step_per_batch:
                base_sched = getattr(scheduler, "scheduler", scheduler)
                remaining_steps = max(0, args.epochs - start_epoch) * math.ceil(
                    len(train_dl) / args.grad_accum_steps
                )
                if (
                    isinstance(base_sched, torch.optim.lr_scheduler.OneCycleLR)
                    and base_sched.last_epoch + remaining_steps > base_sched.total_steps
                ):
                    raise ValueError(
                        "Cannot extend a resumed OneCycleLR beyond its saved update "
                        "budget. Resume with the original --epochs and update count "
                        "per epoch (batch size, gradient accumulation, and world size), "
                        "or use --fresh to start a new schedule."
                    )

            # Restore history, filtering to epochs <= start_epoch to avoid
            # duplicate rows (including across cross-directory resumes).
            history_path = os.path.join(args.output_dir, "training_history.csv")
            if os.path.exists(history_path):
                try:
                    full_history = pd.read_csv(history_path).to_dict("records")
                except pd.errors.EmptyDataError:
                    full_history = []
                if full_history and "epoch" in full_history[0]:
                    history = [
                        row
                        for row in full_history
                        if int(row.get("epoch", 0)) <= start_epoch
                    ]
                else:
                    history = full_history[:start_epoch]
                if len(full_history) > len(history):
                    logger.info(
                        f"   ✅ Loaded {len(history)} of {len(full_history)} history "
                        f"epochs (truncated to checkpoint epoch {start_epoch})"
                    )
                else:
                    logger.info(f"   ✅ Loaded {len(history)} epochs from history")
            # Remove stale completion flag only after resume validation succeeds
            flag_rm_error: BaseException | None = None
            if accelerator.is_main_process and os.path.exists(complete_flag_path):
                try:
                    os.remove(complete_flag_path)
                except FileNotFoundError:
                    pass
                except BaseException as exc:
                    flag_rm_error = exc
            _broadcast_rank0_error(
                flag_rm_error, accelerator, "removing stale training_complete.flag"
            )
            wait_for_everyone(accelerator)
        else:
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")

    # ==========================================================================
    # PHYSICAL METRIC SETUP
    # ==========================================================================
    # Keep physical scale on CPU where vector MAE is computed (avoids per-epoch copy)
    phys_scale_cpu = torch.tensor(scaler.scale_, dtype=torch.float32)
    is_field_output = len(target_shape) > 1

    # ==========================================================================
    # TRAINING LOOP
    # ==========================================================================
    # Initialize epoch and install stop-signal handlers BEFORE logging the
    # console header so Windows CTRL_BREAK_EVENT / HPC SIGTERM arriving right
    # after the header appears always routes into emergency checkpointing.
    epoch = start_epoch

    def _handle_stop_signal(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm_handler = (
        signal.signal(signal.SIGTERM, _handle_stop_signal) if in_main_thread else None
    )
    prev_sigbreak_handler = (
        signal.signal(signal.SIGBREAK, _handle_stop_signal)
        if in_main_thread and hasattr(signal, "SIGBREAK")
        else None
    )

    try:
        # Dynamic console header
        if accelerator.is_main_process:
            base_cols = [
                "Ep",
                "TrnLoss",
                "ValLoss",
                "R2",
                "PCC",
                "GradN",
                "LR",
                "MAE_Avg",
            ]
            param_cols = [f"MAE_P{i}" for i in range(out_dim)]
            header = (
                "{:<4} | {:<8} | {:<8} | {:<6} | {:<6} | {:<6} | {:<8} | {:<8}".format(
                    *base_cols
                )
            )
            header += " | " + " | ".join([f"{c:<8}" for c in param_cols])
            logger.info("=" * len(header))
            logger.info(header)
            logger.info("=" * len(header))

        if training_already_complete:
            return

        total_training_time = (
            float(history[-1].get("total_time", 0.0)) if history else 0.0
        )

        # MPS does not support float64 tensors; use float32 accumulators on MPS
        acc_dtype = torch.float32 if accelerator.device.type == "mps" else torch.float64

        for epoch in range(start_epoch, args.epochs):
            epoch_start_time = time.time()

            # ==================== TRAINING PHASE ====================
            model.train()
            # Use GPU tensors for loss and grad-norm accumulation (zero per-step .item() syncs)
            train_loss_sum = torch.tensor(
                0.0, device=accelerator.device, dtype=acc_dtype
            )
            train_samples = 0
            accumulated_samples = 0
            window_nonfinite = torch.zeros(
                (), dtype=torch.bool, device=accelerator.device
            )
            grad_norm_sum = torch.tensor(
                0.0, device=accelerator.device, dtype=acc_dtype
            )
            grad_norm_count = torch.tensor(
                0.0, device=accelerator.device, dtype=acc_dtype
            )

            pbar = tqdm(
                train_dl,
                disable=not accelerator.is_main_process,
                leave=False,
                desc=f"Epoch {epoch + 1}",
            )

            for x, y in pbar:
                with accelerator.accumulate(model):
                    # Use mixed precision for forward pass (respects --precision flag)
                    with accelerator.autocast():
                        pred = model(x)
                        if pred.shape != y.shape:
                            raise ValueError(
                                f"Model output shape {tuple(pred.shape)} does not match "
                                f"target shape {tuple(y.shape)}."
                            )
                        # Pass physical-unit inputs for input-dependent constraints
                        if isinstance(criterion, PhysicsConstrainedLoss):
                            constraint_inputs = (
                                inverse_transform_inputs(x, args.preprocessing)
                                if args.preprocessing.get("input_transform", "none")
                                != "none"
                                else x
                            )
                            loss = criterion(pred, y, constraint_inputs)
                        else:
                            loss = criterion(pred, y)

                    window_nonfinite = _flag_nonfinite_loss(loss, window_nonfinite)
                    accumulated_samples += x.size(0)
                    # Weight by batch size relative to the nominal size so a
                    # partial final batch contributes per sample, not per batch.
                    accelerator.backward(loss * (x.size(0) / args.batch_size))

                    skip_nonfinite_step = False
                    if accelerator.sync_gradients:
                        already_unscaled = _rescale_accumulation_window(
                            model,
                            accumulated_samples,
                            args.batch_size,
                            accelerator,
                        )
                        accumulated_samples = 0
                        if args.grad_clip > 0:
                            if already_unscaled:
                                grad_norm = torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), args.grad_clip
                                )
                            else:
                                grad_norm = accelerator.clip_grad_norm_(
                                    model.parameters(), args.grad_clip
                                )
                        else:
                            if not already_unscaled:
                                accelerator.unscale_gradients()
                            grads = [
                                p.grad for p in model.parameters() if p.grad is not None
                            ]
                            grad_norm = (
                                torch.nn.utils.get_total_norm(grads) if grads else None
                            )

                        is_finite_gn = (
                            torch.isfinite(grad_norm)
                            if grad_norm is not None
                            else torch.ones(
                                (), dtype=torch.bool, device=accelerator.device
                            )
                        )
                        grad_scaler = getattr(accelerator, "scaler", None)
                        need_grad_guard = (
                            grad_scaler is None or already_unscaled
                        ) and grad_norm is not None

                        # Single fused host sync (and at most one DDP collective)
                        # per optimizer update for loss and gradient finiteness.
                        if need_grad_guard:
                            step_flags = torch.stack(
                                [
                                    window_nonfinite.to(dtype=torch.int32),
                                    (~is_finite_gn).to(dtype=torch.int32),
                                ]
                            )
                            if accelerator.num_processes > 1:
                                step_flags = accelerator.reduce(
                                    step_flags, reduction="sum"
                                )
                            loss_nf_count, grad_nf_count = step_flags.tolist()
                        else:
                            loss_flag = window_nonfinite.to(dtype=torch.int32)
                            if accelerator.num_processes > 1:
                                loss_flag = accelerator.reduce(
                                    loss_flag, reduction="sum"
                                )
                            loss_nf_count = int(loss_flag.item())
                            grad_nf_count = 0
                        window_nonfinite = torch.zeros_like(window_nonfinite)

                        if loss_nf_count > 0:
                            raise FloatingPointError(
                                "Training loss is non-finite; training aborted."
                            )
                        if grad_nf_count > 0:
                            skip_nonfinite_step = True
                            if grad_scaler is not None:
                                # Partial-window FP16 rescaling after unscale_()
                                # can overflow without tripping cached found_inf;
                                # skip optimizer.step(), back off scale, and reset state.
                                grad_scaler.update(
                                    max(
                                        1e-4,
                                        grad_scaler.get_scale()
                                        * grad_scaler.get_backoff_factor(),
                                    )
                                )
                            if accelerator.is_main_process:
                                logger.warning(
                                    "⚠️  Skipping optimizer step due to non-finite gradient norm."
                                )
                        elif grad_norm is not None:
                            safe_gn = torch.where(
                                is_finite_gn,
                                grad_norm.detach().to(acc_dtype),
                                torch.zeros(
                                    (),
                                    device=accelerator.device,
                                    dtype=acc_dtype,
                                ),
                            )
                            grad_norm_sum += safe_gn
                            grad_norm_count += is_finite_gn.to(acc_dtype)

                    if not skip_nonfinite_step:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()

                    # Per-batch LR scheduling (e.g., OneCycleLR)
                    if (
                        scheduler_step_per_batch
                        and accelerator.sync_gradients
                        and not skip_nonfinite_step
                        and not accelerator.optimizer_step_was_skipped
                    ):
                        scheduler.step()

                    # Accumulate as tensors to avoid .item() sync per batch
                    train_loss_sum += loss.detach().to(acc_dtype) * x.size(0)
                    train_samples += x.size(0)

            # Single combined all-reduce at epoch end (loss + sample count together)
            train_stats = torch.stack(
                [
                    train_loss_sum,
                    torch.tensor(
                        float(train_samples),
                        device=accelerator.device,
                        dtype=acc_dtype,
                    ),
                ]
            )
            global_stats = accelerator.reduce(train_stats, reduction="sum").tolist()
            avg_train_loss = float(global_stats[0] / global_stats[1])
            gn_count_val = float(grad_norm_count.item())
            avg_grad_norm = (
                float(grad_norm_sum.item()) / gn_count_val if gn_count_val > 0 else 0.0
            )

            # ==================== VALIDATION PHASE ====================
            model.eval()
            # Accumulate predictions locally ON CPU to prevent GPU OOM
            local_preds = []
            local_targets = []
            field_metrics = (
                StreamingFieldMetrics(out_dim, np.asarray(scaler.scale_))
                if is_field_output and accelerator.is_main_process
                else None
            )
            val_loss_sum = torch.tensor(0.0, device=accelerator.device, dtype=acc_dtype)
            val_samples = 0
            field_nonfinite = False
            field_preview_limit = 4
            # DataLoader lengths match across ranks, so every rank fails
            # together here rather than deadlocking in a later collective.
            if len(val_dl) == 0:
                raise RuntimeError("Validation loader produced no samples.")

            # Collectives write their result tensors from backend worker threads.
            # Normal no-grad tensors permit those writes (inference tensors do not).
            # Every rank must join each gather; only rank 0 scores the gathered
            # data, and the scalar metric is broadcast below.
            is_main = accelerator.is_main_process
            with torch.no_grad():
                for x, y in val_dl:
                    # Use mixed precision for validation (consistent with training)
                    with accelerator.autocast():
                        pred = model(x)
                        if pred.shape != y.shape:
                            raise ValueError(
                                f"Model output shape {tuple(pred.shape)} does not match "
                                f"target shape {tuple(y.shape)}."
                            )

                    # Gather one batch at a time so Accelerate removes only the
                    # duplicated samples from DDP's final batch. Gathering a
                    # concatenated epoch makes its remainder logic trim valid
                    # samples from every earlier batch.
                    gathered_pred_batch, gathered_target_batch = (
                        accelerator.gather_for_metrics((pred.detach(), y.detach()))
                    )
                    if not is_main:
                        continue

                    batch_samples = len(gathered_pred_batch)
                    pred_fp32 = gathered_pred_batch.float()
                    target_fp32 = gathered_target_batch.float()
                    val_loss_sum += (
                        validation_criterion(pred_fp32, target_fp32)
                        .detach()
                        .to(acc_dtype)
                        * batch_samples
                    )
                    val_samples += batch_samples

                    if is_field_output:
                        # Dense maps are scored as they stream; guard finiteness
                        # before StreamingFieldMetrics so rank 0 never raises
                        # mid-loop while peer ranks block in gather_for_metrics.
                        pred_numpy = pred_fp32.cpu().numpy()
                        target_numpy = target_fp32.cpu().numpy()
                        if not (
                            np.isfinite(pred_numpy).all()
                            and np.isfinite(target_numpy).all()
                        ):
                            field_nonfinite = True
                        elif not field_nonfinite:
                            field_metrics.update(target_numpy, pred_numpy)
                        preview_remaining = field_preview_limit - sum(
                            len(batch) for batch in local_preds
                        )
                        if preview_remaining > 0:
                            local_preds.append(pred_numpy[:preview_remaining])
                            local_targets.append(target_numpy[:preview_remaining])
                    else:
                        local_preds.append(pred_fp32.cpu())
                        local_targets.append(target_fp32.cpu())

            avg_val_loss = float("nan")
            if is_main and is_field_output:
                if field_nonfinite:
                    avg_val_loss = float("nan")
                else:
                    avg_val_loss = float(val_loss_sum.item() / val_samples)
                    r2, pcc, avg_mae_per_param = field_metrics.compute()
                    avg_mae = float(avg_mae_per_param.mean())
                    y_pred = np.concatenate(local_preds, axis=0)
                    y_true = np.concatenate(local_targets, axis=0)
            elif is_main:
                # Vector targets are small enough to retain for diagnostics.
                # Loss was already accumulated on-device without CPU->GPU round-trip.
                gathered_preds = torch.cat(local_preds)
                gathered_targets = torch.cat(local_targets)
                avg_val_loss = float(val_loss_sum.item() / val_samples)
                avg_mae_per_param = (
                    torch.abs((gathered_preds - gathered_targets) * phys_scale_cpu)
                    .mean(dim=0)
                    .float()
                    .numpy()
                )
                avg_mae = avg_mae_per_param.mean()

            # One scalar broadcast keeps plateau schedulers and the finite
            # check identical on every rank (no rank-local recomputation).
            avg_val_loss = broadcast_value(avg_val_loss, accelerator)
            if not math.isfinite(avg_val_loss):
                raise FloatingPointError(
                    "Validation loss is non-finite; training aborted."
                )

            # ==================== LOGGING & CHECKPOINTING ====================
            if accelerator.is_main_process:
                if not is_field_output:
                    # Scientific vector metrics; gathered tensors have already
                    # had DDP padding removed by Accelerate. Compute in float64
                    # to avoid float32 squaring overflow in r2_score.
                    y_pred = gathered_preds.float().numpy()
                    y_true = gathered_targets.float().numpy()
                    metric_pred = flatten_targets_by_channel(y_pred).astype(
                        np.float64, copy=False
                    )
                    metric_true = flatten_targets_by_channel(y_true).astype(
                        np.float64, copy=False
                    )
                    if len(metric_true) >= 2:
                        r2 = r2_score(metric_true, metric_pred)
                        pcc = calc_pearson(metric_true, metric_pred)
                    else:
                        r2 = float("nan")
                        pcc = float("nan")
                current_lr = get_lr(optimizer)

                # Update history
                epoch_end_time = time.time()
                epoch_time = epoch_end_time - epoch_start_time
                total_training_time += epoch_time

                epoch_stats = {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_r2": r2,
                    "val_pearson": pcc,
                    "val_mae_avg": avg_mae,
                    "grad_norm": avg_grad_norm,
                    "lr": current_lr,
                    "epoch_time": round(epoch_time, 2),
                    "total_time": round(total_training_time, 2),
                }
                for i, mae in enumerate(avg_mae_per_param):
                    epoch_stats[f"MAE_Phys_P{i}"] = mae

                history.append(epoch_stats)

                # Console display
                base_str = f"{epoch + 1:<4} | {avg_train_loss:<8.4f} | {avg_val_loss:<8.4f} | {r2:<6.4f} | {pcc:<6.4f} | {avg_grad_norm:<6.4f} | {current_lr:<8.2e} | {avg_mae:<8.4f}"
                param_str = " | ".join([f"{m:<8.4f}" for m in avg_mae_per_param])
                logger.info(f"{base_str} | {param_str}")

                # WandB logging (guarded so rank-0 plotting/network failures
                # never deadlock peer ranks waiting on collectives below).
                if args.wandb and WANDB_AVAILABLE:
                    try:
                        log_dict = {
                            "main/train_loss": avg_train_loss,
                            "main/val_loss": avg_val_loss,
                            "metrics/r2_score": r2,
                            "metrics/pearson_corr": pcc,
                            "metrics/mae_avg": avg_mae,
                            "system/grad_norm": avg_grad_norm,
                            "hyper/lr": current_lr,
                        }
                        for i, mae in enumerate(avg_mae_per_param):
                            log_dict[f"mae_detailed/P{i}"] = mae

                        # Periodic scatter plots (epoch+1 to match the displayed/logged
                        # 1-indexed epoch numbering used everywhere else in the loop)
                        if ((epoch + 1) % WANDB_SCATTER_INTERVAL == 0) or (
                            avg_val_loss < best_val_loss
                        ):
                            try:
                                real_true = scaler.inverse_transform(
                                    np.asarray(y_true, dtype=np.float64)
                                )
                                real_pred = scaler.inverse_transform(
                                    np.asarray(y_pred, dtype=np.float64)
                                )
                                real_true = flatten_targets_by_channel(real_true)
                                real_pred = flatten_targets_by_channel(real_pred)
                                fig = plot_scientific_scatter(real_true, real_pred)
                                try:
                                    log_dict["plots/scatter_analysis"] = wandb.Image(
                                        fig
                                    )
                                finally:
                                    plt.close(fig)
                            except Exception as plot_err:
                                logger.warning(
                                    f"⚠️  Skipping WandB scatter plot at epoch {epoch + 1}: {plot_err}"
                                )

                        accelerator.log(log_dict)
                    except Exception as wandb_err:
                        logger.warning(
                            f"⚠️  WandB logging failed at epoch {epoch + 1}: {wandb_err}"
                        )

            # Checkpoints describe the start of the next epoch, including its LR.
            # Each rank owns a separate scheduler and receives the same metric.
            if not scheduler_step_per_batch:
                if args.scheduler == "plateau":
                    scheduler.step(avg_val_loss)
                else:
                    scheduler.step()

            # ==========================================================================
            # DDP-SAFE CHECKPOINT LOGIC
            # ==========================================================================
            # Step 1: Determine if this is the best epoch (BEFORE updating best_val_loss)
            is_best_epoch = False
            if accelerator.is_main_process:
                if avg_val_loss < best_val_loss:
                    is_best_epoch = True

            # Step 2: Broadcast decision to all ranks (required for save_state)
            is_best_epoch = broadcast_early_stop(is_best_epoch, accelerator)

            # Step 3: Save checkpoint with all ranks participating
            if is_best_epoch:
                if accelerator.is_main_process:
                    best_val_loss = avg_val_loss
                    patience_ctr = 0
                _save_best_checkpoint(
                    accelerator=accelerator,
                    model=model,
                    args=args,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    in_shape=in_shape,
                    out_dim=out_dim,
                    scaler=scaler,
                    logger=logger,
                    target_shape=target_shape,
                    extra_meta=checkpoint_extra_meta,
                )
                if accelerator.is_main_process:
                    # Also save CSV atomically on best model (ensures progress is saved)
                    try:
                        _atomic_to_csv(
                            pd.DataFrame(history),
                            os.path.join(args.output_dir, "training_history.csv"),
                        )
                    except Exception as csv_err:
                        logger.warning(
                            f"⚠️  Could not update training_history.csv after best checkpoint: {csv_err}"
                        )

                    # Deferred cleanup: now that a fresh checkpoint exists,
                    # it's safe to remove the consumed interrupted checkpoint.
                    if _cleanup_interrupted_pending:
                        shutil.rmtree(interrupted_ckpt_path, ignore_errors=True)
                        _cleanup_interrupted_pending = False
                        logger.info("   🗑️  Cleaned up consumed interrupted checkpoint")
            else:
                if accelerator.is_main_process:
                    patience_ctr += 1

            # Periodic checkpoint (all ranks participate in atomic staged save)
            periodic_checkpoint_needed = (
                args.save_every > 0 and (epoch + 1) % args.save_every == 0
            )
            if periodic_checkpoint_needed:
                ckpt_name = f"epoch_{epoch + 1}_checkpoint"
                periodic_meta = {
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss,
                    "patience_ctr": patience_ctr,
                    # Model info for auto-detection during inference
                    "model_name": args.model,
                    "in_shape": in_shape,
                    "in_channels": vars(args).get("in_channels", 1),
                    "preprocessing": vars(args).get("preprocessing", {}),
                    "model_kwargs": vars(args).get("model_kwargs", {}),
                    "scheduler": args.scheduler,
                    "optimizer": args.optimizer,
                    "out_dim": out_dim,
                    "target_shape": target_shape,
                    **checkpoint_extra_meta,
                }
                _save_periodic_checkpoint(
                    accelerator=accelerator,
                    args=args,
                    ckpt_name=ckpt_name,
                    meta_payload=periodic_meta,
                    scaler=scaler,
                    logger=logger,
                )

                if accelerator.is_main_process:
                    # Deferred cleanup (same as best checkpoint path above)
                    if _cleanup_interrupted_pending:
                        shutil.rmtree(interrupted_ckpt_path, ignore_errors=True)
                        _cleanup_interrupted_pending = False
                        logger.info("   🗑️  Cleaned up consumed interrupted checkpoint")

                    # Save CSV atomically with each checkpoint
                    try:
                        _atomic_to_csv(
                            pd.DataFrame(history),
                            os.path.join(args.output_dir, "training_history.csv"),
                        )
                    except Exception as csv_err:
                        logger.warning(
                            f"⚠️  Could not update training_history.csv after {ckpt_name}: {csv_err}"
                        )

            # DDP-safe early stopping
            should_stop = (
                patience_ctr >= args.patience if accelerator.is_main_process else False
            )
            if broadcast_early_stop(should_stop, accelerator):
                if accelerator.is_main_process:
                    logger.info(
                        f"🛑 Early stopping at epoch {epoch + 1} (patience={args.patience})"
                    )
                    # Create completion flag to prevent auto-resume
                    try:
                        with open(
                            os.path.join(args.output_dir, "training_complete.flag"), "w"
                        ) as f:
                            f.write(
                                f"Training completed via early stopping at epoch {epoch + 1}\n"
                            )
                    except OSError as flag_err:
                        logger.warning(
                            f"⚠️  Could not write training_complete.flag: {flag_err}"
                        )
                break

    except KeyboardInterrupt:
        # Rank-0-only save to avoid DDP deadlock — accelerator.save_state()
        # is collective and hangs if ranks receive the signal at different times.
        if accelerator.is_main_process:
            logger.warning("Training interrupted. Saving emergency checkpoint...")
            staging_ckpt = os.path.join(
                args.output_dir, ".interrupted_checkpoint.staging"
            )
            backup_ckpt = os.path.join(args.output_dir, ".interrupted_checkpoint.prev")
            saved_handlers: list[tuple[int, Any]] = []
            if threading.current_thread() is threading.main_thread():
                for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                    sig_num = getattr(signal, sig_name, None)
                    if sig_num is not None:
                        with contextlib.suppress(OSError, ValueError):
                            saved_handlers.append(
                                (sig_num, signal.signal(sig_num, signal.SIG_IGN))
                            )
            try:
                _recover_staged_checkpoint(
                    args.output_dir,
                    "interrupted_checkpoint",
                    logger,
                    allow_pickle=allow_pickle,
                )
                shutil.rmtree(staging_ckpt, ignore_errors=True)
                shutil.rmtree(backup_ckpt, ignore_errors=True)
                os.makedirs(staging_ckpt, exist_ok=True)
                unwrapped = _unwrap_compiled_model(accelerator, model)
                _atomic_torch_save(
                    _clean_state_dict_prefixes(unwrapped.state_dict()),
                    os.path.join(staging_ckpt, "model_weights.pth"),
                )
                _atomic_torch_save(
                    optimizer.state_dict(),
                    os.path.join(staging_ckpt, "optimizer.pt"),
                )
                _atomic_torch_save(
                    scheduler.state_dict(),
                    os.path.join(staging_ckpt, "scheduler.pt"),
                )
                save_training_meta(
                    {
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "patience_ctr": patience_ctr,
                        "model_name": args.model,
                        "in_shape": in_shape,
                        "in_channels": vars(args).get("in_channels", 1),
                        "preprocessing": vars(args).get("preprocessing", {}),
                        "model_kwargs": vars(args).get("model_kwargs", {}),
                        "scheduler": args.scheduler,
                        "optimizer": args.optimizer,
                        "out_dim": out_dim,
                        "target_shape": target_shape,
                        **checkpoint_extra_meta,
                    },
                    staging_ckpt,
                )
                save_scaler(scaler, staging_ckpt)
                _publish_staged_checkpoint(
                    staging_ckpt, interrupted_ckpt_path, backup_ckpt
                )
                logger.info("   💾 Emergency checkpoint saved")
                if scheduler_step_per_batch:
                    logger.warning(
                        "OneCycle/per-batch schedules require an epoch-boundary "
                        "checkpoint for recovery. Resume an epoch_*_checkpoint "
                        "or best_checkpoint, or start with --fresh."
                    )
                else:
                    logger.warning(
                        f"Emergency recovery will replay epoch {epoch + 1}; "
                        "it is not an exact continuation."
                    )
            except BaseException as save_err:
                shutil.rmtree(staging_ckpt, ignore_errors=True)
                logger.error(f"Failed to save emergency checkpoint: {save_err}")
            finally:
                for sig_num, old_handler in saved_handlers:
                    with contextlib.suppress(OSError, ValueError):
                        signal.signal(sig_num, old_handler)
        raise

    except Exception as e:
        logger.error(f"Critical error: {e}", exc_info=True)
        raise

    else:
        # Training completed normally (reached max epochs without early stopping)
        # Create completion flag to prevent auto-resume on re-run
        if accelerator.is_main_process:
            if not os.path.exists(complete_flag_path):
                try:
                    with open(complete_flag_path, "w") as f:
                        f.write(
                            f"Training completed normally after {args.epochs} epochs\n"
                        )
                except OSError as flag_err:
                    logger.warning(
                        f"⚠️  Could not write training_complete.flag: {flag_err}"
                    )
            logger.info(f"✅ Training completed after {args.epochs} epochs")

    finally:
        if prev_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, prev_sigterm_handler)
        if prev_sigbreak_handler is not None and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, prev_sigbreak_handler)

        # Final atomic CSV write — guarded so I/O failures never mask exceptions
        # or prevent rank 0 from reaching wait_for_everyone below.
        if accelerator.is_main_process and len(history) > 0:
            try:
                _atomic_to_csv(
                    pd.DataFrame(history),
                    os.path.join(args.output_dir, "training_history.csv"),
                )
            except Exception as csv_err:
                logger.warning(f"Could not save final training_history.csv: {csv_err}")

        # Generate training curves plot (PNG + SVG)
        if accelerator.is_main_process and len(history) > 0:
            fig = None
            try:
                fig = create_training_curves(history, show_lr=True)
                for fmt in ["png", "svg"]:
                    fig.savefig(
                        os.path.join(args.output_dir, f"training_curves.{fmt}"),
                        dpi=FIGURE_DPI,
                        bbox_inches="tight",
                    )
                logger.info("✔ Saved: training_curves.png, training_curves.svg")
            except Exception as e:
                logger.warning(f"Could not generate training curves: {e}")
            finally:
                if fig is not None:
                    plt.close(fig)

    # Synchronize ranks so non-main processes do not tear down DDP while rank 0
    # finishes final CSV/curve writes. Placed outside finally so exceptions do
    # not trigger a collective barrier.
    wait_for_everyone(accelerator)


if __name__ == "__main__":
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass
    main()
