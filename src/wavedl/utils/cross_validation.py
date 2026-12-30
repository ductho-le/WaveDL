"""
WaveDL - Cross-Validation Utilities
====================================

Internal module for K-fold cross-validation. Called by train.py when --cv flag is used.

This module provides:
    - SimpleDataset: In-memory dataset for CV
    - train_fold: Single fold training function
    - run_cross_validation: Main CV orchestration

Author: Ductho Le (ductho.le@outlook.com)
Version: 1.0.0
"""

import contextlib
import gc
import json
import logging
import math
import os
import signal
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import issparse
from sklearn.model_selection import KFold, StratifiedKFold
from torch.utils.data import DataLoader

from .checkpoint_io import _atomic_json_dump
from .data import LazyDataHandle, _as_finite_float32, memmap_worker_init_fn
from .metrics import StreamingFieldMetrics
from .targets import (
    canonicalize_targets,
    create_target_scaler,
)


def _atomic_torch_save(obj: Any, path: str | Path) -> None:
    """Atomically write a PyTorch artifact using a PID-suffixed temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as file:
            torch.save(obj, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_csv_write(df: pd.DataFrame, path: str | Path) -> None:
    """Atomically write a DataFrame CSV using a PID-suffixed temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as file:
            df.to_csv(file, index=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _can_install_usr1() -> bool:
    """Return True when SIGUSR1 exists and we are on the interpreter main thread."""
    return (
        getattr(signal, "SIGUSR1", None) is not None
        and threading.current_thread() is threading.main_thread()
    )


def _extract_sparse_values(item: Any) -> tuple[np.ndarray, np.dtype, int]:
    """Extract numeric nonzero values, dtype, and nnz safely for any sparse matrix format."""
    if issparse(item):
        coo = item.tocoo()
        data = np.asarray(coo.data)
        return data, np.dtype(item.dtype), int(item.nnz)
    arr = np.asarray(item.toarray())
    return arr, np.dtype(arr.dtype), int(np.count_nonzero(arr))


def _lazy_h5_spec(X: Any) -> tuple[str, str, bool, tuple[int, ...], np.dtype] | None:
    """Return on-disk HDF5/MAT metadata when X is a lazy HDF5 or MAT v7.3 dataset."""
    import h5py

    from .data import _TransposedH5Dataset

    if isinstance(X, _TransposedH5Dataset):
        ds = X._dataset
        is_transposed = True
    elif isinstance(X, h5py.Dataset):
        ds = X
        is_transposed = False
    else:
        return None
    try:
        file_path = ds.file.filename
        ds_name = ds.name
    except Exception:
        return None
    if not file_path or not os.path.isfile(file_path):
        return None
    return file_path, ds_name, is_transposed, tuple(X.shape), np.dtype(X.dtype)


class _LazyIndexedCVDataset(torch.utils.data.Dataset):
    """Worker-safe lazy indexed dataset for on-disk HDF5 and dense MAT v7.3 CV splits."""

    def __init__(
        self,
        file_path: str,
        dataset_name: str,
        is_transposed: bool,
        raw_shape: tuple[int, ...],
        raw_dtype: np.dtype,
        indices: np.ndarray,
        y: np.ndarray,
        expected_spatial_ndim: int | None = None,
    ):
        if raw_dtype.kind not in "biuf":
            raise ValueError("CV inputs must contain only finite real values.")
        if len(indices) != len(y) or len(indices) == 0:
            raise ValueError(
                "CV inputs and targets must have equal nonzero sample counts."
            )
        ndim = len(raw_shape)
        if expected_spatial_ndim is not None:
            if ndim == expected_spatial_ndim + 1:
                self._add_channel_dim = True
                self.in_channels = 1
            elif ndim == expected_spatial_ndim + 2:
                self._add_channel_dim = False
                self.in_channels = int(raw_shape[1])
            else:
                raise ValueError(
                    f"Input shape {raw_shape} incompatible with "
                    f"expected_spatial_ndim={expected_spatial_ndim}. "
                    f"Expected ndim={expected_spatial_ndim + 1} or "
                    f"{expected_spatial_ndim + 2}, got {ndim}."
                )
        else:
            self._add_channel_dim = ndim <= 4
            self.in_channels = 1 if self._add_channel_dim else int(raw_shape[1])

        self.file_path = str(file_path)
        self.dataset_name = str(dataset_name)
        self.is_transposed = bool(is_transposed)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.y = torch.from_numpy(
            np.ascontiguousarray(_as_finite_float32(y, "CV targets"))
        )
        self._handle: LazyDataHandle | None = None

    def _ensure_handle(self) -> LazyDataHandle:
        if self._handle is None:
            import h5py

            from .data import _TransposedH5Dataset

            f = h5py.File(self.file_path, "r")
            try:
                ds = f[self.dataset_name]
                view = (
                    _TransposedH5Dataset(ds, file_handle=f)
                    if self.is_transposed
                    else ds
                )
            except Exception:
                f.close()
                raise
            self._handle = LazyDataHandle(view, None, file_handle=f)
        return self._handle

    def close(self) -> None:
        if self._handle is not None:
            with contextlib.suppress(Exception):
                self._handle.close()
            self._handle = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_handle": None}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        handle = self._ensure_handle()
        sample = handle.inputs[int(self.indices[idx])]
        arr = _as_finite_float32(sample, "CV inputs")
        if self._add_channel_dim:
            arr = arr[np.newaxis, ...]
        return torch.from_numpy(np.ascontiguousarray(arr)), self.y[idx]


# ==============================================================================
# SIMPLE DATASET
# ==============================================================================
class CVDataset(torch.utils.data.Dataset):
    """Simple in-memory dataset for cross-validation."""

    def __init__(
        self, X: np.ndarray, y: np.ndarray, expected_spatial_ndim: int | None = None
    ):
        """
        Initialize CV dataset with explicit channel dimension handling.

        Args:
            X: Input data with shape (N, *spatial_dims) or (N, C, *spatial_dims)
            y: Vector targets ``(N,T)`` or dense fields ``(N,C,H,W)``
            expected_spatial_ndim: Expected number of spatial dimensions (1, 2, or 3).
                If provided, uses explicit logic instead of heuristics.
                If None, falls back to ndim-based inference (legacy behavior).

        Channel Dimension Logic:
            - If X.ndim == expected_spatial_ndim + 1: Add channel dim (N, *spatial) -> (N, 1, *spatial)
            - If X.ndim == expected_spatial_ndim + 2: Already has channel (N, C, *spatial)
            - If expected_spatial_ndim is None: Use legacy ndim-based inference

        Sparse Sequence Behavior:
            When ``X`` is a 1-D object array of per-sample sparse matrices, samples
            are kept sparse and densified on the fly in ``__getitem__``. When all
            non-empty sparse samples have ``uint8`` dtype (even if zero-nnz entries
            carry another real numeric dtype), ``__getitem__`` intentionally emits
            compact ``torch.uint8`` tensors to reduce CPU/PCIe transfer overhead;
            ``train_fold`` casts inputs to ``torch.float32`` on device.

        Warning:
            Legacy mode (expected_spatial_ndim=None) may misinterpret multichannel
            3D data as single-channel 4D data. Always pass expected_spatial_ndim
            explicitly for 3D volumes with >1 channel.
        """
        self._sparse_X: np.ndarray | None = None
        self.X: torch.Tensor | None = None
        self._add_channel_dim = False
        is_sparse_seq = (
            isinstance(X, np.ndarray)
            and X.dtype == object
            and len(X) > 0
            and hasattr(X[0], "toarray")
        )
        if is_sparse_seq:
            if len(X) != len(y) or len(X) == 0:
                raise ValueError(
                    "CV inputs and targets must have equal nonzero sample counts."
                )
            sample_shape = tuple(X[0].shape)
            sample_ndim = len(sample_shape)
            if expected_spatial_ndim is not None:
                if sample_ndim == expected_spatial_ndim:
                    self._add_channel_dim = True
                    self.in_channels = 1
                elif sample_ndim == expected_spatial_ndim + 1:
                    self.in_channels = int(sample_shape[0])
                else:
                    raise ValueError(
                        f"Sparse sample shape {sample_shape} incompatible with "
                        f"expected_spatial_ndim={expected_spatial_ndim}."
                    )
            else:
                self._add_channel_dim = sample_ndim <= 3
                self.in_channels = 1 if self._add_channel_dim else int(sample_shape[0])

            all_compact_uint8 = True
            has_uint8 = False
            for idx, item in enumerate(X):
                if not hasattr(item, "toarray") or not hasattr(item, "shape"):
                    raise ValueError(
                        f"Sparse CV input at index {idx} is not a sparse array."
                    )
                if tuple(item.shape) != sample_shape:
                    raise ValueError(
                        f"Inconsistent sparse sample shape at index {idx}: "
                        f"expected {sample_shape}, got {tuple(item.shape)}."
                    )
                raw_vals, item_dtype, nnz = _extract_sparse_values(item)
                if item_dtype.kind not in "biuf" or raw_vals.dtype.kind not in "biuf":
                    raise ValueError("CV inputs must contain only finite real values.")
                if raw_vals.size > 0:
                    _as_finite_float32(raw_vals, "CV inputs")
                if item_dtype == np.uint8:
                    has_uint8 = True
                elif nnz > 0:
                    all_compact_uint8 = False

            self._sparse_dtype = (
                np.uint8 if (all_compact_uint8 and has_uint8) else np.float32
            )
            self._sparse_X = X
            self.X = None
            y = np.ascontiguousarray(_as_finite_float32(y, "CV targets"))
            self.y = torch.from_numpy(y)
            return

        if expected_spatial_ndim is not None:
            # Explicit mode: use expected_spatial_ndim to determine if channel exists
            if X.ndim == expected_spatial_ndim + 1:
                # Shape is (N, *spatial) - needs channel dimension
                X = np.expand_dims(X, axis=1)
            elif X.ndim == expected_spatial_ndim + 2:
                # Shape is (N, C, *spatial) - already has channel
                pass
            else:
                raise ValueError(
                    f"Input shape {X.shape} incompatible with expected_spatial_ndim={expected_spatial_ndim}. "
                    f"Expected ndim={expected_spatial_ndim + 1} or {expected_spatial_ndim + 2}, got {X.ndim}."
                )
        else:
            # Legacy mode: infer from ndim (for backwards compatibility)
            # Assumes single-channel data without explicit channel dimension
            if X.ndim == 2:  # 1D signals: (N, L) -> (N, 1, L)
                X = X[:, np.newaxis, :]
            elif X.ndim == 3:  # 2D images: (N, H, W) -> (N, 1, H, W)
                X = X[:, np.newaxis, :, :]
            elif X.ndim == 4:  # 3D volumes: (N, D, H, W) -> (N, 1, D, H, W)
                X = X[:, np.newaxis, :, :, :]
            # ndim >= 5 assumed to already have channel dimension

        if len(X) != len(y) or len(X) == 0:
            raise ValueError(
                "CV inputs and targets must have equal nonzero sample counts."
            )
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("CV inputs and targets must be finite.")

        # Use from_numpy to share memory (zero-copy) instead of torch.tensor
        # which creates a full copy. Requires contiguous C-order arrays.
        X = np.ascontiguousarray(_as_finite_float32(X, "CV inputs"))
        y = np.ascontiguousarray(_as_finite_float32(y, "CV targets"))
        self.in_channels = int(X.shape[1])
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._sparse_X is not None:
            arr = np.asarray(self._sparse_X[idx].toarray(), dtype=self._sparse_dtype)
            if self._add_channel_dim:
                arr = arr[np.newaxis, ...]
            return torch.from_numpy(np.ascontiguousarray(arr)), self.y[idx]
        assert self.X is not None
        return self.X[idx], self.y[idx]


def _take_samples(values: Any, indices: np.ndarray) -> np.ndarray:
    """Index array-like data while satisfying h5py's sorted-index contract."""

    indices = np.asarray(indices)
    if len(indices) < 2 or np.all(indices[:-1] <= indices[1:]):
        return np.asarray(values[indices])
    order = np.argsort(indices)
    sorted_values = np.asarray(values[indices[order]])
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    return sorted_values[inverse_order]


# ==============================================================================
# SINGLE FOLD TRAINING
# ==============================================================================
def train_fold(
    fold: int,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    patience: int,
    grad_clip: float,
    scaler: Any,
    logger: logging.Logger,
    precision: str = "no",
    channels_last: bool = False,
    resume_path: str | None = None,
    preempt_flag: list[bool] | None = None,
    run_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Train and evaluate a single CV fold.

    Args:
        fold: Fold index (0-based)
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: LR scheduler
        device: Torch device
        epochs: Max epochs
        patience: Early stopping patience
        scaler: Target scaler (for physical units)
        logger: Logger instance
        precision: Mixed precision mode ("no", "bf16", "fp16")

    Returns:
        Dictionary with fold results and metrics
    """
    best_val_loss = float("inf")
    best_epoch = 0
    patience_ctr = 0
    best_state = None
    history = []

    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    if use_amp and precision == "bf16" and not torch.cuda.is_bf16_supported():
        precision = "fp16"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_grad_scaler = use_amp and precision == "fp16"
    grad_scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    # Determine if scheduler steps per batch (OneCycleLR) or per epoch
    from torch.optim.lr_scheduler import OneCycleLR

    step_per_batch = isinstance(scheduler, OneCycleLR)
    # MPS does not support float64 tensors; use float32 accumulators on MPS
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    scale_flat = np.asarray(scaler.scale_, dtype=np.float64).reshape(-1)
    n_channels = len(scale_flat)

    t_fold = time.perf_counter()
    raw_model = getattr(model, "_orig_mod", model)
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (
            run_fingerprint is not None
            and ckpt.get("run_fingerprint") != run_fingerprint
        ):
            raise ValueError(
                f"Existing resume checkpoint '{resume_path}' does not match the "
                "current CV configuration/split. Pass --fresh or use a new output_dir."
            )
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if grad_scaler is not None and ckpt.get("grad_scaler") is not None:
            grad_scaler.load_state_dict(ckpt["grad_scaler"])
        if ckpt.get("torch_rng") is not None:
            torch.set_rng_state(ckpt["torch_rng"])
        if (
            ckpt.get("cuda_rng") is not None
            and device.type == "cuda"
            and torch.cuda.is_available()
            and len(ckpt["cuda_rng"]) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        if ckpt.get("numpy_rng") is not None:
            nr = ckpt["numpy_rng"]
            np.random.set_state(
                (nr[0], np.array(nr[1], dtype=np.uint32), nr[2], nr[3], nr[4])
            )
        best_val_loss = float(ckpt["best_val_loss"])
        best_epoch = int(ckpt["best_epoch"])
        patience_ctr = int(ckpt["patience_ctr"])
        best_state = ckpt["best_state"]
        history = list(ckpt["history"])
        start_epoch = int(ckpt["next_epoch"])
        logger.info(
            f"    ♻️  Fold {fold + 1} resumed from epoch {start_epoch}/{epochs} "
            f"(best_val_loss={best_val_loss:.5f}, patience={patience_ctr}/{patience})"
        )

    last_saved_epoch = start_epoch

    preempted = preempt_flag if preempt_flag is not None else [False]
    prev_usr1 = None
    usr1_sig: int | None = (
        getattr(signal, "SIGUSR1", None)
        if preempt_flag is None and _can_install_usr1()
        else None
    )
    if usr1_sig is not None:

        def _on_usr1(_signum, _frame):
            preempted[0] = True

        prev_usr1 = signal.signal(usr1_sig, _on_usr1)

    def _save_resume(next_ep: int) -> None:
        nonlocal last_saved_epoch
        if not resume_path:
            return
        resume_dir = os.path.dirname(resume_path)
        if resume_dir:
            os.makedirs(resume_dir, exist_ok=True)
        np_state = np.random.get_state(legacy=True)
        assert isinstance(np_state, tuple)
        np_state_safe = [
            str(np_state[0]),
            [int(v) for v in np_state[1].tolist()],
            int(np_state[2]),
            int(np_state[3]),
            float(np_state[4]),
        ]
        _atomic_torch_save(
            {
                "next_epoch": next_ep,
                "run_fingerprint": run_fingerprint,
                "model": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()
                if hasattr(scheduler, "state_dict")
                else None,
                "grad_scaler": grad_scaler.state_dict()
                if grad_scaler is not None
                else None,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    [s.cpu() for s in torch.cuda.get_rng_state_all()]
                    if device.type == "cuda" and torch.cuda.is_available()
                    else None
                ),
                "numpy_rng": np_state_safe,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "patience_ctr": patience_ctr,
                "best_state": best_state,
                "history": history,
            },
            resume_path,
        )
        last_saved_epoch = next_ep

    try:
        if preempted[0]:
            _save_resume(start_epoch)
            logger.info(
                f"    ⏸️  Fold {fold + 1} checkpointed before epoch {start_epoch + 1} on SIGUSR1; exiting cleanly."
            )
            return {
                "fold": fold + 1,
                "_interrupted": True,
                "epochs_trained": start_epoch,
            }
        for epoch in range(start_epoch, epochs):
            t_ep = time.perf_counter()
            # Training
            model.train()
            train_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
            train_samples = 0

            for x, y in train_loader:
                if preempted[0] and resume_path and os.path.exists(resume_path):
                    logger.info(
                        f"    ⏸️  Fold {fold + 1} interrupted mid-epoch {epoch + 1} on SIGUSR1; "
                        f"preserving clean epoch-{last_saved_epoch} resume_state.pt."
                    )
                    return {
                        "fold": fold + 1,
                        "_interrupted": True,
                        "epochs_trained": last_saved_epoch,
                    }
                if channels_last and x.ndim == 4:
                    x = x.to(
                        device,
                        dtype=torch.float32,
                        memory_format=torch.channels_last,
                        non_blocking=True,
                    )
                else:
                    x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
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

                if grad_scaler is not None:
                    grad_scaler.scale(loss).backward()
                    if grad_clip > 0:
                        grad_scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    old_scale = grad_scaler.get_scale() if step_per_batch else 0.0
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    step_skipped = (
                        step_per_batch and grad_scaler.get_scale() < old_scale
                    )
                else:
                    loss.backward()
                    if grad_clip > 0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), grad_clip
                        )
                        grads_finite = bool(torch.isfinite(grad_norm).item())
                    else:
                        grads = [
                            p.grad for p in model.parameters() if p.grad is not None
                        ]
                        grads_finite = (
                            bool(
                                torch.stack(
                                    [torch.isfinite(g).all().to(device) for g in grads]
                                )
                                .all()
                                .item()
                            )
                            if grads
                            else True
                        )
                    if grads_finite:
                        optimizer.step()
                        step_skipped = False
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        step_skipped = True
                        logger.warning(
                            f"    ⚠️  Fold {fold + 1} Epoch {epoch + 1}: "
                            "Skipping optimizer step due to non-finite gradients."
                        )

                # Per-batch LR scheduling (OneCycleLR)
                if step_per_batch and not step_skipped:
                    scheduler.step()

                train_loss_sum += loss.detach().to(acc_dtype) * x.size(0)
                train_samples += x.size(0)

            if not torch.isfinite(train_loss_sum):
                raise FloatingPointError(
                    "Cross-validation training loss is non-finite."
                )
            avg_train_loss = float(train_loss_sum.item()) / train_samples

            # Validation
            model.eval()
            val_loss_sum = torch.zeros((), device=device, dtype=acc_dtype)
            val_abs_err_sum = torch.zeros(n_channels, device=device, dtype=acc_dtype)
            val_samples = 0
            val_elems_per_channel = 0

            with torch.inference_mode():
                for x, y in val_loader:
                    if preempted[0] and resume_path and os.path.exists(resume_path):
                        logger.info(
                            f"    ⏸️  Fold {fold + 1} interrupted mid-val epoch {epoch + 1} on SIGUSR1; "
                            f"preserving clean epoch-{last_saved_epoch} resume_state.pt."
                        )
                        return {
                            "fold": fold + 1,
                            "_interrupted": True,
                            "epochs_trained": last_saved_epoch,
                        }
                    if channels_last and x.ndim == 4:
                        x = x.to(
                            device,
                            dtype=torch.float32,
                            memory_format=torch.channels_last,
                            non_blocking=True,
                        )
                    else:
                        x = x.to(device, dtype=torch.float32, non_blocking=True)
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
                        pred_fp32 = pred.float()
                        y_fp32 = y.float()
                        loss = criterion(pred_fp32, y_fp32)

                    val_loss_sum += loss.detach().to(acc_dtype) * x.size(0)
                    reduce_axes = (0, *range(2, pred_fp32.ndim))
                    val_abs_err_sum += (
                        (pred_fp32 - y_fp32).abs().to(acc_dtype).sum(dim=reduce_axes)
                    )
                    val_samples += x.size(0)
                    spatial_elems = (
                        math.prod(pred_fp32.shape[2:]) if pred_fp32.ndim > 2 else 1
                    )
                    val_elems_per_channel += x.size(0) * spatial_elems

            if (
                not torch.isfinite(val_loss_sum)
                or not torch.isfinite(val_abs_err_sum).all()
            ):
                raise FloatingPointError(
                    "Cross-validation validation loss is non-finite."
                )
            avg_val_loss = float(val_loss_sum.item()) / val_samples
            epoch_mae_phys = (
                val_abs_err_sum.detach().cpu().numpy().astype(np.float64)
                / val_elems_per_channel
            ) * scale_flat
            avg_val_mae = float(np.mean(epoch_mae_phys))

            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "mae": avg_val_mae,
                }
            )

            if epoch == 0 or (epoch + 1) % 25 == 0:
                logger.info(
                    f"    Fold {fold + 1} Epoch {epoch + 1}/{epochs} | "
                    f"train={avg_train_loss:.4f} val={avg_val_loss:.4f} "
                    f"mae={avg_val_mae:.4f} ({time.perf_counter() - t_fold:.1f}s)"
                )

            # LR scheduling (epoch-based only, not for per-batch schedulers)
            if not step_per_batch and hasattr(scheduler, "step"):
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(avg_val_loss)
                else:
                    scheduler.step()

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch + 1
                patience_ctr = 0
                best_state = {
                    k: v.cpu().clone() for k, v in raw_model.state_dict().items()
                }
            else:
                patience_ctr += 1

            if patience_ctr >= patience:
                logger.info(f"    Fold {fold + 1}: Early stopping at epoch {epoch + 1}")
                break

            if preempted[0]:
                _save_resume(epoch + 1)
                logger.info(
                    f"    ⏸️  Fold {fold + 1} checkpointed at epoch {epoch + 1} on SIGUSR1; exiting cleanly."
                )
                return {
                    "fold": fold + 1,
                    "_interrupted": True,
                    "epochs_trained": epoch + 1,
                }

            if resume_path and (
                (epoch + 1) % 5 == 0 or (time.perf_counter() - t_ep) >= 10.0
            ):
                _save_resume(epoch + 1)
    finally:
        if prev_usr1 is not None and usr1_sig is not None:
            signal.signal(usr1_sig, prev_usr1)

    # Restore best model and compute final metrics via single streaming pass
    if best_state:
        raw_model.load_state_dict(best_state)

    model.eval()
    scale_flat = np.asarray(scaler.scale_, dtype=np.float64).reshape(-1)
    mean_flat = np.asarray(scaler.mean_, dtype=np.float64).reshape(-1)
    norm_tracker = StreamingFieldMetrics(len(scale_flat), np.ones_like(scale_flat))
    sum_sq_phys = np.zeros(len(scale_flat), dtype=np.float64)
    sum_ape_phys = np.zeros(len(scale_flat), dtype=np.float64)
    cnt_ape_phys = np.zeros(len(scale_flat), dtype=np.float64)
    n_elems_phys = 0

    with torch.inference_mode():
        for x, y in val_loader:
            if channels_last and x.ndim == 4:
                x = x.to(
                    device,
                    dtype=torch.float32,
                    memory_format=torch.channels_last,
                    non_blocking=True,
                )
            else:
                x = x.to(device, dtype=torch.float32, non_blocking=True)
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
            y_np = y.detach().float().cpu().numpy()
            p_np = pred.detach().float().cpu().numpy()
            norm_tracker.update(y_np, p_np)
            y_ch = (
                np.moveaxis(y_np, 1, -1).reshape(-1, len(scale_flat))
                if y_np.ndim > 2
                else y_np.reshape(-1, len(scale_flat))
            )
            p_ch = (
                np.moveaxis(p_np, 1, -1).reshape(-1, len(scale_flat))
                if p_np.ndim > 2
                else p_np.reshape(-1, len(scale_flat))
            )
            y_phys = y_ch.astype(np.float64) * scale_flat + mean_flat
            p_phys = p_ch.astype(np.float64) * scale_flat + mean_flat
            diff_phys = p_phys - y_phys
            sum_sq_phys += np.square(diff_phys).sum(axis=0)
            n_elems_phys += len(y_phys)
            nz = np.abs(y_phys) > 1e-8
            sum_ape_phys += np.where(
                nz, np.abs(diff_phys) / np.where(nz, np.abs(y_phys), 1.0), 0.0
            ).sum(axis=0)
            cnt_ape_phys += nz.sum(axis=0)

    r2_mean, _pcc, mae_norm_channels = norm_tracker.compute()
    r2_per_channel, _ = norm_tracker.per_channel()
    mae_phys_channels = mae_norm_channels * scale_flat
    rmse_phys_channels = np.sqrt(sum_sq_phys / max(n_elems_phys, 1))
    mape_phys_channels = np.where(
        cnt_ape_phys > 0, 100.0 * sum_ape_phys / np.maximum(cnt_ape_phys, 1.0), np.nan
    )

    results = {
        "fold": fold + 1,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "r2": r2_mean,
        "mae_normalized": float(np.mean(mae_norm_channels)),
        "mae_physical": float(np.mean(mae_phys_channels)),
        "rmse": float(np.mean(rmse_phys_channels)),
        "mape": float(np.nanmean(mape_phys_channels))
        if np.any(np.isfinite(mape_phys_channels))
        else float("nan"),
        "epochs_trained": len(history),
        "history": history,
    }

    # Per-target metrics (guard for tiny folds)
    for i in range(len(scale_flat)):
        results[f"r2_target_{i}"] = float(r2_per_channel[i])
        results[f"mae_target_{i}"] = float(mae_phys_channels[i])
        results[f"rmse_target_{i}"] = float(rmse_phys_channels[i])
        results[f"mape_target_{i}"] = float(mape_phys_channels[i])

    return results


# ==============================================================================
# MAIN CV ORCHESTRATION
# ==============================================================================
def run_cross_validation(
    # Data
    X: np.ndarray,
    y: np.ndarray,
    # Model
    model_name: str,
    in_shape: tuple[int, ...],
    out_size: int,
    # CV settings
    folds: int = 5,
    stratify: bool = False,
    stratify_bins: int = 10,
    # Training settings
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 100,
    patience: int = 20,
    weight_decay: float = 1e-4,
    # Components
    loss_name: str = "mse",
    optimizer_name: str = "adamw",
    scheduler_name: str = "plateau",
    # Scheduler config
    scheduler_patience: int = 10,
    scheduler_factor: float | None = None,
    min_lr: float = 1e-6,
    # Optimizer config
    betas: tuple[float, float] = (0.9, 0.999),
    momentum: float = 0.9,
    # Output
    output_dir: str = "./cv_results",
    workers: int = 4,
    seed: int = 2025,
    grad_clip: float = 1.0,
    logger: logging.Logger | None = None,
    out_shape: tuple[int, ...] | None = None,
    loss_weights: list[float] | None = None,
    huber_delta: float = 1.0,
    pretrained: bool = False,
    nesterov: bool = False,
    step_size: int = 30,
    milestones: list[int] | None = None,
    warmup_epochs: int = 5,
    precision: str = "no",
    compile_model: bool = False,
    *,
    model_kwargs: dict[str, Any] | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    """
    Run K-fold cross-validation.

    Args:
        X: Input data
        y: Target data
        model_name: Model architecture name
        model_kwargs: Optional model-specific architecture overrides
        in_shape: Input shape (excluding batch and channel)
        out_size: Number of vector targets or dense field channels
        out_shape: Canonical per-sample target shape, e.g. ``(C,H,W)``
        folds: Number of CV folds
        stratify: Use stratified splitting
        stratify_bins: Number of bins for stratification
        batch_size: Batch size
        lr: Learning rate
        epochs: Max epochs per fold
        patience: Early stopping patience
        weight_decay: Weight decay
        loss_name: Loss function name
        loss_weights: Per-target or per-field-channel weights for weighted MSE
        huber_delta: Transition threshold for Huber loss
        pretrained: Whether to initialize pretrained model weights
        optimizer_name: Optimizer name
        scheduler_name: Scheduler name
        output_dir: Output directory
        workers: DataLoader workers
        seed: Random seed
        logger: Logger instance

    Returns:
        Summary dictionary with aggregated results
    """
    # Setup
    if epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("epochs, patience, and batch_size must be positive.")
    if len(X) != len(y):
        raise ValueError("CV inputs and targets must have equal sample counts.")
    os.makedirs(output_dir, exist_ok=True)
    y = canonicalize_targets(y)
    inferred_out_shape = tuple(y.shape[1:])
    if out_shape is None:
        out_shape = inferred_out_shape
    else:
        out_shape = tuple(out_shape)
        if out_shape != inferred_out_shape:
            raise ValueError(
                f"out_shape={out_shape} does not match targets {inferred_out_shape}."
            )
    if out_size != out_shape[0]:
        raise ValueError(
            f"out_size={out_size} does not match target channels {out_shape[0]}."
        )

    if folds < 2:
        raise ValueError(
            f"Cross-validation requires at least 2 folds, got {folds}. "
            f"Use standard training (without --cv) for single-split training."
        )

    if logger is None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        logger = logging.getLogger("CV-Trainer")

    # Set seeds for reproducibility
    # Note: sklearn KFold uses random_state parameter directly, not global numpy RNG
    rng = np.random.default_rng(seed)  # Local RNG for any numpy operations
    _ = rng  # Silence unused variable warning (available for future use)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Auto-detect optimal DataLoader workers if not specified (matches train.py behavior)
    if workers < 0:
        cpu_count = os.cpu_count() or 4
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        # Heuristic: 4-16 workers per GPU, bounded by available CPU cores
        workers = min(16, max(2, (cpu_count - 2) // max(1, num_gpus)))
        try:
            from multiprocessing.shared_memory import SharedMemory

            shm = SharedMemory(create=True, size=1024)
            shm.close()
            shm.unlink()
        except Exception:
            logger.warning(
                "⚠️  POSIX shared memory (/dev/shm) unavailable; falling back to workers=0."
            )
            workers = 0
        else:
            logger.info(
                f"⚙️  Auto-detected workers: {workers} (CPUs: {cpu_count}, GPUs: {num_gpus})"
            )

    logger.info(f"🚀 K-Fold Cross-Validation ({folds} folds)")
    logger.info(f"   Model: {model_name} | Device: {device}")
    logger.info(
        f"   Loss: {loss_name} | Optimizer: {optimizer_name} | Scheduler: {scheduler_name}"
    )
    logger.info(f"   Data shape: X={X.shape}, y={y.shape}")

    # Setup cross-validation
    if stratify and len(out_shape) > 1:
        raise ValueError(
            "Stratified cross-validation is not defined for dense fields. "
            "Disable --cv_stratify or provide specimen/model-level groups."
        )
    if stratify:
        if y.ndim > 1 and y.shape[1] > 1:
            logger.warning(
                "⚠️  Stratification bins on the first target only (y[:, 0]); "
                "other targets may be imbalanced across folds."
            )
        try:
            # Bin targets for stratification (regression)
            y_binned = np.digitize(
                y[:, 0], np.percentile(y[:, 0], np.linspace(0, 100, stratify_bins + 1))
            )
            y_binned = np.clip(y_binned, 1, stratify_bins)
            kfold = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            splits = list(kfold.split(X, y_binned))
        except ValueError:
            logger.warning(
                "⚠️  StratifiedKFold failed (too few samples per bin). "
                "Falling back to standard KFold."
            )
            standard_kfold = KFold(n_splits=folds, shuffle=True, random_state=seed)
            splits = list(standard_kfold.split(X))
    else:
        standard_kfold = KFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(standard_kfold.split(X))

    # Import factories
    from wavedl.models import build_model, get_model
    from wavedl.models.registry import validate_model_kwargs
    from wavedl.utils import get_loss, get_optimizer, get_scheduler

    model_kwargs = validate_model_kwargs(model_name, model_kwargs)

    # Run folds (supports resumable fold_results.json and single-fold WAVEDL_CV_FOLD=1..K)
    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, (float, np.floating)):
            val = float(obj)
            return val if np.isfinite(val) else None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        return obj

    def _float_array(values: list[Any]) -> np.ndarray:
        return np.array(
            [np.nan if v is None else float(v) for v in values], dtype=np.float64
        )

    def _nanmean_safe(arr: np.ndarray) -> float:
        return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")

    def _nanstd_safe(arr: np.ndarray) -> float:
        return float(np.nanstd(arr)) if np.any(np.isfinite(arr)) else float("nan")

    target_fold_env = os.environ.get("WAVEDL_CV_FOLD", "").strip()
    target_fold: int | None = None
    if target_fold_env:
        try:
            target_fold = int(target_fold_env)
        except ValueError as exc:
            raise ValueError(
                f"WAVEDL_CV_FOLD must be an integer in 1..{folds}, got {target_fold_env!r}."
            ) from exc
        if not (1 <= target_fold <= folds):
            raise ValueError(
                f"WAVEDL_CV_FOLD must be in 1..{folds}, got {target_fold}."
            )

    sched_key = scheduler_name.lower().replace("-", "_")
    effective_scheduler_factor = (
        (0.95 if sched_key == "exponential" else 0.5)
        if scheduler_factor is None
        else float(scheduler_factor)
    )
    effective_milestones = (
        [int(m) for m in milestones]
        if milestones is not None
        else (
            sorted({max(1, int(epochs * fraction)) for fraction in (0.3, 0.6, 0.9)})
            if sched_key == "multistep"
            else None
        )
    )
    run_fingerprint = _json_safe(
        {
            "model_name": model_name,
            "model_kwargs": model_kwargs,
            "in_shape": list(in_shape),
            "out_shape": list(out_shape),
            "out_size": int(out_size),
            "n_samples": len(y),
            "folds": int(folds),
            "stratify": bool(stratify),
            "stratify_bins": int(stratify_bins) if stratify else None,
            "seed": int(seed),
            "loss_name": loss_name,
            "loss_weights": list(loss_weights) if loss_weights is not None else None,
            "huber_delta": float(huber_delta),
            "pretrained": bool(pretrained),
            "epochs": int(epochs),
            "patience": int(patience),
            "grad_clip": float(grad_clip),
            "precision": str(precision),
            "weight_decay": float(weight_decay),
            "optimizer_name": optimizer_name,
            "betas": [float(b) for b in betas],
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "scheduler_name": scheduler_name,
            "scheduler_patience": int(scheduler_patience),
            "scheduler_factor": float(effective_scheduler_factor),
            "min_lr": float(min_lr),
            "step_size": int(step_size),
            "milestones": effective_milestones,
            "warmup_epochs": int(warmup_epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
        }
    )

    if fresh and target_fold is None:
        for stale_summary in (
            os.path.join(output_dir, "cv_summary.json"),
            os.path.join(output_dir, "cv_results.csv"),
        ):
            with contextlib.suppress(OSError):
                os.remove(stale_summary)

    use_channels_last = device.type == "cuda" and len(in_shape) == 2
    lazy_spec = _lazy_h5_spec(X)
    fold_results: list[dict[str, Any]] = []

    preempt_flag = [False]
    prev_cv_usr1 = None
    cv_usr1_sig: int | None = (
        getattr(signal, "SIGUSR1", None) if _can_install_usr1() else None
    )
    if cv_usr1_sig is not None:

        def _on_cv_usr1(_signum, _frame):
            preempt_flag[0] = True

        prev_cv_usr1 = signal.signal(cv_usr1_sig, _on_cv_usr1)

    try:
        for fold, (train_idx, val_idx) in enumerate(splits):
            # Guard target_fold BEFORE touching peer fold directories to avoid
            # cross-fold read races when parallel WAVEDL_CV_FOLD jobs run.
            if target_fold is not None and (fold + 1) != target_fold:
                continue

            fold_dir = os.path.join(output_dir, f"fold_{fold + 1}")
            fold_res_path = os.path.join(fold_dir, "fold_results.json")
            fold_ckpt_path = os.path.join(fold_dir, "model.pth")
            resume_path = os.path.join(fold_dir, "resume_state.pt")

            if fresh:
                for stale_fold_file in (
                    fold_res_path,
                    fold_ckpt_path,
                    resume_path,
                    os.path.join(fold_dir, "history.csv"),
                ):
                    with contextlib.suppress(OSError):
                        os.remove(stale_fold_file)
            elif os.path.exists(fold_res_path) and os.path.exists(fold_ckpt_path):
                with open(fold_res_path, encoding="utf-8") as f:
                    cached_res = json.load(f)
                if cached_res.get("_run_fingerprint") != run_fingerprint:
                    raise ValueError(
                        f"Existing completed fold '{fold_res_path}' does not match "
                        "the current CV configuration/split. Pass --fresh or use a "
                        "separate output_dir."
                    )
                logger.info(
                    f"⏭️  Fold {fold + 1}/{folds} already completed "
                    f"(R²={cached_res.get('r2')}); skipping."
                )
                fold_results.append(
                    {k: v for k, v in cached_res.items() if k != "_run_fingerprint"}
                )
                continue

            if preempt_flag[0]:
                logger.info(
                    f"⏸️  SIGUSR1 received before Fold {fold + 1}; exiting cleanly for requeue."
                )
                return {
                    "folds": folds,
                    "completed_folds": len(fold_results),
                    "fold_results": fold_results,
                    "_interrupted": True,
                    "interrupted_fold": fold + 1,
                }

            # Seed deterministically per fold so sequential and WAVEDL_CV_FOLD runs match.
            fold_seed = seed + fold
            torch.manual_seed(fold_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(fold_seed)

            logger.info(f"\n{'=' * 60}")
            logger.info(f"📊 Fold {fold + 1}/{folds}")
            logger.info(
                f"   Train: {len(train_idx)} samples, Val: {len(val_idx)} samples"
            )

            # Fit scaler on training fold only
            y_train, y_val = y[train_idx], y[val_idx]
            scaler = create_target_scaler(y_train)
            y_train_scaled = scaler.transform(y_train)
            y_val_scaled = scaler.transform(y_val)

            # Create datasets and loaders with explicit spatial dimensionality
            spatial_ndim = len(in_shape)
            train_ds: CVDataset | _LazyIndexedCVDataset
            val_ds: CVDataset | _LazyIndexedCVDataset
            if lazy_spec is not None:
                file_path, ds_name, is_transposed, raw_shape, raw_dtype = lazy_spec
                train_ds = _LazyIndexedCVDataset(
                    file_path,
                    ds_name,
                    is_transposed,
                    raw_shape,
                    raw_dtype,
                    train_idx,
                    y_train_scaled.astype(np.float32),
                    expected_spatial_ndim=spatial_ndim,
                )
                val_ds = _LazyIndexedCVDataset(
                    file_path,
                    ds_name,
                    is_transposed,
                    raw_shape,
                    raw_dtype,
                    val_idx,
                    y_val_scaled.astype(np.float32),
                    expected_spatial_ndim=spatial_ndim,
                )
                del y_train, y_val, y_train_scaled, y_val_scaled
            else:
                X_train = _take_samples(X, train_idx)
                X_val = _take_samples(X, val_idx)
                train_ds = CVDataset(
                    X_train,
                    y_train_scaled.astype(np.float32),
                    expected_spatial_ndim=spatial_ndim,
                )
                val_ds = CVDataset(
                    X_val,
                    y_val_scaled.astype(np.float32),
                    expected_spatial_ndim=spatial_ndim,
                )
                del X_train, X_val, y_train, y_val, y_train_scaled, y_val_scaled

            drop_last = len(train_ds) > batch_size and len(train_ds) % batch_size == 1
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=drop_last,
                num_workers=workers,
                pin_memory=device.type == "cuda",
                persistent_workers=workers > 0,
                worker_init_fn=memmap_worker_init_fn if workers > 0 else None,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                pin_memory=device.type == "cuda",
                persistent_workers=workers > 0,
                worker_init_fn=memmap_worker_init_fn if workers > 0 else None,
            )

            model: Any = None
            exec_model: Any = None
            optimizer = None
            scheduler = None
            criterion = None
            try:
                # Build model
                from wavedl.utils.preprocessing import validate_input_channels

                in_channels = int(train_ds.in_channels)
                model_class = get_model(model_name)
                validate_input_channels(model_class, in_channels, model_name)
                if len(out_shape) > 1 and not getattr(
                    model_class, "supports_spatial_output", False
                ):
                    raise ValueError(
                        f"Model '{model_name}' cannot produce dense output {out_shape}. "
                        "Use unet_field or another spatial-output model."
                    )
                if len(out_shape) == 1 and getattr(
                    model_class, "requires_spatial_output", False
                ):
                    raise ValueError(
                        f"Model '{model_name}' requires dense field targets, got {out_shape}."
                    )
                build_kwargs = dict(model_kwargs)
                if len(out_shape) > 1:
                    build_kwargs["out_shape"] = out_shape
                if in_channels > 1:
                    build_kwargs["in_channels"] = in_channels
                model = build_model(
                    model_name,
                    in_shape=in_shape,
                    out_size=out_size,
                    pretrained=pretrained,
                    **build_kwargs,
                )
                if use_channels_last:
                    model = model.to(device, memory_format=torch.channels_last)
                else:
                    model = model.to(device)
                exec_model = model
                if (
                    compile_model
                    and device.type == "cuda"
                    and hasattr(torch, "compile")
                ):
                    try:
                        exec_model = torch.compile(model)
                    except Exception as exc:
                        logger.warning(
                            f"⚠️  torch.compile unavailable for {model_name}: {exc}"
                        )
                        exec_model = model

                # Setup training components
                criterion = get_loss(
                    loss_name, weights=loss_weights, delta=huber_delta
                ).to(device)
                optimizer = get_optimizer(
                    optimizer_name,
                    model.get_optimizer_groups(lr, weight_decay),
                    lr=lr,
                    weight_decay=weight_decay,
                    betas=betas,
                    momentum=momentum,
                    nesterov=nesterov,
                )
                scheduler = get_scheduler(
                    scheduler_name,
                    optimizer,
                    epochs=epochs,
                    steps_per_epoch=(
                        len(train_loader) if sched_key == "onecycle" else None
                    ),
                    patience=scheduler_patience,
                    factor=effective_scheduler_factor,
                    min_lr=min_lr,
                    gamma=effective_scheduler_factor,
                    step_size=step_size,
                    milestones=milestones,
                    warmup_epochs=warmup_epochs,
                )

                # Train fold
                results = train_fold(
                    fold=fold,
                    model=exec_model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    epochs=epochs,
                    patience=patience,
                    grad_clip=grad_clip,
                    scaler=scaler,
                    logger=logger,
                    precision=precision,
                    channels_last=use_channels_last,
                    resume_path=resume_path,
                    preempt_flag=preempt_flag,
                    run_fingerprint=run_fingerprint,
                )
                if results.get("_interrupted"):
                    logger.info(
                        f"⏸️  Fold {fold + 1} interrupted gracefully; resume_state.pt preserved."
                    )
                    return {
                        "folds": folds,
                        "completed_folds": len(fold_results),
                        "fold_results": fold_results,
                        "_interrupted": True,
                        "interrupted_fold": fold + 1,
                        "epochs_trained": results.get("epochs_trained", 0),
                    }

                fold_results.append(results)

                logger.info(
                    f"    Fold {fold + 1} Results: R²={results['r2']:.4f}, MAE={results['mae_physical']:.4f}"
                )

                # Save fold artifacts atomically, writing fold_results.json LAST
                # as the completion sentinel after model/scaler/meta/history/cleanup.
                from .checkpoint_io import save_scaler, save_training_meta

                os.makedirs(fold_dir, exist_ok=True)
                _atomic_torch_save(model.state_dict(), fold_ckpt_path)
                save_scaler(scaler, fold_dir)
                save_training_meta(
                    {
                        "epoch": results.get("best_epoch") or results["epochs_trained"],
                        "best_val_loss": results["best_val_loss"],
                        "model_name": model_name,
                        "model_kwargs": model_kwargs,
                        "in_shape": in_shape,
                        "in_channels": in_channels,
                        "out_dim": out_size,
                        "target_shape": out_shape,
                        "cv_fold": fold + 1,
                    },
                    fold_dir,
                )
                if results.get("history"):
                    _atomic_csv_write(
                        pd.DataFrame(results["history"]),
                        os.path.join(fold_dir, "history.csv"),
                    )
                with contextlib.suppress(FileNotFoundError):
                    os.remove(resume_path)
                fold_res_payload = _json_safe(
                    {
                        **{k: v for k, v in results.items() if k != "history"},
                        "_run_fingerprint": run_fingerprint,
                    }
                )
                _atomic_json_dump(fold_res_payload, fold_res_path)
            finally:
                # Explicit cleanup (including persistent DataLoader workers & HDF5 handles)
                if hasattr(train_ds, "close"):
                    train_ds.close()
                if hasattr(val_ds, "close"):
                    val_ds.close()
                del exec_model, model, optimizer, scheduler, criterion
                del train_ds, val_ds, train_loader, val_loader
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()
    finally:
        if prev_cv_usr1 is not None and cv_usr1_sig is not None:
            signal.signal(cv_usr1_sig, prev_cv_usr1)

    # In parallel single-fold mode (WAVEDL_CV_FOLD), reload any peer folds finished concurrently
    if target_fold is not None:
        all_done = []
        for f_idx in range(folds):
            f_dir = os.path.join(output_dir, f"fold_{f_idx + 1}")
            res_p = os.path.join(f_dir, "fold_results.json")
            ckpt_p = os.path.join(f_dir, "model.pth")
            if os.path.exists(res_p) and os.path.exists(ckpt_p):
                try:
                    with open(res_p, encoding="utf-8") as f:
                        peer = json.load(f)
                except (OSError, json.JSONDecodeError) as exc:
                    if (f_idx + 1) == target_fold:
                        raise
                    logger.warning(
                        f"⚠️  Skipping unreadable peer fold '{res_p}' "
                        f"(concurrent write or incomplete file): {exc}"
                    )
                    continue
                if (
                    not isinstance(peer, dict)
                    or peer.get("_run_fingerprint") != run_fingerprint
                ):
                    if fresh and (f_idx + 1) != target_fold:
                        logger.info(
                            f"⏳ Skipping stale peer fold '{res_p}' under --fresh "
                            "(awaiting updated peer result)."
                        )
                        continue
                    raise ValueError(
                        f"Peer fold '{res_p}' does not match the current CV "
                        "configuration/split. Pass --fresh or use a separate output_dir."
                    )
                all_done.append(
                    {k: v for k, v in peer.items() if k != "_run_fingerprint"}
                )
        if len(all_done) < folds:
            logger.info(
                f"✅ Fold {target_fold}/{folds} saved ({len(all_done)}/{folds} folds ready); skipping summary until all folds finish."
            )
            return {
                "folds": folds,
                "completed_folds": len(all_done),
                "fold_results": all_done,
            }
        fold_results = all_done

    # ==============================================================================
    # AGGREGATE RESULTS
    # ==============================================================================
    logger.info(f"\n{'=' * 60}")
    logger.info("📈 Cross-Validation Summary")
    logger.info("=" * 60)

    r2_scores = _float_array([r["r2"] for r in fold_results])
    mae_scores = _float_array([r["mae_physical"] for r in fold_results])
    rmse_scores = _float_array([r["rmse"] for r in fold_results])
    mape_scores = _float_array([r["mape"] for r in fold_results])
    val_losses = _float_array([r["best_val_loss"] for r in fold_results])

    summary = {
        "config": {
            "model": model_name,
            "target_shape": out_shape,
            "folds": folds,
            "stratify": stratify,
            "stratify_bins": stratify_bins,
            "batch_size": batch_size,
            "lr": lr,
            "epochs": epochs,
            "patience": patience,
            "loss": loss_name,
            "loss_weights": loss_weights,
            "huber_delta": huber_delta,
            "pretrained": pretrained,
            "optimizer": optimizer_name,
            "scheduler": scheduler_name,
        },
        "timestamp": datetime.now().isoformat(),
        "folds": folds,
        "r2_mean": _nanmean_safe(r2_scores),
        "r2_std": _nanstd_safe(r2_scores),
        "mae_mean": _nanmean_safe(mae_scores),
        "mae_std": _nanstd_safe(mae_scores),
        "rmse_mean": _nanmean_safe(rmse_scores),
        "rmse_std": _nanstd_safe(rmse_scores),
        "mape_mean": _nanmean_safe(mape_scores),
        "mape_std": _nanstd_safe(mape_scores),
        "val_loss_mean": _nanmean_safe(val_losses),
        "val_loss_std": _nanstd_safe(val_losses),
        "fold_results": fold_results,
    }

    logger.info(f"   R² Score:    {summary['r2_mean']:.4f} ± {summary['r2_std']:.4f}")
    logger.info(f"   MAE (phys):  {summary['mae_mean']:.4f} ± {summary['mae_std']:.4f}")
    logger.info(
        f"   Val Loss:    {summary['val_loss_mean']:.6f} ± {summary['val_loss_std']:.6f}"
    )

    # Per-target summary
    for i in range(out_size):
        r2_target = _float_array(
            [r.get(f"r2_target_{i}", np.nan) for r in fold_results]
        )
        mae_target = _float_array(
            [r.get(f"mae_target_{i}", np.nan) for r in fold_results]
        )
        logger.info(
            f"   Target {i}: R²={_nanmean_safe(r2_target):.4f}±{_nanstd_safe(r2_target):.4f}, "
            f"MAE={_nanmean_safe(mae_target):.4f}±{_nanstd_safe(mae_target):.4f}"
        )

    # Save summary atomically (without bulky history to keep JSON small)
    summary_save = _json_safe(
        {
            **summary,
            "fold_results": [
                {k: v for k, v in r.items() if k not in ("history", "_run_fingerprint")}
                for r in fold_results
            ],
        }
    )
    _atomic_json_dump(summary_save, os.path.join(output_dir, "cv_summary.json"))

    # Save detailed results atomically as CSV
    results_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k not in ("history", "_run_fingerprint")}
            for r in fold_results
        ]
    )
    _atomic_csv_write(results_df, os.path.join(output_dir, "cv_results.csv"))

    logger.info(f"\n✅ Results saved to: {output_dir}")

    return summary
