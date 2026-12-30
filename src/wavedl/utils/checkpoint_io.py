"""Safe JSON serialization for WaveDL checkpoint metadata and target scalers.

New v2.0+ checkpoints persist ``training_meta.json`` and ``scaler.json`` so
inference, ONNX export, and checkpoint metadata inspection avoid ``pickle``
deserialization entirely. Legacy v1.x ``training_meta.pkl`` and ``scaler.pkl``
files remain readable as a backward-compatible fallback for trusted checkpoints.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler


TRAINING_META_JSON = "training_meta.json"
TRAINING_META_PKL = "training_meta.pkl"
SCALER_JSON = "scaler.json"
SCALER_PKL = "scaler.pkl"

_NONFINITE_FLOAT_KEY = "__wavedl_nonfinite__"
_TUPLE_SHAPE_KEYS = frozenset({"in_shape", "target_shape"})


def _encode_json_value(value: Any) -> Any:
    """Convert Python/NumPy primitives into strict RFC-8259 JSON values."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return {_NONFINITE_FLOAT_KEY: "nan"}
        if math.isinf(fval):
            return {_NONFINITE_FLOAT_KEY: "inf" if fval > 0 else "-inf"}
        return fval
    if isinstance(value, np.ndarray):
        return _encode_json_value(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_encode_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _encode_json_value(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _decode_json_value(value: Any) -> Any:
    """Restore encoded non-finite float markers from strict JSON."""
    if isinstance(value, dict):
        if len(value) == 1 and _NONFINITE_FLOAT_KEY in value:
            marker = value[_NONFINITE_FLOAT_KEY]
            if marker == "inf":
                return float("inf")
            if marker == "-inf":
                return float("-inf")
            if marker == "nan":
                return float("nan")
        return {k: _decode_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_value(item) for item in value]
    return value


def _atomic_json_dump(payload: Any, path: str | Path) -> Path:
    """Atomically write strict UTF-8 JSON to ``path`` with ``fsync``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    encoded = _encode_json_value(payload)
    try:
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(encoded, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _atomic_pickle_dump(obj: Any, path: str | Path) -> Path:
    """Atomically serialize a legacy/custom object via pickle."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as file:
            pickle.dump(obj, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def save_training_meta(meta: dict[str, Any], directory: str | Path) -> Path:
    """Save checkpoint metadata safely as ``training_meta.json``.

    Removes any stale ``training_meta.pkl`` in the same directory so older
    pickle artifacts never shadow the JSON metadata.
    """
    target_dir = Path(directory)
    saved = _atomic_json_dump(meta, target_dir / TRAINING_META_JSON)
    with contextlib.suppress(OSError):
        (target_dir / TRAINING_META_PKL).unlink(missing_ok=True)
    return saved


def load_training_meta(
    directory: str | Path, *, allow_pickle: bool = False
) -> dict[str, Any] | None:
    """Load checkpoint metadata, preferring safe ``training_meta.json``.

    Falls back to legacy ``training_meta.pkl`` only when ``training_meta.json``
    is absent and ``allow_pickle=True``.
    """
    target_dir = Path(directory)
    json_path = target_dir / TRAINING_META_JSON
    if json_path.is_file():
        with json_path.open("r", encoding="utf-8") as file:
            raw = json.load(file)
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected JSON object in {json_path}, got {type(raw).__name__}."
            )
        meta = _decode_json_value(raw)
        for key in _TUPLE_SHAPE_KEYS:
            if isinstance(meta.get(key), list):
                meta[key] = tuple(int(v) for v in meta[key])
        return meta

    pkl_path = target_dir / TRAINING_META_PKL
    if pkl_path.is_file():
        if not allow_pickle:
            raise ValueError(
                f"Legacy pickle metadata '{pkl_path}' requires --allow_pickle "
                "(allow_pickle=True). Pickled files can execute arbitrary code."
            )
        with pkl_path.open("rb") as file:
            meta = pickle.load(file)
        if not isinstance(meta, dict):
            raise ValueError(f"Expected dict in {pkl_path}, got {type(meta).__name__}.")
        return meta
    return None


def _validate_scaler_array(
    value: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
    positive: bool = False,
    non_negative: bool = False,
) -> np.ndarray:
    """Validate and convert a scaler statistic array to finite ``float64``."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid scaler statistic '{name}': expected finite numeric array."
        ) from exc
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Scaler statistic '{name}' must be non-empty and finite.")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise ValueError(
            f"Scaler statistic '{name}' must be {expected_ndim}D, got {arr.ndim}D "
            f"(shape {arr.shape})."
        )
    if expected_shape is not None and tuple(arr.shape) != expected_shape:
        raise ValueError(
            f"Scaler statistic '{name}' expected shape {expected_shape}, "
            f"got {tuple(arr.shape)}."
        )
    if positive and not (arr > 0.0).all():
        raise ValueError(f"Scaler statistic '{name}' must be strictly positive.")
    if non_negative and not (arr >= 0.0).all():
        raise ValueError(f"Scaler statistic '{name}' must be non-negative.")
    return arr


def _validate_positive_shape(value: Any, name: str) -> tuple[int, ...]:
    """Validate a non-empty sequence of positive integer dimensions."""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(f"Scaler '{name}' must be a non-empty sequence of ints.")
    dims: list[int] = []
    for entry in value:
        if isinstance(entry, (bool, np.bool_)) or not isinstance(
            entry, (int, np.integer)
        ):
            raise ValueError(
                f"Scaler '{name}' dimensions must be positive integers, got {value!r}."
            )
        dim = int(entry)
        if dim <= 0:
            raise ValueError(
                f"Scaler '{name}' dimensions must be positive integers, got {value!r}."
            )
        dims.append(dim)
    return tuple(dims)


def _serialize_builtin_scaler(scaler: Any) -> dict[str, Any] | None:
    """Convert built-in WaveDL/sklearn target scalers to a strict JSON dict."""
    from .preprocessing import MinMaxTargetScaler
    from .targets import SpatialTargetScaler

    if isinstance(scaler, MinMaxTargetScaler):
        bounds = _validate_scaler_array(scaler.bounds, "bounds", expected_shape=(2,))
        low, high = float(bounds[0]), float(bounds[1])
        if low >= high or not math.isfinite(high - low):
            raise ValueError(
                f"MinMaxTargetScaler bounds must satisfy finite low < high, got {scaler.bounds!r}."
            )
        target_shape = _validate_positive_shape(scaler.target_shape_, "target_shape_")
        return {
            "format": "wavedl_scaler_v1",
            "type": "minmax",
            "bounds": [low, high],
            "target_shape_": list(target_shape),
        }
    if isinstance(scaler, SpatialTargetScaler):
        if not hasattr(scaler, "scale_") or not hasattr(scaler, "mean_"):
            raise ValueError("Cannot serialize an unfitted SpatialTargetScaler.")
        eps = float(scaler.eps)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                f"SpatialTargetScaler eps must be finite and > 0, got {eps!r}."
            )
        target_shape = _validate_positive_shape(scaler.target_shape_, "target_shape_")
        if len(target_shape) != 3:
            raise ValueError(
                f"SpatialTargetScaler target_shape_ must be 3D (C, H, W), got {target_shape}."
            )
        channels = target_shape[0]
        if int(scaler.n_features_in_) != channels:
            raise ValueError(
                f"SpatialTargetScaler n_features_in_ ({scaler.n_features_in_}) "
                f"does not match target_shape_[0] ({channels})."
            )
        stat_shape = (channels, 1, 1)
        mean_arr = _validate_scaler_array(
            scaler.mean_, "mean_", expected_shape=stat_shape
        )
        scale_arr = _validate_scaler_array(
            scaler.scale_, "scale_", expected_shape=stat_shape, positive=True
        )
        var_arr = _validate_scaler_array(
            scaler.var_, "var_", expected_shape=stat_shape, non_negative=True
        )
        return {
            "format": "wavedl_scaler_v1",
            "type": "spatial",
            "eps": eps,
            "mean_": mean_arr.tolist(),
            "scale_": scale_arr.tolist(),
            "var_": var_arr.tolist(),
            "target_shape_": list(target_shape),
            "n_features_in_": channels,
            "n_samples_seen_": int(getattr(scaler, "n_samples_seen_", 0)),
            "normalization_version_": int(
                getattr(
                    scaler,
                    "normalization_version_",
                    SpatialTargetScaler.NORMALIZATION_VERSION,
                )
            ),
        }
    if isinstance(scaler, StandardScaler):
        if not hasattr(scaler, "scale_") or not hasattr(scaler, "mean_"):
            raise ValueError("Cannot serialize an unfitted StandardScaler.")
        n_features = int(
            getattr(
                scaler,
                "n_features_in_",
                len(scaler.scale_) if scaler.scale_ is not None else 0,
            )
        )
        if n_features <= 0:
            raise ValueError(
                f"StandardScaler n_features_in_ must be positive, got {n_features}."
            )
        mean_out = (
            None
            if scaler.mean_ is None
            else _validate_scaler_array(
                scaler.mean_, "mean_", expected_shape=(n_features,)
            ).tolist()
        )
        scale_out = (
            None
            if scaler.scale_ is None
            else _validate_scaler_array(
                scaler.scale_, "scale_", expected_shape=(n_features,), positive=True
            ).tolist()
        )
        var_raw = getattr(scaler, "var_", None)
        var_out = (
            None
            if var_raw is None
            else _validate_scaler_array(
                var_raw, "var_", expected_shape=(n_features,), non_negative=True
            ).tolist()
        )
        n_seen = getattr(scaler, "n_samples_seen_", 0)
        if isinstance(n_seen, np.ndarray):
            n_seen_out: Any = n_seen.astype(np.int64).tolist()
        else:
            n_seen_out = int(n_seen)
        payload: dict[str, Any] = {
            "format": "wavedl_scaler_v1",
            "type": "standard",
            "with_mean": bool(getattr(scaler, "with_mean", True)),
            "with_std": bool(getattr(scaler, "with_std", True)),
            "mean_": mean_out,
            "scale_": scale_out,
            "var_": var_out,
            "n_features_in_": n_features,
            "n_samples_seen_": n_seen_out,
        }
        return payload
    return None


def _deserialize_builtin_scaler(payload: dict[str, Any]) -> Any:
    """Reconstruct a WaveDL/sklearn target scaler from ``scaler.json``."""
    from .preprocessing import MinMaxTargetScaler
    from .targets import SpatialTargetScaler, _Float64StandardScaler

    if not isinstance(payload, dict) or payload.get("format") != "wavedl_scaler_v1":
        raise ValueError("Unsupported scaler.json format.")

    scaler_type = payload.get("type")
    if scaler_type == "minmax":
        bounds_arr = _validate_scaler_array(
            payload.get("bounds"), "bounds", expected_shape=(2,)
        )
        low, high = float(bounds_arr[0]), float(bounds_arr[1])
        if low >= high or not math.isfinite(high - low):
            raise ValueError(
                f"MinMaxTargetScaler bounds must satisfy finite low < high, got {payload.get('bounds')!r}."
            )
        target_shape = _validate_positive_shape(
            payload.get("target_shape_"), "target_shape_"
        )
        return MinMaxTargetScaler([low, high], target_shape)

    if scaler_type == "spatial":
        try:
            eps = float(payload.get("eps", 1e-12))
        except (TypeError, ValueError) as exc:
            raise ValueError("SpatialTargetScaler eps must be finite and > 0.") from exc
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                f"SpatialTargetScaler eps must be finite and > 0, got {eps!r}."
            )
        target_shape = _validate_positive_shape(
            payload.get("target_shape_"), "target_shape_"
        )
        if len(target_shape) != 3:
            raise ValueError(
                f"SpatialTargetScaler target_shape_ must be 3D (C, H, W), got {target_shape}."
            )
        channels = target_shape[0]
        n_features = payload.get("n_features_in_")
        if (
            isinstance(n_features, (bool, np.bool_))
            or not isinstance(n_features, (int, np.integer))
            or int(n_features) != channels
        ):
            raise ValueError(
                f"SpatialTargetScaler n_features_in_ ({n_features!r}) "
                f"must equal target_shape_[0] ({channels})."
            )
        stat_shape = (channels, 1, 1)
        scaler = SpatialTargetScaler(eps=eps)
        scaler.mean_ = _validate_scaler_array(
            payload.get("mean_"), "mean_", expected_shape=stat_shape
        )
        scaler.scale_ = _validate_scaler_array(
            payload.get("scale_"), "scale_", expected_shape=stat_shape, positive=True
        )
        scaler.var_ = _validate_scaler_array(
            payload.get("var_"), "var_", expected_shape=stat_shape, non_negative=True
        )
        scaler.target_shape_ = target_shape
        scaler.n_features_in_ = channels
        scaler.n_samples_seen_ = int(payload.get("n_samples_seen_", 0))
        scaler.normalization_version_ = int(payload.get("normalization_version_", 0))
        return scaler

    if scaler_type == "standard":
        n_features_raw = payload.get("n_features_in_")
        if (
            isinstance(n_features_raw, (bool, np.bool_))
            or not isinstance(n_features_raw, (int, np.integer))
            or int(n_features_raw) <= 0
        ):
            raise ValueError(
                f"StandardScaler n_features_in_ must be a positive int, got {n_features_raw!r}."
            )
        n_features = int(n_features_raw)
        with_mean = bool(payload.get("with_mean", True))
        with_std = bool(payload.get("with_std", True))
        mean_raw = payload.get("mean_")
        scale_raw = payload.get("scale_")
        var_raw = payload.get("var_")
        if with_mean and mean_raw is None:
            raise ValueError("StandardScaler with_mean=True requires non-null 'mean_'.")
        if with_std and scale_raw is None:
            raise ValueError("StandardScaler with_std=True requires non-null 'scale_'.")

        scaler = _Float64StandardScaler(
            with_mean=with_mean,
            with_std=with_std,
        )
        scaler.mean_ = (
            None
            if mean_raw is None
            else _validate_scaler_array(mean_raw, "mean_", expected_shape=(n_features,))
        )
        scaler.scale_ = (
            None
            if scale_raw is None
            else _validate_scaler_array(
                scale_raw, "scale_", expected_shape=(n_features,), positive=True
            )
        )
        scaler.var_ = (
            None
            if var_raw is None
            else _validate_scaler_array(
                var_raw, "var_", expected_shape=(n_features,), non_negative=True
            )
        )
        scaler.n_features_in_ = n_features
        n_seen = payload.get("n_samples_seen_", 0)
        scaler.n_samples_seen_ = (
            np.asarray(n_seen, dtype=np.int64)
            if isinstance(n_seen, list)
            else int(n_seen)
        )
        return scaler

    raise ValueError(f"Unknown scaler type in scaler.json: {scaler_type!r}")


def save_scaler(scaler: Any, directory: str | Path) -> Path:
    """Save a target scaler as safe ``scaler.json`` (pickle fallback only for custom types)."""
    target_dir = Path(directory)
    serialized = _serialize_builtin_scaler(scaler)
    if serialized is not None:
        saved = _atomic_json_dump(serialized, target_dir / SCALER_JSON)
        with contextlib.suppress(OSError):
            (target_dir / SCALER_PKL).unlink(missing_ok=True)
        return saved
    saved = _atomic_pickle_dump(scaler, target_dir / SCALER_PKL)
    with contextlib.suppress(OSError):
        (target_dir / SCALER_JSON).unlink(missing_ok=True)
    return saved


def find_scaler_path(
    directory: str | Path, *, fallback_parent: bool = False
) -> Path | None:
    """Locate a scaler file, preferring local ``scaler.json`` over legacy ``scaler.pkl``."""
    target_dir = Path(directory)
    search_dirs = [target_dir]
    if fallback_parent:
        search_dirs.append(target_dir.parent)
    for folder in search_dirs:
        for filename in (SCALER_JSON, SCALER_PKL):
            candidate = folder / filename
            if candidate.is_file():
                return candidate
    return None


def load_scaler_from_path(path: str | Path, *, allow_pickle: bool = False) -> Any:
    """Load a target scaler from an explicit ``scaler.json`` or legacy ``scaler.pkl`` path."""
    target = Path(path)
    if target.suffix.lower() == ".json":
        with target.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return _deserialize_builtin_scaler(payload)
    if not allow_pickle:
        raise ValueError(
            f"Legacy pickle scaler '{target}' requires --allow_pickle "
            "(allow_pickle=True). Pickled files can execute arbitrary code."
        )
    with target.open("rb") as file:
        return pickle.load(file)


def load_scaler(
    directory: str | Path,
    *,
    fallback_parent: bool = False,
    allow_pickle: bool = False,
) -> tuple[Any, Path] | tuple[None, None]:
    """Load a target scaler from ``directory`` (and optionally its parent)."""
    scaler_path = find_scaler_path(directory, fallback_parent=fallback_parent)
    if scaler_path is None:
        return None, None
    return load_scaler_from_path(scaler_path, allow_pickle=allow_pickle), scaler_path


def copy_or_save_scaler(
    src_dir: str | Path, dst_dir: str | Path, scaler: Any = None
) -> Path | None:
    """Persist a portable scaler inside ``dst_dir`` without leaving stale duplicates."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # Prefer explicit in-memory built-in scaler -> always writes safe scaler.json
    if scaler is not None:
        return save_scaler(scaler, dst)

    # Otherwise copy existing scaler from src_dir (preferring scaler.json over scaler.pkl)
    for filename, stale_name in (
        (SCALER_JSON, SCALER_PKL),
        (SCALER_PKL, SCALER_JSON),
    ):
        src_path = src / filename
        if src_path.is_file():
            dst_path = dst / filename
            tmp_path = dst / f".{filename}.tmp.{os.getpid()}"
            try:
                shutil.copy2(src_path, tmp_path)
                os.replace(tmp_path, dst_path)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                raise
            with contextlib.suppress(OSError):
                (dst / stale_name).unlink(missing_ok=True)
            return dst_path
    return None
