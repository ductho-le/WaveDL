#!/usr/bin/env python3
"""
WaveDL Lightweight Web GUI
==========================

A standalone, zero-dependency local web GUI for building WaveDL YAML
configurations, launching/monitoring `wavedl-train` runs, and testing or
exporting trained models with `wavedl-test`.

Usage:
    wavedl-gui
    wavedl-gui --port 7860 --no-browser
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import datetime
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.parse
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


_pyyaml: Any
_GuiSafeLoader: type[Any] | None
try:
    import yaml as _yaml_mod

    class _GuiSafeLoaderImpl(_yaml_mod.SafeLoader):
        """YAML SafeLoader supporting YAML 1.2 scientific notation (e.g., 1e-4)."""

    _GuiSafeLoaderImpl.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"""^(?:
             [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?\.[0-9][0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
            |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
            |[-+]?\.(?:inf|Inf|INF)
            |\.(?:nan|NaN|NAN))$""",
            re.X,
        ),
        list("-+0123456789."),
    )
    _pyyaml = _yaml_mod
    _GuiSafeLoader = _GuiSafeLoaderImpl
except ImportError:
    _pyyaml = None
    _GuiSafeLoader = None


GUI_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path.cwd().resolve()
DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "config.yaml"
RESTRICT_WORKSPACE = False
ALLOW_REMOTE = False
ALLOWED_HOSTS: set[str] = set()
SESSION_TOKEN = secrets.token_urlsafe(32)

# Mirror wavedl.utils.config._KNOWN_CONFIG_SECTIONS without importing ML packages.
_KNOWN_CONFIG_SECTIONS: tuple[str, ...] = (
    "cross_validation",
    "hyperparameters",
    "checkpointing",
    "constraints",
    "performance",
    "optimizer",
    "scheduler",
    "training",
    "logging",
    "output",
    "model",
    "wandb",
    "loss",
    "data",
    "cv",
)

_CANONICAL_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "model_kwargs",
        "pretrained",
        "import_modules",
        "batch_size",
        "lr",
        "epochs",
        "patience",
        "weight_decay",
        "grad_clip",
        "grad_accum_steps",
        "loss",
        "selection_metric",
        "huber_delta",
        "loss_weights",
        "optimizer",
        "momentum",
        "nesterov",
        "betas",
        "scheduler",
        "scheduler_factor",
        "scheduler_patience",
        "min_lr",
        "warmup_epochs",
        "step_size",
        "milestones",
        "cv",
        "cv_stratify",
        "cv_bins",
        "data_path",
        "val_data_path",
        "output_dir",
        "cache_dir",
        "resume",
        "save_every",
        "fresh",
        "workers",
        "seed",
        "deterministic",
        "cache_validate",
        "single_channel",
        "input_channels",
        "input_transform",
        "input_range",
        "target_scaling",
        "target_range",
        "allow_pickle",
        "precision",
        "compile",
        "no_tf32",
        "wandb",
        "wandb_watch",
        "project_name",
        "run_name",
        "constraint",
        "constraint_file",
        "constraint_weight",
        "constraint_reduction",
    }
)

_SECTION_ALIASES: dict[str, str] = {
    "model_name": "model",
    "loss_type": "loss",
    "loss_name": "loss",
    "optimizer_type": "optimizer",
    "optimizer_name": "optimizer",
    "scheduler_type": "scheduler",
    "scheduler_name": "scheduler",
    "mixed_precision": "precision",
    "import": "import_modules",
}

_LOSS_ALIASES: dict[str, str] = {
    "l1": "mae",
    "logcosh": "log_cosh",
}


def _strip_known_section_prefix(key: str) -> str | None:
    """Strip a recognized nested YAML section prefix from ``key`` if present."""
    for section in _KNOWN_CONFIG_SECTIONS:
        prefix = f"{section}_"
        if key.startswith(prefix) and len(key) > len(prefix):
            return key[len(prefix) :]
    return None


def _is_preserved_mapping_key(key: str) -> bool:
    """Return True for keys whose YAML mapping value must stay nested."""
    return "model_kwargs" in (key, _strip_known_section_prefix(key))


def _normalize_yaml_bool_choices(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize YAML 1.1 boolean ``no`` (parsed as ``False``) for precision keys."""
    normalized = dict(config)
    for key, value in list(normalized.items()):
        stripped = _strip_known_section_prefix(key) or key
        if stripped in {"precision", "mixed_precision"} and value is False:
            normalized[key] = "no"
    return normalized


def _strip_yaml_comment(line: str) -> str:
    """Strip inline YAML comments (`# ...`) outside of quoted strings."""
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 1  # YAML escaped single quote ('')
                else:
                    in_single = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "#" and (i == 0 or line[i - 1].isspace()):
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _split_yaml_flow_items(inner: str) -> list[str]:
    """Split a YAML flow collection body on top-level commas, respecting quotes/brackets."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if in_double:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            buf.append(ch)
            if ch == "'":
                if i + 1 < n and inner[i + 1] == "'":
                    buf.append("'")
                    i += 1
                else:
                    in_single = False
        else:
            if ch == '"':
                in_double = True
                buf.append(ch)
            elif ch == "'":
                in_single = True
                buf.append(ch)
            elif ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "," and depth == 0:
                item = "".join(buf).strip()
                if not item:
                    raise ValueError(f"Empty item in YAML flow collection: {inner}")
                parts.append(item)
                buf = []
            else:
                buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_yaml_key_value(line: str, *, flow: bool = False) -> tuple[str, str] | None:
    """Split a YAML ``key: value`` entry on the first unquoted colon."""
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 1
                else:
                    in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == ":" and (
                i + 1 == n
                or line[i + 1].isspace()
                or (flow and i > 0 and line[i - 1] in ('"', "'", "]", "}"))
            ):
                return line[:i].strip(), line[i + 1 :].strip()
        i += 1
    return None


def _is_single_quoted_scalar(val: str, quote: str) -> bool:
    """Return True if ``val`` is a single properly-closed YAML quoted scalar."""
    if len(val) < 2 or val[0] != quote or val[-1] != quote:
        return False
    i = 1
    n = len(val)
    if quote == '"':
        escaped = False
        while i < n:
            ch = val[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                return i == n - 1
            i += 1
        return False
    while i < n:
        if val[i] == "'":
            if i + 1 < n and val[i + 1] == "'":
                i += 2
                continue
            return i == n - 1
        i += 1
    return False


def _is_single_balanced_flow(val: str, open_ch: str, close_ch: str) -> bool:
    """Return True if ``val`` is a single balanced flow collection from index 0 to end."""
    if len(val) < 2 or val[0] != open_ch or val[-1] != close_ch:
        return False
    in_single = False
    in_double = False
    escaped = False
    stack: list[str] = []
    matching = {"[": "]", "{": "}"}
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and val[i + 1] == "'":
                    i += 1
                else:
                    in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch in matching:
                stack.append(matching[ch])
            elif ch in ("]", "}"):
                if not stack or stack[-1] != ch:
                    return False
                stack.pop()
                if not stack and i != n - 1:
                    return False
        i += 1
    return not in_single and not in_double and not stack


_YAML_UNSUPPORTED_VALUE_PREFIXES = (
    "&",
    "*",
    "!",
    "|",
    ">",
    "%",
    "@",
    "`",
    "]",
    "}",
    ",",
)
_YAML_UNSUPPORTED_KEY_PREFIXES = (
    "&",
    "*",
    "!",
    "?",
    "|",
    ">",
    "%",
    "@",
    "`",
    "{",
    "[",
    "]",
    "}",
    ",",
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _validate_and_unquote_yaml_key(raw_key: str) -> str:
    """Validate and unquote a YAML mapping key in stdlib-only mode."""
    k = raw_key.strip()
    if not k:
        raise ValueError("Empty YAML mapping key.")
    if k[0] in ('"', "'"):
        if not _is_single_quoted_scalar(k, k[0]):
            raise ValueError(f"Invalid quoted YAML key: {raw_key}")
        return _unquote_yaml_key(k)
    if (
        k == "<<"
        or k.startswith(_YAML_UNSUPPORTED_KEY_PREFIXES)
        or k in ("-", "?")
        or k.startswith(("- ", "-\t", "? ", "?\t"))
    ):
        raise ValueError(f"Unsupported YAML key syntax without PyYAML: {raw_key}")
    return k


def _decode_double_quoted_yaml(raw: str) -> str:
    """Decode a double-quoted YAML scalar via JSON, failing closed on non-JSON escapes."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Unsupported double-quoted YAML escape without PyYAML: {raw}"
        ) from exc
    if not isinstance(parsed, str):
        raise ValueError(
            f"Unsupported double-quoted YAML escape without PyYAML: {raw}"
        )
    return parsed


def _unquote_yaml_key(raw_key: str) -> str:
    """Unquote a YAML mapping key when wrapped in single or double quotes."""
    k = raw_key.strip()
    if k.startswith('"') and k.endswith('"') and len(k) >= 2:
        return _decode_double_quoted_yaml(k)
    if k.startswith("'") and k.endswith("'") and len(k) >= 2:
        return k[1:-1].replace("''", "'")
    return k


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a scalar or inline flow value from YAML text using stdlib only."""
    val = raw.strip()
    low = val.lower()
    if low == "" or low in ("null", "~"):
        return None
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if val.startswith('"'):
        if not _is_single_quoted_scalar(val, '"'):
            raise ValueError(f"Invalid double-quoted YAML scalar: {val}")
        return _decode_double_quoted_yaml(val)
    if val.startswith("'"):
        if not _is_single_quoted_scalar(val, "'"):
            raise ValueError(f"Invalid single-quoted YAML scalar: {val}")
        return val[1:-1].replace("''", "'")
    if val.startswith("["):
        if not _is_single_balanced_flow(val, "[", "]"):
            raise ValueError(f"Invalid or unclosed YAML flow sequence: {val}")
        inner = val[1:-1].strip()
        if not inner:
            return []
        try:
            parsed = json.loads(val, parse_constant=_reject_json_constant)
            if isinstance(parsed, list):
                return _sanitize_yaml_value(parsed)
        except Exception:
            pass
        return [_parse_yaml_scalar(part) for part in _split_yaml_flow_items(inner)]
    if val.startswith("{"):
        if not _is_single_balanced_flow(val, "{", "}"):
            raise ValueError(f"Invalid or unclosed YAML flow mapping: {val}")
        inner = val[1:-1].strip()
        if not inner:
            return {}
        try:
            parsed = json.loads(val, parse_constant=_reject_json_constant)
            if isinstance(parsed, dict):
                return _sanitize_yaml_value(parsed)
        except Exception:
            pass
        mapping: dict[str, Any] = {}
        for part in _split_yaml_flow_items(inner):
            kv = _split_yaml_key_value(part, flow=True)
            if kv is None:
                raise ValueError(f"Invalid YAML flow mapping entry: {part}")
            k_part, v_part = kv
            mapping[_validate_and_unquote_yaml_key(k_part)] = _parse_yaml_scalar(v_part)
        return mapping
    if (
        val.startswith(_YAML_UNSUPPORTED_VALUE_PREFIXES)
        or val in ("?", ":")
        or val.startswith(("? ", "?\t", ": ", ":\t", "- ", "-\t"))
    ):
        raise ValueError(f"Unsupported YAML syntax without PyYAML: {val}")
    try:
        return int(val)
    except ValueError:
        pass
    try:
        parsed_float = float(val)
        return parsed_float if math.isfinite(parsed_float) else None
    except ValueError:
        pass
    return val


def _sanitize_yaml_value(value: Any) -> Any:
    """Convert non-finite floats to None so JSON serialization remains valid."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_sanitize_yaml_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_yaml_value(v) for k, v in value.items()}
    return value


def _flatten_yaml_mapping(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested YAML mappings with underscore-joined keys."""
    flat: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = f"{prefix}_{raw_key}" if prefix else str(raw_key)
        if isinstance(value, dict) and not _is_preserved_mapping_key(key):
            for sub_key, sub_val in _flatten_yaml_mapping(value, key).items():
                if sub_key in flat:
                    raise ValueError(
                        f"Conflicting configuration key after flattening: {sub_key}"
                    )
                flat[sub_key] = sub_val
        else:
            if key in flat:
                raise ValueError(
                    f"Conflicting configuration key after flattening: {key}"
                )
            flat[key] = _sanitize_yaml_value(value)
    return flat


def parse_yaml_text(text: str) -> dict[str, Any]:
    """Parse YAML text into a flattened dictionary (PyYAML if available, else stdlib)."""
    if _pyyaml is not None and _GuiSafeLoader is not None:
        loaded = _pyyaml.load(text, Loader=_GuiSafeLoader)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError("YAML root must be a key-value mapping.")
        return _normalize_yaml_bool_choices(_flatten_yaml_mapping(loaded))

    text = text.removeprefix("\ufeff")
    if "\ufeff" in text:
        raise ValueError("Unexpected UTF-8 BOM inside YAML document without PyYAML.")
    cleaned_lines: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        stripped = cleaned.strip()
        if stripped.startswith("%"):
            raise ValueError(
                f"YAML directives are not supported without PyYAML: {raw_line}"
            )
        if stripped in ("---", "...") or stripped.startswith(
            ("--- ", "---\t", "... ", "...\t")
        ):
            raise ValueError(
                f"YAML document markers are not supported without PyYAML: {raw_line}"
            )
        cleaned_lines.append((raw_line, cleaned))

    if not cleaned_lines:
        return {}

    first_stripped = cleaned_lines[0][1].strip()
    if first_stripped.startswith("["):
        raise ValueError("YAML root must be a key-value mapping.")
    if first_stripped.startswith("{"):
        flow_doc = " ".join(cleaned.strip() for _, cleaned in cleaned_lines)
        parsed_flow = _parse_yaml_scalar(flow_doc)
        if not isinstance(parsed_flow, dict):
            raise ValueError("YAML root must be a key-value mapping.")
        return _normalize_yaml_bool_choices(_flatten_yaml_mapping(parsed_flow))

    result: dict[str, Any] = {}
    current_list_target: tuple[dict[str, Any], str] | None = None
    prefix_stack: list[tuple[int, str, str]] = []
    for raw_line, cleaned in cleaned_lines:
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent] or cleaned.startswith("\t"):
            raise ValueError(f"Tab indentation is not allowed in YAML: {raw_line}")
        stripped = cleaned.strip()
        if stripped.startswith("- ") or stripped == "-":
            if current_list_target is None:
                raise ValueError("YAML root must be a key-value mapping.")
            container, list_key = current_list_target
            item_raw = stripped[2:] if stripped.startswith("- ") else ""
            existing = container.get(list_key)
            if isinstance(existing, dict) and not existing:
                container[list_key] = []
            container.setdefault(list_key, []).append(_parse_yaml_scalar(item_raw))
            continue
        kv = _split_yaml_key_value(stripped)
        if kv is None:
            raise ValueError(f"Invalid YAML line: {raw_line}")
        while prefix_stack and indent <= prefix_stack[-1][0]:
            prefix_stack.pop()
        key_part, val_str = kv
        key = _validate_and_unquote_yaml_key(key_part)
        full_key = f"{prefix_stack[-1][1]}_{key}" if prefix_stack else key
        mapping_idx = next(
            (
                idx
                for idx, (_, pkey, _) in enumerate(prefix_stack)
                if _is_preserved_mapping_key(pkey)
            ),
            None,
        )
        if mapping_idx is not None:
            root_key = prefix_stack[mapping_idx][1]
            container = result.setdefault(root_key, {})
            if not isinstance(container, dict):
                container = {}
                result[root_key] = container
            for _, _, sub_key in prefix_stack[mapping_idx + 1 :]:
                nested = container.get(sub_key)
                if not isinstance(nested, dict):
                    nested = {}
                    container[sub_key] = nested
                container = nested
            if val_str == "":
                container.setdefault(key, {})
                prefix_stack.append((indent, full_key, key))
                current_list_target = (container, key)
            else:
                current_list_target = None
                container[key] = _parse_yaml_scalar(val_str)
        elif val_str == "":
            prefix_stack.append((indent, full_key, key))
            current_list_target = (result, full_key)
        else:
            current_list_target = None
            parsed_val = _parse_yaml_scalar(val_str)
            if isinstance(parsed_val, dict) and not _is_preserved_mapping_key(full_key):
                for sub_key, sub_val in _flatten_yaml_mapping(
                    parsed_val, full_key
                ).items():
                    result[sub_key] = sub_val
            else:
                result[full_key] = parsed_val
    return _normalize_yaml_bool_choices(result)


# PyYAML follows YAML 1.1, where bare yes/no/on/off load as booleans.
YAML_RESERVED_WORDS = {
    "true",
    "false",
    "yes",
    "no",
    "on",
    "off",
    "y",
    "n",
    "null",
    "none",
    "nan",
    ".nan",
    "inf",
    ".inf",
    "+.inf",
    "-.inf",
}


def _is_safe_unquoted_yaml_str(s: str) -> bool:
    """Return True if ``s`` round-trips as an unquoted string in YAML 1.1."""
    if not s or s.lower() in YAML_RESERVED_WORDS:
        return False
    if not all(c.isalnum() or c in "_./-" for c in s):
        return False
    return s[0].isalpha() or s.startswith(("./", "../", "/"))


def _dump_yaml_scalar(val: Any) -> str:
    """Serialize a single scalar value to YAML 1.1-safe syntax."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return "null"
        return str(val)
    s = str(val)
    if _is_safe_unquoted_yaml_str(s):
        return s
    return json.dumps(s)


def _dump_yaml_key(key: str) -> str:
    """Format a YAML mapping key, quoting reserved words or special characters."""
    if (
        key
        and key.lower() not in YAML_RESERVED_WORDS
        and all(c.isalnum() or c in "_-" for c in key)
        and (key[0].isalpha() or key[0] == "_")
    ):
        return key
    return json.dumps(key)


def _dump_yaml_flow(val: Any) -> str:
    """Recursively serialize values (including nested lists/dicts) to YAML flow syntax."""
    if isinstance(val, dict):
        entries = ", ".join(
            f"{_dump_yaml_key(str(k))}: {_dump_yaml_flow(v)}" for k, v in val.items()
        )
        return "{" + entries + "}"
    if isinstance(val, list):
        items = ", ".join(_dump_yaml_flow(x) for x in val)
        return "[" + items + "]"
    return _dump_yaml_scalar(val)


def _dump_yaml_kv(key: str, val: Any, indent: int = 0) -> str:
    """Serialize a single key-value pair to clean YAML."""
    pad = " " * indent
    fmt_key = _dump_yaml_key(key)
    if isinstance(val, dict):
        if not val:
            return f"{pad}{fmt_key}: {{}}"
        sub_lines = [
            _dump_yaml_kv(str(k), v, indent=indent + 2) for k, v in val.items()
        ]
        return f"{pad}{fmt_key}:\n" + "\n".join(sub_lines)
    if isinstance(val, list):
        items = ", ".join(_dump_yaml_flow(x) for x in val)
        return f"{pad}{fmt_key}: [{items}]"
    return f"{pad}{fmt_key}: {_dump_yaml_scalar(val)}"


def _sanitize_json_value(value: Any) -> Any:
    """Normalize YAML-loaded values (dates, non-finite floats) for strict JSON."""
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    return value


def _canonicalize_config_key(key: str) -> str:
    """Map known nested section keys and aliases to WaveDL's flat schema."""
    if key in _CANONICAL_CONFIG_KEYS:
        return key
    if key in _SECTION_ALIASES:
        return _SECTION_ALIASES[key]
    stripped = _strip_known_section_prefix(key)
    if stripped is not None:
        if stripped in _CANONICAL_CONFIG_KEYS:
            return stripped
        if stripped in _SECTION_ALIASES:
            return _SECTION_ALIASES[stripped]
    return key


def _flatten_config(
    config: dict[str, Any], parent_key: str = "", sep: str = "_"
) -> dict[str, Any]:
    """Flatten nested YAML dictionaries and canonicalize WaveDL section aliases."""
    raw_items: dict[str, Any] = {}
    for key, value in config.items():
        if key == "_metadata" or not isinstance(key, str):
            continue
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict) and not _is_preserved_mapping_key(new_key):
            raw_items.update(_flatten_config(value, new_key, sep))
        else:
            raw_items[new_key] = _sanitize_json_value(value)

    if parent_key:
        return raw_items

    normalized = _normalize_yaml_bool_choices(raw_items)
    canonical: dict[str, Any] = {}
    for key, value in normalized.items():
        canon_key = _canonicalize_config_key(key)
        if canon_key == "precision" and value is False:
            value = "no"
        elif canon_key == "loss" and isinstance(value, str):
            value = _LOSS_ALIASES.get(value.lower(), value)
        # Prefer explicit top-level canonical keys over legacy aliases if both exist
        if canon_key not in canonical or key == canon_key:
            canonical[canon_key] = value
    return canonical


def format_config_yaml(cfg: dict[str, Any]) -> str:
    """Format a configuration dictionary into a clean, sectioned YAML string."""
    sections: list[tuple[str, list[str]]] = [
        ("MODEL", ["model", "model_kwargs", "pretrained", "import_modules"]),
        (
            "TRAINING HYPERPARAMETERS",
            [
                "batch_size",
                "lr",
                "epochs",
                "patience",
                "weight_decay",
                "grad_clip",
                "grad_accum_steps",
            ],
        ),
        (
            "LOSS FUNCTION",
            ["loss", "huber_delta", "loss_weights", "selection_metric"],
        ),
        ("OPTIMIZER", ["optimizer", "momentum", "nesterov", "betas"]),
        (
            "LEARNING RATE SCHEDULER",
            [
                "scheduler",
                "scheduler_factor",
                "scheduler_patience",
                "min_lr",
                "warmup_epochs",
                "step_size",
                "milestones",
            ],
        ),
        ("CROSS-VALIDATION", ["cv", "cv_stratify", "cv_bins"]),
        (
            "DATA & OUTPUT",
            [
                "data_path",
                "val_data_path",
                "output_dir",
                "cache_dir",
                "resume",
                "save_every",
                "fresh",
                "workers",
                "seed",
                "deterministic",
                "cache_validate",
                "single_channel",
                "input_channels",
                "input_transform",
                "input_range",
                "target_scaling",
                "target_range",
                "allow_pickle",
            ],
        ),
        ("PERFORMANCE OPTIMIZATION", ["precision", "compile", "no_tf32"]),
        (
            "LOGGING & MONITORING",
            ["wandb", "wandb_watch", "project_name", "run_name"],
        ),
        (
            "PHYSICAL CONSTRAINTS",
            [
                "constraint",
                "constraint_file",
                "constraint_weight",
                "constraint_reduction",
            ],
        ),
    ]

    lines = [
        "# WaveDL Configuration",
        "# Generated by WaveDL GUI",
        "# Usage: wavedl-train --config <path/to/config.yaml>",
        "",
    ]

    used_keys: set[str] = set()
    for title, keys in sections:
        section_lines = []
        for k in keys:
            if k not in cfg:
                continue
            val = cfg[k]
            if val is None or val == "" or val == [] or val == {}:
                continue
            used_keys.add(k)
            section_lines.append(_dump_yaml_kv(k, val))
        if section_lines:
            lines.append(f"# {'=' * 75}")
            lines.append(f"# {title}")
            lines.append(f"# {'=' * 75}")
            lines.extend(section_lines)
            lines.append("")

    extra_lines = []
    for k, val in cfg.items():
        if (
            k in used_keys
            or k.startswith("_")
            or val is None
            or val == ""
            or val == []
            or val == {}
        ):
            continue
        extra_lines.append(_dump_yaml_kv(k, val))
    if extra_lines:
        lines.append(f"# {'=' * 75}")
        lines.append("# ADDITIONAL OPTIONS")
        lines.append(f"# {'=' * 75}")
        lines.extend(extra_lines)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_wavedl_command(
    script: str = "wavedl-train", module: str = "wavedl.launcher"
) -> list[str]:
    """Prefer the active Python environment's CLI, then PATH, then module launch."""
    executable = f"{script}.exe" if os.name == "nt" else script
    candidate = Path(sysconfig.get_path("scripts")) / executable
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return [str(candidate)]
    executable_on_path = shutil.which(script)
    if executable_on_path:
        return [executable_on_path]
    return [sys.executable, "-m", module]


TEST_MODE_ARGS = {
    "test": ["--plot", "--save_predictions"],
    "export": ["--export", "onnx"],
}


MAX_LOG_LINES = 5000
MAX_JSON_PAYLOAD_BYTES = 2 * 1024 * 1024


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP POST body exceeds ``MAX_JSON_PAYLOAD_BYTES``."""


STATIC_ASSETS = {
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def _read_gui_file(filename: str) -> bytes:
    """Read a GUI file from filesystem or ``importlib.resources`` fallback."""
    gui_file = GUI_DIR / filename
    if gui_file.is_file():
        return gui_file.read_bytes()
    from importlib.resources import files

    return files("wavedl.gui").joinpath(filename).read_bytes()


def _read_index_html(*, embed_token: bool = True) -> bytes:
    """Read ``index.html`` and inject the session token (empty in remote mode)."""
    raw_bytes = _read_gui_file("index.html")
    token_value = SESSION_TOKEN if embed_token else ""
    token_meta = (
        f'<meta name="wavedl-token" content="{token_value}" />\n</head>'.encode()
    )
    return raw_bytes.replace(b"</head>", token_meta, 1)


class _WindowsJobObject:
    """Win32 Job Object with KILL_ON_JOB_CLOSE for reliable process-tree teardown."""

    def __init__(self, handle: int) -> None:
        self._lock = threading.Lock()
        self._handle: int | None = handle

    @classmethod
    def create_and_assign(cls, pid: int) -> _WindowsJobObject | None:
        if sys.platform != "win32":
            return None
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job_handle = kernel32.CreateJobObjectW(None, None)
        if not job_handle:
            return None

        job_object_extended_limit_information = 9
        job_object_limit_kill_on_job_close = 0x00002000
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = job_object_limit_kill_on_job_close
        if not kernel32.SetInformationJobObject(
            job_handle,
            job_object_extended_limit_information,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(job_handle)
            return None

        process_set_quota = 0x0100
        process_terminate = 0x0001
        proc_handle = kernel32.OpenProcess(
            process_set_quota | process_terminate, False, pid
        )
        if not proc_handle:
            kernel32.CloseHandle(job_handle)
            return None
        try:
            if not kernel32.AssignProcessToJobObject(job_handle, proc_handle):
                kernel32.CloseHandle(job_handle)
                return None
        finally:
            kernel32.CloseHandle(proc_handle)

        return cls(int(job_handle))

    def terminate(self, exit_code: int = 1) -> bool:
        if sys.platform != "win32":
            return False
        import ctypes
        from ctypes import wintypes

        with self._lock:
            if self._handle is None:
                return False
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel32.TerminateJobObject.restype = wintypes.BOOL
            return bool(kernel32.TerminateJobObject(self._handle, exit_code))

    def close(self) -> None:
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        with self._lock:
            handle = self._handle
            if handle is None:
                return
            self._handle = None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(handle)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class TrainingManager:
    """Manages a single background WaveDL subprocess (train, test, or export) and captures logs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._win_job: _WindowsJobObject | None = None
        self._stop_event: threading.Event | None = None
        self._stream_tid: int | None = None
        self._stream_thread: threading.Thread | None = None
        self._orphan_grace_timeout: float = 2.0
        self._job_id: int = 0
        self._logs: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self._log_base_offset: int = 0
        self._active_progress: str = ""
        self.cmd: list[str] = []
        self.exit_code: int | None = None
        self.start_time: float | None = None
        self.end_time: float | None = None

    @property
    def logs(self) -> list[str]:
        return list(self._logs)

    def _append_log_unlocked(self, line: str) -> None:
        if len(self._logs) == self._logs.maxlen:
            self._log_base_offset += 1
        self._logs.append(line)

    def is_running(self) -> bool:
        with self._lock:
            return self._active()

    def _active(self) -> bool:
        # exit_code is set by the stream thread only after all output is captured,
        # so the UI keeps polling until the final log lines are available.
        return self.process is not None and self.exit_code is None

    def start(
        self,
        config_path: Path,
        num_gpus: int | None = None,
        yaml_text: str | None = None,
    ) -> dict[str, Any]:
        with self._start_lock:
            if self.is_running():
                raise RuntimeError("Another WaveDL job is already running.")
            if RESTRICT_WORKSPACE:
                config_path = _validate_yaml_config_path(str(config_path))
            if yaml_text is not None:
                if RESTRICT_WORKSPACE:
                    _validate_workspace_config(parse_yaml_text(yaml_text))
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_text(yaml_text, encoding="utf-8")
            elif RESTRICT_WORKSPACE:
                if not config_path.is_file():
                    raise FileNotFoundError(f"Config file not found: {config_path}")
                if config_path.stat().st_size > MAX_JSON_PAYLOAD_BYTES:
                    raise _PayloadTooLargeError(
                        f"Config file exceeds maximum size ({MAX_JSON_PAYLOAD_BYTES} bytes)."
                    )
                _validate_workspace_config(
                    parse_yaml_text(config_path.read_text(encoding="utf-8"))
                )
            cmd = _resolve_wavedl_command()
            if num_gpus is not None and num_gpus > 0:
                cmd.extend(["--num_gpus", str(num_gpus)])
            cmd.extend(["--config", str(config_path)])
            return self.run(cmd)

    def run(self, cmd: list[str]) -> dict[str, Any]:
        with self._start_lock, self._lock:
            if self._active():
                raise RuntimeError("Another WaveDL job is already running.")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            popen_kwargs: dict[str, Any] = {
                "cwd": str(WORKSPACE_ROOT),
                "env": env,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "bufsize": 0,
            }
            if sys.platform != "win32":
                popen_kwargs["start_new_session"] = True
            else:
                popen_kwargs["creationflags"] = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )

            # Publish the new job only after launch succeeds. A failed Popen must
            # preserve the previous completed/idle state so the user can retry.
            proc = subprocess.Popen(cmd, **popen_kwargs)
            win_job = (
                _WindowsJobObject.create_and_assign(proc.pid)
                if sys.platform == "win32"
                else None
            )
            self.process = proc
            self._pgid = proc.pid if sys.platform != "win32" else None
            self._win_job = win_job
            self._stop_event = threading.Event()
            self._stream_tid = None
            self._job_id += 1
            self._logs.clear()
            self._log_base_offset = 0
            self._active_progress = ""
            self._append_log_unlocked(f"$ {' '.join(cmd)}")
            self._append_log_unlocked("")
            self.cmd = cmd
            self.exit_code = None
            self.start_time = time.time()
            self.end_time = None
            thread = threading.Thread(
                target=self._stream_output, args=(proc,), daemon=True
            )
            self._stream_thread = thread

        thread.start()
        return self.status(0)

    @staticmethod
    def _windows_taskkill(pid: int, *, force: bool = True) -> None:
        args = ["taskkill", "/T", "/PID", str(pid)]
        if force:
            args.insert(1, "/F")
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )

    @staticmethod
    def _windows_cancel_io(thread_id: int) -> None:
        if sys.platform != "win32" or thread_id <= 0:
            return
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenThread.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenThread.restype = wintypes.HANDLE
        kernel32.CancelSynchronousIo.argtypes = [wintypes.HANDLE]
        kernel32.CancelSynchronousIo.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        thread_terminate = 0x0001
        h_thread = kernel32.OpenThread(thread_terminate, False, thread_id)
        if not h_thread:
            return
        try:
            kernel32.CancelSynchronousIo(h_thread)
        finally:
            kernel32.CloseHandle(h_thread)

    @staticmethod
    def _posix_group_alive(pgid: int) -> bool:
        if sys.platform == "win32":
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _signal_process_tree(
        self,
        proc: subprocess.Popen[bytes],
        pgid: int | None,
        stage: str,
        win_job: _WindowsJobObject | None = None,
    ) -> bool:
        if sys.platform != "win32":
            sig = {
                "int": signal.SIGINT,
                "term": signal.SIGTERM,
                "kill": signal.SIGKILL,
            }[stage]
            target_pgid = pgid if pgid is not None else proc.pid
            try:
                os.killpg(target_pgid, sig)
                return True
            except ProcessLookupError:
                return False
            except OSError:
                with contextlib.suppress(OSError):
                    if stage == "kill":
                        proc.kill()
                    else:
                        proc.terminate()
                return True

        if stage == "int":
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            if ctrl_break is not None:
                try:
                    proc.send_signal(ctrl_break)
                    return True
                except (OSError, ValueError):
                    return False
            return False

        if win_job is not None and win_job.terminate():
            return True
        self._windows_taskkill(proc.pid, force=True)
        with contextlib.suppress(OSError):
            proc.kill()
        return True

    def _stream_output(self, proc: subprocess.Popen[bytes]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        pgid = proc.pid if sys.platform != "win32" else None
        with self._lock:
            win_job = self._win_job if self.process is proc else None
            stop_event = self._stop_event if self.process is proc else None
        sel: selectors.BaseSelector | None = None
        pipe_fd: int | None = None
        stream_done = threading.Event()
        win_watchdog: threading.Thread | None = None
        try:
            if proc.stdout is not None:
                if sys.platform != "win32":
                    try:
                        pipe_fd = proc.stdout.fileno()
                        sel = selectors.DefaultSelector()
                        sel.register(pipe_fd, selectors.EVENT_READ)
                    except (AttributeError, OSError, ValueError):
                        if sel is not None:
                            with contextlib.suppress(OSError):
                                sel.close()
                        sel = None
                        pipe_fd = None
                else:
                    stream_tid = threading.get_native_id()
                    with self._lock:
                        if self.process is proc:
                            self._stream_tid = stream_tid

                    def _watch_windows_orphans() -> None:
                        while not stream_done.is_set():
                            if proc.poll() is not None:
                                deadline = (
                                    time.monotonic() + self._orphan_grace_timeout
                                )
                                while not stream_done.is_set():
                                    if stop_event is not None and stop_event.is_set():
                                        return
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0:
                                        break
                                    stream_done.wait(min(0.05, remaining))
                                if stream_done.is_set() or (
                                    stop_event is not None and stop_event.is_set()
                                ):
                                    return
                                self._signal_process_tree(
                                    proc, None, "kill", win_job=win_job
                                )
                                if not stream_done.wait(0.5):
                                    self._windows_cancel_io(stream_tid)
                                return
                            stream_done.wait(0.05)

                    win_watchdog = threading.Thread(
                        target=_watch_windows_orphans, daemon=True
                    )
                    win_watchdog.start()

                leader_exited_at: float | None = None
                while True:
                    if sel is not None and pipe_fd is not None:
                        if proc.poll() is not None and (
                            stop_event is None or not stop_event.is_set()
                        ):
                            now = time.monotonic()
                            if leader_exited_at is None:
                                leader_exited_at = now
                            elif now - leader_exited_at >= self._orphan_grace_timeout:
                                if pgid is not None and self._posix_group_alive(pgid):
                                    self._signal_process_tree(proc, pgid, "term")
                                    time.sleep(0.3)
                                    if self._posix_group_alive(pgid):
                                        self._signal_process_tree(proc, pgid, "kill")
                                break
                        events = sel.select(timeout=0.5)
                        if not events:
                            continue
                        try:
                            chunk = os.read(pipe_fd, 4096)
                        except OSError:
                            break
                    else:
                        try:
                            chunk = proc.stdout.read(4096)
                        except OSError:
                            break
                    if not chunk:
                        break
                    pending += decoder.decode(chunk, final=False)
                    while "\n" in pending:
                        raw_line, pending = pending.split("\n", 1)
                        # Collapse carriage-return (\r) progress updates on a single line
                        if "\r" in raw_line:
                            parts = [p for p in raw_line.split("\r") if p]
                            clean = parts[-1] if parts else ""
                        else:
                            clean = raw_line
                        with self._lock:
                            self._active_progress = ""
                            self._append_log_unlocked(clean)
                    if "\r" in pending:
                        segments = pending.split("\r")
                        pending = segments[-1]
                        latest = next((s for s in reversed(segments) if s.strip()), "")
                        with self._lock:
                            self._active_progress = latest
                tail = pending + decoder.decode(b"", final=True)
                if tail:
                    parts = [p for p in tail.split("\r") if p]
                    clean_tail = parts[-1] if parts else ""
                    if clean_tail:
                        with self._lock:
                            self._active_progress = ""
                            self._append_log_unlocked(clean_tail)
        finally:
            stream_done.set()
            if win_watchdog is not None:
                win_watchdog.join(timeout=1.0)
            if sel is not None:
                with contextlib.suppress(OSError):
                    sel.close()
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
            rc = proc.wait()
            if win_job is not None:
                win_job.close()
            with self._lock:
                if self._win_job is win_job:
                    self._win_job = None
                if self._stop_event is stop_event:
                    self._stop_event = None
                if self.process is proc:
                    self._stream_tid = None
                self._active_progress = ""
                self.exit_code = rc
                self.end_time = time.time()
                self._append_log_unlocked("")
                self._append_log_unlocked(f"[Process exited with code {rc}]")

    def stop(
        self,
        *,
        sigint_timeout: float = 30.0,
        sigterm_timeout: float = 5.0,
    ) -> dict[str, Any]:
        with self._stop_lock:
            with self._lock:
                proc = self.process
                pgid = self._pgid
                win_job = self._win_job
                stop_event = self._stop_event
                stream_thread = self._stream_thread
                active = self._active()
                if active:
                    if stop_event is not None:
                        stop_event.set()
                    self._append_log_unlocked(
                        "\n[Sending interrupt signal to running job (up to 30s for graceful checkpoint save)...]"
                    )

            if not active or proc is None:
                return self.status(0)

            def _still_alive() -> bool:
                if proc.poll() is None:
                    return True
                if sys.platform != "win32" and pgid is not None:
                    return self._posix_group_alive(pgid)
                return stream_thread is not None and stream_thread.is_alive()

            if proc.poll() is None:
                sent = self._signal_process_tree(proc, pgid, "int", win_job=win_job)
                if sent:
                    deadline = time.monotonic() + max(0.1, sigint_timeout)
                    while time.monotonic() < deadline:
                        if not _still_alive():
                            break
                        time.sleep(0.1)

            if sys.platform != "win32" and _still_alive():
                self._signal_process_tree(proc, pgid, "term", win_job=win_job)
                term_deadline = time.monotonic() + max(0.1, sigterm_timeout)
                while time.monotonic() < term_deadline:
                    if not _still_alive():
                        break
                    time.sleep(0.1)

            if _still_alive():
                self._signal_process_tree(proc, pgid, "kill", win_job=win_job)
                kill_deadline = time.monotonic() + 2.0
                while time.monotonic() < kill_deadline:
                    if not _still_alive():
                        break
                    time.sleep(0.05)

            if (
                sys.platform == "win32"
                and stream_thread is not None
                and stream_thread.is_alive()
            ):
                with self._lock:
                    stream_tid = self._stream_tid if self.process is proc else None
                if stream_tid is not None:
                    self._windows_cancel_io(stream_tid)

            if stream_thread is not None:
                stream_thread.join(timeout=2.0)
            return self.status(0)

    def status(self, offset: int = 0) -> dict[str, Any]:
        with self._lock:
            running = self._active()
            pid = self.process.pid if self.process is not None else None
            total_seen = self._log_base_offset + len(self._logs)
            clamped = max(self._log_base_offset, min(offset, total_seen))
            rel_start = clamped - self._log_base_offset
            new_logs = list(self._logs)[rel_start:]
            elapsed = None
            if self.start_time is not None:
                end = self.end_time if self.end_time is not None else time.time()
                elapsed = round(end - self.start_time, 1)
            return {
                "job_id": self._job_id,
                "running": running,
                "pid": pid,
                "exit_code": self.exit_code,
                "cmd": " ".join(self.cmd),
                "logs": new_logs,
                "progress": self._active_progress,
                "next_offset": total_seen,
                "elapsed": elapsed,
            }


TRAINER = TrainingManager()


def _resolve_user_path(raw_path: str) -> Path:
    if "\x00" in raw_path:
        raise ValueError("Path must not contain NUL bytes.")
    p = Path(os.path.expanduser(raw_path.strip() or "."))
    if not p.is_absolute():
        p = WORKSPACE_ROOT / p
    resolved = p.resolve()
    if RESTRICT_WORKSPACE:
        root_resolved = WORKSPACE_ROOT.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Path escapes workspace root ({root_resolved}): {raw_path}"
            ) from exc
    return resolved


def _validate_yaml_config_path(raw_path: str) -> Path:
    target = _resolve_user_path(raw_path)
    if target.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Config file must use a .yaml or .yml extension.")
    return target


def _parse_int_field(
    raw: Any, name: str, *, min_value: int | None = None, max_value: int | None = None
) -> int:
    """Parse an integer JSON field while explicitly rejecting booleans."""
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer, not a boolean.")
    if isinstance(raw, float) and not raw.is_integer():
        raise ValueError(f"{name} must be an integer, got {raw!r}.")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}.")
    return value


def _validate_cli_token(value: str, name: str) -> str:
    """Reject empty, option-like (leading '-'), or control-character CLI tokens."""
    token = value.strip()
    if not token:
        raise ValueError(f"{name} entries must be non-empty.")
    if token.startswith("-"):
        raise ValueError(f"{name} entry must not start with '-': {token!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in token):
        raise ValueError(f"{name} entry contains invalid control characters.")
    return token


_WORKSPACE_PATH_KEYS: frozenset[str] = frozenset(
    {
        "data_path",
        "val_data_path",
        "output_dir",
        "cache_dir",
        "resume",
        "constraint_file",
    }
)


def _validate_workspace_import_entry(entry: str) -> None:
    """Confine file-path entries in ``import_modules`` when ``RESTRICT_WORKSPACE`` is enabled."""
    if not RESTRICT_WORKSPACE:
        return
    token = entry.strip()
    if not token:
        return
    if (
        token.lower().endswith(".py")
        or "/" in token
        or "\\" in token
        or token.startswith((".", "~"))
    ):
        _resolve_user_path(token)


def _iter_raw_config_entries(
    config: dict[str, Any], parent_key: str = "", sep: str = "_"
) -> list[tuple[str, Any]]:
    """Flatten nested config mappings without dropping shadowed alias entries."""
    entries: list[tuple[str, Any]] = []
    for key, value in config.items():
        if key == "_metadata" or not isinstance(key, str):
            continue
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict) and not _is_preserved_mapping_key(new_key):
            entries.extend(_iter_raw_config_entries(value, new_key, sep))
        else:
            entries.append((new_key, value))
    return entries


def _iter_string_values(val: Any) -> list[str]:
    """Extract all non-empty string values from a scalar or nested sequence."""
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, (list, tuple)):
        out: list[str] = []
        for item in val:
            out.extend(_iter_string_values(item))
        return out
    return []


def _validate_workspace_config(config: dict[str, Any]) -> None:
    """Validate all path-bearing YAML config fields against ``WORKSPACE_ROOT``."""
    if not RESTRICT_WORKSPACE:
        return
    for raw_key, val in _iter_raw_config_entries(config):
        canon_key = _canonicalize_config_key(raw_key)
        if canon_key in _WORKSPACE_PATH_KEYS:
            for item in _iter_string_values(val):
                _resolve_user_path(item)
        elif canon_key == "import_modules":
            if isinstance(val, str) and val.strip():
                _validate_workspace_import_entry(val)
                for entry in val.split(","):
                    _validate_workspace_import_entry(entry)
            else:
                for entry in _iter_string_values(val):
                    _validate_workspace_import_entry(entry)


_MODEL_DISCOVERY_LOCK = threading.Lock()
_CACHED_REGISTERED_MODELS: list[dict[str, Any]] | None = None
_MODEL_DISCOVERY_ATTEMPTED = False

_BUILTIN_MODULE_DIMS: dict[str, list[str]] = {
    "wavedl.models.s4d": ["1D"],
    "wavedl.models.tcn": ["1D"],
    "wavedl.models.wavenet": ["1D"],
    "wavedl.models.resnet3d": ["3D"],
    "wavedl.models.vit": ["1D", "2D"],
    "wavedl.models.cnn": ["1D", "2D", "3D"],
    "wavedl.models.convnext": ["1D", "2D", "3D"],
    "wavedl.models.convnext_v2": ["1D", "2D", "3D"],
    "wavedl.models.densenet": ["1D", "2D", "3D"],
    "wavedl.models.resnet": ["1D", "2D", "3D"],
    "wavedl.models.unireplknet": ["1D", "2D", "3D"],
    "wavedl.models.unet": ["1D", "2D", "3D"],
    "wavedl.models.caformer": ["2D"],
    "wavedl.models.efficientnet": ["2D"],
    "wavedl.models.efficientnetv2": ["2D"],
    "wavedl.models.efficientvit": ["2D"],
    "wavedl.models.fastvit": ["2D"],
    "wavedl.models.maxvit": ["2D"],
    "wavedl.models.mobilenetv3": ["2D"],
    "wavedl.models.regnet": ["2D"],
    "wavedl.models.swin": ["2D"],
    "wavedl.models.inversionnet": ["2D"],
}


def _infer_model_dims(name: str, cls: type[Any]) -> list[str]:
    """Infer supported spatial dimensions without mislabeling 1D/3D/custom models as 2D."""
    supports_spatial = bool(getattr(cls, "supports_spatial_output", False))
    requires_spatial = bool(getattr(cls, "requires_spatial_output", False))
    supported_dims = getattr(cls, "supported_dims", None)
    dims: list[str] = []
    if supported_dims:
        dims = [f"{int(d)}D" for d in supported_dims]
    elif supports_spatial or requires_spatial or name.endswith("_pretrained"):
        dims = ["2D"]
    elif name.endswith("_1d"):
        dims = ["1D"]
    elif name.endswith("_3d"):
        dims = ["3D"]
    elif cls.__module__ == "wavedl.models.mamba":
        dims = ["1D"] if "1d" in name else ["2D"]
    elif cls.__module__ in _BUILTIN_MODULE_DIMS:
        dims = list(_BUILTIN_MODULE_DIMS[cls.__module__])

    if supports_spatial or requires_spatial:
        if "2D" not in dims:
            dims.append("2D")
        if "field" not in dims:
            dims.append("field")
    return dims


def _discover_registered_models() -> list[dict[str, Any]] | None:
    """Lazily query ``wavedl.models.registry`` if available in this environment."""
    global _CACHED_REGISTERED_MODELS, _MODEL_DISCOVERY_ATTEMPTED
    if _MODEL_DISCOVERY_ATTEMPTED:
        return _CACHED_REGISTERED_MODELS
    with _MODEL_DISCOVERY_LOCK:
        if _MODEL_DISCOVERY_ATTEMPTED:
            return _CACHED_REGISTERED_MODELS
        try:
            from wavedl.models import get_model, list_models

            discovered: list[dict[str, Any]] = []
            for name in sorted(list_models()):
                cls = get_model(name)
                supports_spatial = bool(getattr(cls, "supports_spatial_output", False))
                requires_spatial = bool(getattr(cls, "requires_spatial_output", False))
                discovered.append(
                    {
                        "name": name,
                        "dims": _infer_model_dims(name, cls),
                        "supports_spatial_output": supports_spatial,
                        "requires_spatial_output": requires_spatial,
                    }
                )
            _CACHED_REGISTERED_MODELS = discovered
        except Exception:
            _CACHED_REGISTERED_MODELS = None
        finally:
            _MODEL_DISCOVERY_ATTEMPTED = True
        return _CACHED_REGISTERED_MODELS


_VALID_PLOT_FORMATS = frozenset({"png", "pdf", "svg", "eps", "tiff"})


class WaveDLGUIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the WaveDL GUI."""

    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_security_headers(self, *, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_html:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'",
            )

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers(is_html=False)
        self.end_headers()
        self.wfile.write(body)

    def _server_host_port(self) -> tuple[str, int]:
        addr = self.server.server_address
        if isinstance(addr, tuple) and len(addr) >= 2:
            return str(addr[0]), int(addr[1])
        return "", 0

    def _allowed_hosts(self) -> set[str]:
        raw_host, _ = self._server_host_port()
        bound = raw_host.strip("[]").lower()
        allowed = {"127.0.0.1", "localhost", "::1"}
        if bound not in ("0.0.0.0", "::", ""):
            allowed.add(bound)
        extra = getattr(self.server, "extra_allowed_hosts", ALLOWED_HOSTS)
        if extra:
            allowed.update(str(h).strip("[]").lower() for h in extra if h)
        return allowed

    def _validate_request(
        self, *, require_json: bool, require_token: bool = False
    ) -> bool:
        """Protect HTTP server against DNS rebinding, CSRF, and unauthenticated API access."""
        allowed_hosts = self._allowed_hosts()
        loopback_hosts = {"127.0.0.1", "localhost", "::1"}
        _, server_port = self._server_host_port()
        host_header = self.headers.get("Host")
        parsed_host: str | None = None
        host_port: int | None = None
        if host_header:
            try:
                host_parts = urllib.parse.urlsplit(f"//{host_header}")
                if (
                    host_parts.username is not None
                    or host_parts.password is not None
                    or host_parts.path
                    or host_parts.query
                    or host_parts.fragment
                ):
                    raise ValueError("Host header must contain only host[:port].")
                parsed_host = host_parts.hostname
                host_port = host_parts.port
            except ValueError:
                self._send_json(
                    {"error": "Malformed Host header."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return False
            if parsed_host is None or parsed_host.lower() not in allowed_hosts:
                self._send_json(
                    {"error": "Forbidden Host header."},
                    status=HTTPStatus.FORBIDDEN,
                )
                return False

        if require_json:
            origin = self.headers.get("Origin")
            if origin:
                try:
                    origin_parts = urllib.parse.urlsplit(origin)
                    origin_host = origin_parts.hostname
                    origin_port = origin_parts.port
                except ValueError:
                    self._send_json(
                        {"error": "Cross-origin POST request blocked."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                if origin_host is None:
                    self._send_json(
                        {"error": "Cross-origin POST request blocked."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                origin_lc = origin_host.lower()
                if origin_lc not in allowed_hosts:
                    self._send_json(
                        {"error": "Cross-origin POST request blocked."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                if origin_port is None:
                    origin_port = 443 if origin_parts.scheme == "https" else 80
                expected_port = host_port if host_port is not None else server_port
                if origin_port != expected_port:
                    self._send_json(
                        {"error": "Cross-origin POST request blocked."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                if parsed_host is not None:
                    host_lc = parsed_host.lower()
                    both_loopback = (
                        origin_lc in loopback_hosts and host_lc in loopback_hosts
                    )
                    if not both_loopback and origin_lc != host_lc:
                        self._send_json(
                            {"error": "Cross-origin POST request blocked."},
                            status=HTTPStatus.FORBIDDEN,
                        )
                        return False

            fetch_site = self.headers.get("Sec-Fetch-Site", "").strip().lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                self._send_json(
                    {"error": "Cross-site POST request blocked."},
                    status=HTTPStatus.FORBIDDEN,
                )
                return False

            ctype = (
                self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            )
            if ctype != "application/json":
                self._send_json(
                    {"error": "Content-Type must be application/json."},
                    status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return False

        # Unconditionally require per-session token on all POST routes and protected API GET routes
        if require_json or require_token:
            req_token = self.headers.get("X-WaveDL-Token", "")
            if not hmac.compare_digest(req_token, SESSION_TOKEN):
                self._send_json(
                    {"error": "Invalid or missing session token."},
                    status=HTTPStatus.FORBIDDEN,
                )
                return False

        return True

    def _read_json(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        length = int(raw_len)
        if length < 0:
            raise ValueError("Negative Content-Length header.")
        if length > MAX_JSON_PAYLOAD_BYTES:
            raise _PayloadTooLargeError(
                f"Payload exceeds maximum allowed size ({MAX_JSON_PAYLOAD_BYTES} bytes)."
            )
        raw = self.rfile.read(length) if length > 0 else b"{}"
        loaded = json.loads(raw.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("JSON body must be an object.")
        return loaded

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        is_api = route.startswith("/api/")
        if not self._validate_request(require_json=False, require_token=is_api):
            return

        if route in ("/", "/index.html") or route in STATIC_ASSETS:
            if route in STATIC_ASSETS:
                filename, content_type = STATIC_ASSETS[route]
                content = _read_gui_file(filename)
            else:
                content_type = "text/html; charset=utf-8"
                is_remote = bool(getattr(self.server, "allow_remote", ALLOW_REMOTE))
                content = _read_index_html(embed_token=not is_remote)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(is_html=route not in STATIC_ASSETS)
            self.end_headers()
            self.wfile.write(content)
            return

        if route == "/api/check_path":
            raw_path = query.get("path", [""])[0].strip()
            if not raw_path:
                self._send_json({"exists": False, "is_file": False, "is_dir": False})
                return
            try:
                target = _resolve_user_path(raw_path)
                exists = target.exists()
                is_file = target.is_file()
                is_dir = target.is_dir()
                size_mb = None
                if is_file:
                    try:
                        size_mb = round(target.stat().st_size / (1024 * 1024), 2)
                    except OSError:
                        size_mb = None
            except (ValueError, OSError) as exc:
                self._send_json(
                    {"error": f"Invalid path: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            self._send_json(
                {
                    "exists": exists,
                    "is_file": is_file,
                    "is_dir": is_dir,
                    "resolved_path": str(target),
                    "size_mb": size_mb,
                }
            )
            return

        if route == "/api/info":
            rel_default = os.path.relpath(DEFAULT_CONFIG_PATH, WORKSPACE_ROOT)
            self._send_json(
                {
                    "workspace_root": str(WORKSPACE_ROOT),
                    "default_config": rel_default,
                    "has_default_config": DEFAULT_CONFIG_PATH.is_file(),
                    "restrict_workspace": RESTRICT_WORKSPACE,
                }
            )
            return

        if route == "/api/models":
            self._send_json({"models": _discover_registered_models()})
            return

        if route == "/api/config":
            raw_path = query.get("path", ["config.yaml"])[0]
            try:
                target = _validate_yaml_config_path(raw_path)
            except (ValueError, OSError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if not target.is_file():
                self._send_json(
                    {"error": f"Config file not found: {raw_path}"},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            try:
                if target.stat().st_size > MAX_JSON_PAYLOAD_BYTES:
                    self._send_json(
                        {
                            "error": f"Config file exceeds maximum size ({MAX_JSON_PAYLOAD_BYTES} bytes)."
                        },
                        status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    )
                    return
                raw_text = target.read_text(encoding="utf-8")
                loaded = parse_yaml_text(raw_text)
                flat = _flatten_config(loaded)
                self._send_json(
                    {
                        "path": raw_path,
                        "resolved_path": str(target),
                        "config": flat,
                        "raw_yaml": raw_text,
                    }
                )
            except Exception as exc:
                self._send_json(
                    {"error": f"Failed to load YAML: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return

        if route == "/api/browse":
            raw_dir = query.get("dir", [str(WORKSPACE_ROOT)])[0]
            try:
                target_dir = _resolve_user_path(raw_dir)
                if target_dir.is_file():
                    target_dir = target_dir.parent
                if not target_dir.is_dir():
                    target_dir = WORKSPACE_ROOT.resolve()
            except (ValueError, OSError) as exc:
                self._send_json(
                    {"error": f"Invalid directory path: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            entries: list[dict[str, Any]] = []
            try:
                raw_items = list(target_dir.iterdir())
            except OSError:
                raw_items = []

            classified: list[tuple[bool, str, Path]] = []
            for item in raw_items:
                if item.name.startswith("."):
                    continue
                try:
                    is_dir = item.is_dir()
                except OSError:
                    continue
                classified.append((is_dir, item.name.lower(), item))

            classified.sort(key=lambda entry: (not entry[0], entry[1]))
            for is_dir, _, item in classified:
                try:
                    rel = os.path.relpath(item, WORKSPACE_ROOT)
                    display_path = str(item) if rel.startswith("..") else rel
                except ValueError:
                    display_path = str(item)
                entries.append(
                    {
                        "name": item.name,
                        "is_dir": is_dir,
                        "path": display_path,
                        "abs_path": str(item),
                    }
                )

            parent: str | None = None
            if target_dir.parent != target_dir:
                if not RESTRICT_WORKSPACE:
                    parent = str(target_dir.parent)
                else:
                    try:
                        target_dir.parent.relative_to(WORKSPACE_ROOT.resolve())
                        parent = str(target_dir.parent)
                    except ValueError:
                        parent = None

            self._send_json(
                {
                    "current_dir": str(target_dir),
                    "parent_dir": parent,
                    "workspace_root": str(WORKSPACE_ROOT),
                    "entries": entries,
                }
            )
            return

        if route == "/api/train/status":
            try:
                offset = int(query.get("offset", ["0"])[0])
            except ValueError:
                self._send_json(
                    {"error": "Invalid offset query parameter."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            self._send_json(TRAINER.status(offset))
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._validate_request(require_json=True):
            return
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        try:
            payload = self._read_json()
        except _PayloadTooLargeError as exc:
            self._send_json(
                {"error": str(exc)},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return
        except Exception as exc:
            self._send_json(
                {"error": f"Invalid JSON body: {exc}"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        if route == "/api/config/parse":
            parse_raw_yaml = str(payload.get("raw_yaml") or "")
            try:
                loaded = parse_yaml_text(parse_raw_yaml)
                self._send_json({"config": _flatten_config(loaded)})
            except Exception as exc:
                self._send_json(
                    {"error": f"Invalid YAML: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return

        if route == "/api/config":
            raw_path = str(payload.get("path") or "config.yaml").strip()
            cfg = payload.get("config")
            cfg_raw_yaml = payload.get("raw_yaml")

            try:
                target = _validate_yaml_config_path(raw_path)
                if isinstance(cfg_raw_yaml, str) and cfg_raw_yaml.strip():
                    parsed_cfg = parse_yaml_text(cfg_raw_yaml)
                    _validate_workspace_config(parsed_cfg)
                    saved_yaml = cfg_raw_yaml
                elif isinstance(cfg, dict):
                    _validate_workspace_config(cfg)
                    saved_yaml = format_config_yaml(cfg)
                    parsed_cfg = parse_yaml_text(saved_yaml)
                    _validate_workspace_config(parsed_cfg)
                else:
                    raise ValueError("Either 'config' or 'raw_yaml' must be provided.")

                with TRAINER._start_lock:
                    target = _validate_yaml_config_path(raw_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(saved_yaml, encoding="utf-8")
                self._send_json(
                    {
                        "ok": True,
                        "path": raw_path,
                        "resolved_path": str(target),
                        "yaml": saved_yaml,
                    }
                )
            except Exception as exc:
                self._send_json(
                    {"error": f"Failed to save config: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return

        if route == "/api/train/start":
            raw_path = str(payload.get("path") or "config.yaml").strip()
            cfg = payload.get("config")
            train_raw_yaml = payload.get("raw_yaml")
            num_gpus = payload.get("num_gpus")

            try:
                target = _validate_yaml_config_path(raw_path)
                if TRAINER.is_running():
                    raise RuntimeError("Another WaveDL job is already running.")

                parsed_gpus: int | None = None
                if num_gpus is not None and str(num_gpus).strip() != "":
                    gpu_val = _parse_int_field(num_gpus, "num_gpus", min_value=0)
                    if gpu_val > 0:
                        parsed_gpus = gpu_val

                train_yaml_text: str | None
                if "raw_yaml" in payload and train_raw_yaml is not None:
                    if (
                        not isinstance(train_raw_yaml, str)
                        or not train_raw_yaml.strip()
                    ):
                        raise ValueError("raw_yaml must be a non-empty YAML document.")
                    parsed_cfg = parse_yaml_text(train_raw_yaml)
                    _validate_workspace_config(parsed_cfg)
                    train_yaml_text = train_raw_yaml
                elif isinstance(cfg, dict):
                    _validate_workspace_config(cfg)
                    train_yaml_text = format_config_yaml(cfg)
                    parsed_cfg = parse_yaml_text(train_yaml_text)
                    _validate_workspace_config(parsed_cfg)
                else:
                    # On-disk config validation happens atomically inside
                    # TRAINER.start() under TRAINER._start_lock to close TOCTOU.
                    train_yaml_text = None

                status = TRAINER.start(
                    config_path=target,
                    num_gpus=parsed_gpus,
                    yaml_text=train_yaml_text,
                )
                self._send_json(status)
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return

        if route == "/api/test/start":
            mode = payload.get("mode")
            fields = {
                "checkpoint": (
                    "Checkpoint folder",
                    "Train a model first, or browse to an existing best_checkpoint.",
                ),
                "data_path": ("Test data file", "Check the path or use Browse."),
            }
            try:
                if mode not in TEST_MODE_ARGS:
                    raise ValueError(f"Unknown mode: {mode!r}")
                cmd = _resolve_wavedl_command("wavedl-test", "wavedl.test")
                for key, (label, hint) in fields.items():
                    raw = str(payload.get(key) or "").strip()
                    if not raw:
                        raise ValueError(f"{label} is required.")
                    path = _resolve_user_path(raw)
                    if not path.exists():
                        raise ValueError(f"{label} not found: {raw}. {hint}")
                    cmd += [f"--{key}", str(path)]
                output_dir = str(payload.get("output_dir") or "").strip()
                cmd += [
                    "--output_dir",
                    str(_resolve_user_path(output_dir or "test_results")),
                ]
                import_modules = payload.get("import_modules")
                if isinstance(import_modules, list):
                    clean_mods = []
                    for m in import_modules:
                        if not str(m).strip():
                            continue
                        token = _validate_cli_token(str(m), "import_modules")
                        _validate_workspace_import_entry(token)
                        clean_mods.append(token)
                    if clean_mods:
                        cmd += ["--import", *clean_mods]
                if payload.get("allow_pickle") is True:
                    cmd.append("--allow_pickle")
                if payload.get("no_tf32") is True:
                    cmd.append("--no_tf32")
                if payload.get("no_denorm") is True:
                    cmd.append("--no_denorm")
                raw_ic = payload.get("input_channels")
                if raw_ic is not None and str(raw_ic).strip() != "":
                    ic = _parse_int_field(raw_ic, "input_channels", min_value=1)
                    cmd += ["--input_channels", str(ic)]
                raw_bs = payload.get("batch_size")
                if raw_bs is not None and str(raw_bs).strip() != "":
                    bs = _parse_int_field(raw_bs, "batch_size", min_value=1)
                    cmd += ["--batch_size", str(bs)]
                raw_opset = payload.get("export_opset")
                if raw_opset is not None and str(raw_opset).strip() != "":
                    opset = _parse_int_field(
                        raw_opset, "export_opset", min_value=11, max_value=20
                    )
                    cmd += ["--export_opset", str(opset)]
                plot_format = str(payload.get("plot_format") or "").strip().lower()
                if plot_format:
                    if plot_format not in _VALID_PLOT_FORMATS:
                        raise ValueError(
                            f"plot_format must be one of {sorted(_VALID_PLOT_FORMATS)}."
                        )
                    cmd += ["--plot_format", plot_format]
                for opt_key in ("input_key", "output_key"):
                    opt_val = str(payload.get(opt_key) or "").strip()
                    if opt_val:
                        cmd += [
                            f"--{opt_key}",
                            _validate_cli_token(opt_val, opt_key),
                        ]
                param_names = payload.get("param_names")
                if isinstance(param_names, list):
                    clean_params = [
                        _validate_cli_token(str(p), "param_names")
                        for p in param_names
                        if str(p).strip()
                    ]
                    if clean_params:
                        cmd += ["--param_names", *clean_params]
                self._send_json(TRAINER.run(cmd + TEST_MODE_ARGS[mode]))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if route == "/api/train/stop":
            try:
                self._send_json(TRAINER.stop())
            except Exception as exc:
                self._send_json(
                    {"error": f"Failed to stop job: {exc}"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def _socket_family_for_host(host: str) -> socket.AddressFamily:
    clean_host = host.strip("[]")
    if ":" in clean_host:
        return socket.AF_INET6
    try:
        infos = socket.getaddrinfo(clean_host, None, type=socket.SOCK_STREAM)
        if infos:
            return infos[0][0]
    except OSError:
        pass
    return socket.AF_INET


def _find_free_port(host: str, preferred_port: int) -> int:
    clean_host = host.strip("[]")
    family = _socket_family_for_host(clean_host)
    for port in range(preferred_port, min(preferred_port + 50, 65536)):
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((clean_host, port))
                return port
            except OSError:
                continue
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((clean_host, 0))
        return int(sock.getsockname()[1])


def _parse_allowed_hosts(raw: str) -> set[str]:
    """Parse comma-separated hostnames/IPs (including IPv6) for ``--allowed-hosts``."""
    hosts: set[str] = set()
    for entry in raw.split(","):
        cleaned = entry.strip()
        if not cleaned:
            continue
        unbracketed = (
            cleaned[1:-1]
            if cleaned.startswith("[") and cleaned.endswith("]")
            else cleaned
        )
        try:
            ip_obj = ipaddress.ip_address(unbracketed)
        except ValueError:
            ip_obj = None
        if ip_obj is not None:
            hosts.add(str(ip_obj).lower())
            hosts.add(unbracketed.lower())
            continue
        try:
            parts = urllib.parse.urlsplit(f"//{cleaned}")
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            hostname = None
            port = None
        if (
            not hostname
            or port is not None
            or ":" in cleaned
            or parts.username is not None
            or parts.password is not None
            or parts.path
            or parts.query
            or parts.fragment
        ):
            raise ValueError(f"Invalid hostname or IP in --allowed-hosts: {cleaned!r}")
        hosts.add(hostname.lower())
    return hosts


def main() -> int:
    global WORKSPACE_ROOT, DEFAULT_CONFIG_PATH, RESTRICT_WORKSPACE
    global ALLOW_REMOTE, ALLOWED_HOSTS

    parser = argparse.ArgumentParser(
        description="WaveDL Lightweight Web GUI (Config Builder, Training, Test & Export)"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Preferred port to bind (default: 7860)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on launch",
    )
    parser.add_argument(
        "--restrict-workspace",
        action="store_true",
        help="Restrict file browsing, YAML reads/writes, and job paths to the launch workspace directory",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help=(
            "Explicitly acknowledge binding to a non-loopback --host interface "
            "(prints a session token on startup instead of embedding it in HTML; "
            "note that API access allows arbitrary code execution via import_modules, "
            "constraint_file, or allow_pickle; prefer SSH port forwarding with default --host 127.0.0.1)"
        ),
    )
    parser.add_argument(
        "--allowed-hosts",
        default="",
        help=(
            "Comma-separated hostnames or IPs allowed in Host/Origin headers "
            "(required when binding wildcard hosts 0.0.0.0 or :: with --allow-remote)"
        ),
    )
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error(f"--port must be between 1 and 65535, got {args.port}.")

    WORKSPACE_ROOT = Path.cwd().resolve()
    DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "config.yaml"
    RESTRICT_WORKSPACE = bool(args.restrict_workspace)
    ALLOW_REMOTE = bool(args.allow_remote)
    bind_host = args.host.strip("[]")
    is_loopback = bind_host.lower() in ("127.0.0.1", "localhost", "::1")
    is_wildcard = bind_host in ("0.0.0.0", "::", "")
    if not is_loopback and not args.allow_remote:
        parser.error(
            f"Refusing to bind non-loopback host {args.host!r} without --allow-remote. "
            "Anyone who obtains API access on a non-loopback listener can read/write YAML "
            "configs and execute arbitrary code (via import_modules, constraint_file, or "
            "allow_pickle). Prefer SSH port forwarding with default --host 127.0.0.1, or "
            "pass --allow-remote to acknowledge."
        )
    try:
        extra_allowed = _parse_allowed_hosts(args.allowed_hosts)
    except ValueError as exc:
        parser.error(str(exc))
    if is_wildcard and not extra_allowed:
        parser.error(
            f"Binding wildcard host {args.host!r} requires explicit --allowed-hosts "
            "(comma-separated hostnames or IPs, e.g., --allowed-hosts 192.168.1.50,myhost.local) "
            "to prevent DNS rebinding attacks."
        )

    configured_hosts: set[str] = {"127.0.0.1", "localhost", "::1"}
    configured_hosts.update(extra_allowed)
    if not is_wildcard and bind_host:
        configured_hosts.add(bind_host.lower())
        with contextlib.suppress(OSError):
            fqdn = socket.getfqdn(bind_host).strip("[]").lower()
            if fqdn:
                configured_hosts.add(fqdn)
    ALLOWED_HOSTS = configured_hosts

    family = _socket_family_for_host(bind_host)
    port = _find_free_port(bind_host, args.port)

    class _BoundThreadingHTTPServer(ThreadingHTTPServer):
        address_family = family
        allow_remote = ALLOW_REMOTE
        extra_allowed_hosts = frozenset(configured_hosts)

    server = _BoundThreadingHTTPServer((bind_host, port), WaveDLGUIHandler)
    if bind_host == "0.0.0.0":
        browser_host = "127.0.0.1"
    elif bind_host == "::":
        browser_host = "[::1]"
    elif ":" in bind_host:
        browser_host = f"[{bind_host}]"
    else:
        browser_host = bind_host
    url = f"http://{browser_host}:{server.server_port}"
    print("=" * 60)
    print(f"  WaveDL GUI running at: {url}")
    print(f"  Workspace root:        {WORKSPACE_ROOT}")
    if RESTRICT_WORKSPACE:
        print("  Workspace confinement: ENABLED (--restrict-workspace)")
    if ALLOW_REMOTE:
        print(f"  Session token:         {SESSION_TOKEN}")
        print("  Allowed hosts:         " + ", ".join(sorted(configured_hosts)))
        print(
            "  WARNING: Remote mode enabled. The session token is NOT embedded in\n"
            "           HTML — paste the token above when prompted in the browser.\n"
            "           API access permits arbitrary code execution via import_modules,\n"
            "           constraint_file, or allow_pickle. Prefer SSH port forwarding\n"
            "           with default --host 127.0.0.1."
        )
    print("  Press Ctrl+C to stop the server.")
    print("=" * 60)

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    shutdown_started = threading.Event()
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = None
    prev_sighup = None

    def _handle_shutdown_signal(_signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    if is_main_thread:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_shutdown_signal)
        if sys.platform != "win32" and hasattr(signal, "SIGHUP"):
            prev_sighup = signal.signal(signal.SIGHUP, _handle_shutdown_signal)

    try:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down WaveDL GUI...")
        finally:
            try:
                if TRAINER.is_running():
                    TRAINER.stop()
            finally:
                server.server_close()
    finally:
        if is_main_thread:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if (
                prev_sighup is not None
                and sys.platform != "win32"
                and hasattr(signal, "SIGHUP")
            ):
                signal.signal(signal.SIGHUP, prev_sighup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
