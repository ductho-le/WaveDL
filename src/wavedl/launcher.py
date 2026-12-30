#!/usr/bin/env python
"""
WaveDL Training Launcher.

This module provides a universal training launcher that wraps accelerate
for distributed training. It works seamlessly on both:
- Local machines (uses standard cache locations)
- HPC clusters (uses local caching, offline WandB)

The environment is auto-detected based on scheduler variables (SLURM, PBS, etc.)
and home directory writability.

Usage:
    # Local machine or HPC - same command!
    wavedl-train --model cnn --data_path train.npz --output_dir results

    # Multi-GPU is automatic (uses all available GPUs)
    wavedl-train --model resnet18 --data_path train.npz --num_gpus 4

Example SLURM script:
    #!/bin/bash
    #SBATCH --nodes=1
    #SBATCH --gpus-per-node=4
    #SBATCH --time=12:00:00

    wavedl-train --model cnn --data_path /scratch/data.npz --compile

Author: Ductho Le (ductho.le@outlook.com)
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any


_ORIG_SUBPROCESS_RUN = subprocess.run


class _TerminationSignal(BaseException):
    """Internal control-flow exception raised when SIGTERM arrives."""


class _WindowsJobObject:
    """Best-effort Win32 Job Object for reliable process-tree teardown."""

    def __init__(self) -> None:
        self._handle: int | None = None
        self._k32: Any = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _IoCounters(ctypes.Structure):
                _fields_ = (
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                )

            class _BasicLimitInfo(ctypes.Structure):
                _fields_ = (
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wt.DWORD),
                    ("SchedulingClass", wt.DWORD),
                )

            class _ExtendedLimitInfo(ctypes.Structure):
                _fields_ = (
                    ("BasicLimitInformation", _BasicLimitInfo),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                )

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
            k32.CreateJobObjectW.restype = wt.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wt.HANDLE,
                ctypes.c_int,
                wt.LPVOID,
                wt.DWORD,
            ]
            k32.SetInformationJobObject.restype = wt.BOOL
            k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            k32.AssignProcessToJobObject.restype = wt.BOOL
            k32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
            k32.TerminateJobObject.restype = wt.BOOL
            k32.CloseHandle.argtypes = [wt.HANDLE]
            k32.CloseHandle.restype = wt.BOOL

            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _ExtendedLimitInfo()
            info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(
                handle, 9, ctypes.byref(info), ctypes.sizeof(info)
            ):
                k32.CloseHandle(handle)
                return
            self._k32 = k32
            self._handle = int(handle)
        except Exception:
            self._handle = None

    def assign(self, proc: subprocess.Popen) -> bool:
        if self._handle is None:
            return False
        proc_handle = getattr(proc, "_handle", None)
        if not isinstance(proc_handle, int):
            return False
        try:
            return bool(self._k32.AssignProcessToJobObject(self._handle, proc_handle))
        except Exception:
            return False

    def terminate(self, exit_code: int = 1) -> bool:
        if self._handle is None:
            return False
        try:
            return bool(self._k32.TerminateJobObject(self._handle, exit_code))
        except Exception:
            return False

    def close(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            self._k32.CloseHandle(handle)
        except Exception:
            pass


def _posix_descendant_pids(root_pid: int) -> list[int]:
    """Return descendant PIDs of ``root_pid`` on POSIX (best-effort)."""
    children_map: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat.rfind(")")
                if rparen == -1:
                    continue
                fields = stat[rparen + 2 :].split()
                if len(fields) >= 2:
                    pid = int(entry.name)
                    ppid = int(fields[1])
                    children_map.setdefault(ppid, []).append(pid)
            except (OSError, ValueError):
                continue
    else:
        try:
            out = _ORIG_SUBPROCESS_RUN(
                ["ps", "-eo", "pid=,ppid="],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    children_map.setdefault(int(parts[1]), []).append(int(parts[0]))
        except (OSError, subprocess.SubprocessError):
            return []

    descendants: list[int] = []
    queue = list(children_map.get(root_pid, ()))
    seen = {root_pid}
    while queue:
        pid = queue.pop(0)
        if pid in seen:
            continue
        seen.add(pid)
        descendants.append(pid)
        queue.extend(children_map.get(pid, ()))
    return descendants


def _terminate_process_tree(
    proc: subprocess.Popen,
    *,
    force: bool,
    job: _WindowsJobObject | None = None,
) -> None:
    """Terminate or force-kill ``proc`` and all of its descendants."""
    pid = getattr(proc, "pid", None)
    if sys.platform == "win32":
        terminated_via_job = job is not None and job.terminate()
        if (not terminated_via_job or proc.poll() is None) and isinstance(pid, int):
            try:
                _ORIG_SUBPROCESS_RUN(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        return

    sig = signal.SIGKILL if force else signal.SIGTERM
    if isinstance(pid, int):
        descendants = _posix_descendant_pids(pid)
        my_pgrp = os.getpgrp()
        signaled_pgids: set[int] = set()
        for target_pid in (pid, *descendants):
            try:
                pgid = os.getpgid(target_pid)
            except OSError:
                pgid = my_pgrp
            if pgid != my_pgrp and pgid not in signaled_pgids:
                signaled_pgids.add(pgid)
                try:
                    os.killpg(pgid, sig)
                except OSError:
                    pass
        for target_pid in (*reversed(descendants), pid):
            try:
                os.kill(target_pid, sig)
            except OSError:
                pass
    if proc.poll() is None:
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
        except OSError:
            pass


def detect_gpus() -> int:
    """Auto-detect available GPUs using nvidia-smi."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [
            value.strip()
            for value in visible.split(",")
            if value.strip() and value.strip() != "-1"
        ]
        return max(1, len(devices))
    if shutil.which("nvidia-smi") is None:
        print("Warning: nvidia-smi not found, defaulting to NUM_GPUS=1")
        return 1

    try:
        result = subprocess.run(
            ["nvidia-smi", "--list-gpus"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        gpu_lines = [
            line for line in result.stdout.splitlines() if line.startswith("GPU ")
        ]
        gpu_count = len(gpu_lines)
        if gpu_count > 0:
            print(f"Auto-detected {gpu_count} GPU(s)")
            return gpu_count
    except (subprocess.SubprocessError, OSError):
        pass

    print("Warning: No GPUs detected, defaulting to NUM_GPUS=1")
    return 1


def is_hpc_environment() -> bool:
    """Detect if running on an HPC cluster.

    Checks for:
    1. Common HPC scheduler environment variables (SLURM, PBS, LSF, SGE, Cobalt)
    2. Non-writable home directory (common on HPC systems)

    Returns:
        True if HPC environment detected, False otherwise.
    """
    # Check for common HPC scheduler environment variables
    hpc_indicators = [
        "SLURM_JOB_ID",  # SLURM
        "PBS_JOBID",  # PBS/Torque
        "LSB_JOBID",  # LSF
        "SGE_TASK_ID",  # Sun Grid Engine
        "COBALT_JOBID",  # Cobalt
    ]
    if any(var in os.environ for var in hpc_indicators):
        return True

    # Check if home directory is not writable (common on HPC)
    home = os.path.expanduser("~")
    return not os.access(home, os.W_OK)


def _ensure_cache_dir(env_var: str, default_path: str) -> None:
    """Set ``env_var`` if unset and ensure its directory exists with /tmp fallback."""
    os.environ.setdefault(env_var, default_path)
    try:
        Path(os.environ[env_var]).mkdir(parents=True, exist_ok=True)
    except OSError:
        uid = os.getuid() if hasattr(os, "getuid") else "user"
        fallback = (
            Path(tempfile.gettempdir())
            / f"wavedl_cache_{uid}"
            / Path(default_path).name.lstrip(".")
        )
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ[env_var] = str(fallback)


def setup_environment() -> None:
    """Configure environment for HPC or local machine.

    Automatically detects the environment and configures accordingly:
    - HPC: Uses CWD-based caching, offline WandB (compute nodes lack internet)
    - Local: Uses standard cache locations (~/.cache), doesn't override WandB
    """
    is_hpc = is_hpc_environment()

    if is_hpc:
        # HPC: use CWD-based caching (compute nodes lack internet)
        cache_base = os.getcwd()

        # TORCH_HOME set to CWD - compute nodes need pre-cached weights
        _ensure_cache_dir("TORCH_HOME", f"{cache_base}/.torch_cache")

        # HuggingFace Hub cache (timm downloads pretrained weights from HF Hub)
        _ensure_cache_dir("HF_HOME", f"{cache_base}/.hf_cache")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # No HTTP on compute nodes

        # Triton/Inductor caches - prevents permission errors with --compile
        _ensure_cache_dir("TRITON_CACHE_DIR", f"{cache_base}/.triton_cache")
        _ensure_cache_dir("TORCHINDUCTOR_CACHE_DIR", f"{cache_base}/.inductor_cache")

        # Matplotlib/fontconfig caches - always redirect on HPC
        # Even with a writable home, ~/.cache/matplotlib/tex.cache often has
        # permission issues on compute nodes (shared filesystems, quotas).
        _ensure_cache_dir("MPLCONFIGDIR", f"{cache_base}/.matplotlib")
        _ensure_cache_dir("FONTCONFIG_CACHE", f"{cache_base}/.fontconfig")

        # XDG cache only if home is not writable
        home = os.path.expanduser("~")
        home_writable = os.access(home, os.W_OK)
        if not home_writable:
            _ensure_cache_dir("XDG_CACHE_HOME", f"{cache_base}/.cache")

        # WandB configuration (offline by default for HPC)
        os.environ.setdefault("WANDB_MODE", "offline")
        _ensure_cache_dir("WANDB_DIR", f"{cache_base}/.wandb")
        _ensure_cache_dir("WANDB_CACHE_DIR", f"{cache_base}/.wandb_cache")
        _ensure_cache_dir("WANDB_CONFIG_DIR", f"{cache_base}/.wandb_config")

        print("🖥️  HPC environment detected - using local caching")
    else:
        # Local machine: use standard locations, don't override user settings
        # TORCH_HOME defaults to ~/.cache/torch (PyTorch default)
        # WANDB_MODE defaults to online (WandB default)
        print("💻 Local environment detected - using standard cache locations")


def handle_fast_path_args() -> int | None:
    """Handle utility flags that don't need accelerate launch.

    Returns:
        Exit code if handled (0 for success), None if should continue to full launch.
    """
    # --list_models: print models and exit immediately
    if "--list_models" in sys.argv[1:]:
        from wavedl.utils import setup_hpc_cache_dirs

        setup_hpc_cache_dirs()
        from wavedl.models import get_model, import_model_modules, list_models

        import_parser = argparse.ArgumentParser(add_help=False)
        import_parser.add_argument(
            "--import", dest="import_modules", nargs="+", default=[]
        )
        import_args, _ = import_parser.parse_known_args(sys.argv[1:])
        import_model_modules(import_args.import_modules)

        print("Available models (output contract):")
        for name in list_models():
            model_class = get_model(name)
            supports_field = getattr(model_class, "supports_spatial_output", False)
            requires_field = getattr(model_class, "requires_spatial_output", False)
            if requires_field:
                output_contract = "dense 2D field"
            elif supports_field:
                output_contract = "vector + dense 2D field"
            else:
                output_contract = "vector"
            print(f"  {name:<32} {output_contract}")
        return 0

    return None  # Continue to full launch


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse launcher-specific arguments, pass remaining to wavedl.train."""
    parser = argparse.ArgumentParser(
        description="WaveDL Training Launcher (works on local machines and HPC clusters)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training (auto-detects GPUs and environment)
  wavedl-train --model cnn --data_path train.npz --output_dir results

  # Specify GPU count explicitly
  wavedl-train --model cnn --data_path train.npz --num_gpus 4

  # Full configuration
  wavedl-train --model resnet18 --data_path train.npz --batch_size 256 \\
               --lr 1e-3 --epochs 100 --compile --output_dir ./results

  # List available models
  wavedl-train --list_models

Environment Detection:
  The launcher automatically detects your environment:
  - HPC (SLURM, PBS, etc.): Uses local caching, offline WandB
  - Local machine: Uses standard cache locations (~/.cache)

For full training options, see: python -m wavedl.train --help
""",
    )

    # HPC-specific arguments
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: auto-detect)",
    )
    parser.add_argument(
        "--num_machines",
        type=int,
        default=1,
        help="Number of machines for multi-node training (default: 1)",
    )
    parser.add_argument(
        "--machine_rank",
        type=int,
        default=0,
        help="Rank of this machine in multi-node setup (default: 0)",
    )
    parser.add_argument(
        "--main_process_ip",
        type=str,
        default=None,
        help="IP address of the main process for multi-node training",
    )
    parser.add_argument(
        "--main_process_port",
        type=int,
        default=None,
        help="Port for multi-node communication (default: accelerate auto-selects)",
    )
    parser.add_argument(
        "--mixed_precision",
        "--precision",
        type=str,
        choices=["bf16", "fp16", "no"],
        default="bf16",
        help="Mixed precision mode (default: bf16)",
    )
    parser.add_argument(
        "--dynamo_backend",
        type=str,
        default="no",
        help="PyTorch dynamo backend (default: no)",
    )

    # Parse known args, pass rest to wavedl.train
    args, remaining = parser.parse_known_args()
    if args.num_gpus is not None and args.num_gpus < 1:
        parser.error("--num_gpus must be >= 1.")
    if args.num_machines < 1 or not 0 <= args.machine_rank < args.num_machines:
        parser.error(
            "--num_machines must be positive and --machine_rank must be within its range."
        )
    if args.num_machines > 1 and not args.main_process_ip:
        parser.error("--main_process_ip is required for multi-node training.")
    if args.main_process_port is not None and not 1 <= args.main_process_port <= 65535:
        parser.error("--main_process_port must be between 1 and 65535.")
    return args, remaining


def print_summary(
    exit_code: int, wandb_enabled: bool, wandb_mode: str, wandb_dir: str
) -> None:
    """Print post-training summary and instructions."""
    print()
    print("=" * 40)

    if exit_code == 0:
        print("✅ Training completed successfully!")
        print("=" * 40)

        # Only show WandB sync instructions if user enabled wandb
        if wandb_enabled and wandb_mode == "offline":
            print()
            print("📊 WandB Sync Instructions:")
            print("   From the login node, run:")
            print(f"   wandb sync {wandb_dir}/wandb/offline-run-*")
            print()
            print("   This will upload your training logs to wandb.ai")
    else:
        print(f"❌ Training failed with exit code: {exit_code}")
        print("=" * 40)
        print()
        print("Common issues:")
        print("  - Missing data file (check --data_path)")
        print("  - Insufficient GPU memory (reduce --batch_size)")
        print("  - Invalid model name (run: wavedl-train --list_models)")
        print()

    print("=" * 40)
    print()


def main() -> int:
    """Main entry point for wavedl-train command."""
    for _stream in (sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if callable(_reconfigure):
            with contextlib.suppress(Exception):
                _reconfigure(errors="replace")

    # Fast path for utility flags (avoid accelerate launch overhead)
    exit_code = handle_fast_path_args()
    if exit_code is not None:
        return exit_code

    # Parse arguments
    args, train_args = parse_args()

    # Setup environment (smart detection)
    setup_environment()

    # Check if wavedl package is importable
    try:
        import wavedl  # noqa: F401
    except ImportError:
        print("Error: wavedl package not found. Run: pip install -e .", file=sys.stderr)
        return 1

    # Auto-detect GPUs if not specified
    if args.num_gpus is not None:
        num_gpus = args.num_gpus
        print(f"Using NUM_GPUS={num_gpus} (set via command line)")
    else:
        num_gpus = detect_gpus()

    # CV uses an independent single-process loop, so it must never be replicated.
    cv_parser = argparse.ArgumentParser(add_help=False)
    cv_parser.add_argument("--cv", type=int, default=None)
    cv_parser.add_argument("--config", default=None)
    cv_args, _ = cv_parser.parse_known_args(train_args)
    launcher_config: dict[str, object] = {}
    if cv_args.config:
        from wavedl.utils.config import _strip_known_section_prefix, load_config

        try:
            launcher_config = load_config(cv_args.config)
        except Exception as error:
            print(
                f"Error loading config '{cv_args.config}': {error}",
                file=sys.stderr,
            )
            return 2

        def _lookup_config_option(*names: str) -> tuple[bool, object]:
            for name in names:
                if name in launcher_config:
                    return True, launcher_config[name]
            for key, value in launcher_config.items():
                stripped = _strip_known_section_prefix(key)
                if stripped in names:
                    return True, value
            return False, None
    else:

        def _lookup_config_option(*names: str) -> tuple[bool, object]:
            return False, None

    if cv_args.cv is not None:
        cv_folds = cv_args.cv
    else:
        found_cv, raw_cv = _lookup_config_option("cv")
        cv_folds = raw_cv if found_cv else 0
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 0:
        print(
            f"Error: cv must be a non-negative integer, got {cv_folds!r}.",
            file=sys.stderr,
        )
        return 2

    explicit_precision = any(
        argument.split("=", 1)[0] in {"--precision", "--mixed_precision"}
        for argument in sys.argv[1:]
    )
    if not explicit_precision:
        found_prec, raw_prec = _lookup_config_option("precision", "mixed_precision")
        if found_prec:
            args.mixed_precision = "no" if raw_prec is False else raw_prec
    if args.mixed_precision not in {"no", "fp16", "bf16"}:
        print("Error: precision must be 'no', 'fp16', or 'bf16'.", file=sys.stderr)
        return 2
    if cv_folds > 0:
        if args.num_machines > 1:
            print("Error: Cross-validation requires one machine.", file=sys.stderr)
            return 2
        if num_gpus != 1:
            print(
                f"Note: Cross-validation runs single-process; overriding NUM_GPUS={num_gpus} -> 1."
            )
        num_gpus = 1

    # Keep Accelerate and training precision consistent (both accept the aliases).
    train_args += ["--precision", args.mixed_precision]

    if num_gpus == 1 and args.num_machines == 1 and args.dynamo_backend == "no":
        # Spawn wavedl.train directly for single-process runs. Routing through
        # accelerate.commands.launch adds a middleman with no SIGBREAK/SIGTERM
        # forwarding (Intel forrtl aborts it immediately on Windows CTRL_BREAK,
        # and POSIX SIGTERM kills accelerate while orphaning wavedl.train).
        cmd = [sys.executable, "-m", "wavedl.train", *train_args]
    else:
        # Build accelerate launch command
        cmd = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
            f"--num_processes={num_gpus * args.num_machines}",
            f"--num_machines={args.num_machines}",
            f"--machine_rank={args.machine_rank}",
            f"--mixed_precision={args.mixed_precision}",
            f"--dynamo_backend={args.dynamo_backend}",
        ]

        # Explicitly set multi_gpu to suppress accelerate auto-detection warning
        if num_gpus * args.num_machines > 1:
            cmd.append("--multi_gpu")

        # Select an ephemeral rendezvous port for single-node multi-GPU jobs when
        # none was specified, avoiding port 29500 collisions on shared HPC nodes.
        main_process_port = args.main_process_port
        if (
            main_process_port is None
            and num_gpus > 1
            and args.num_machines == 1
            and "MASTER_PORT" not in os.environ
        ):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind(("", 0))
                    main_process_port = int(sock.getsockname()[1])
            except OSError:
                main_process_port = None

        # Add multi-node networking args if specified (required for some clusters)
        if args.main_process_ip:
            cmd.append(f"--main_process_ip={args.main_process_ip}")
        if main_process_port:
            cmd.append(f"--main_process_port={main_process_port}")

        cmd += ["-m", "wavedl.train", *train_args]

    # Create output directory if specified (last --output_dir wins, matching argparse)
    resolved_output_dir: str | None = None
    for i, arg in enumerate(train_args):
        if arg == "--output_dir" and i + 1 < len(train_args):
            resolved_output_dir = train_args[i + 1]
        elif arg.startswith("--output_dir="):
            resolved_output_dir = arg.split("=", 1)[1]
    if resolved_output_dir:
        try:
            Path(resolved_output_dir).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # Launch training (give child up to 30s to save emergency checkpoint on SIGINT/SIGTERM)
    try:
        if subprocess.run is not _ORIG_SUBPROCESS_RUN:
            result = subprocess.run(cmd, check=False)
            exit_code = result.returncode
        else:
            proc = subprocess.Popen(cmd)
            job: _WindowsJobObject | None = None
            if sys.platform == "win32":
                candidate_job = _WindowsJobObject()
                if candidate_job.assign(proc):
                    job = candidate_job
                else:
                    candidate_job.close()
            sigterm_received = False

            def _terminate_child_gracefully(
                initial_signal: int | None, *, send_initial: bool = True
            ) -> None:
                if proc.poll() is not None:
                    return
                if send_initial and initial_signal is not None:
                    if initial_signal == signal.SIGTERM:
                        _terminate_process_tree(proc, force=False, job=job)
                    else:
                        try:
                            proc.send_signal(initial_signal)
                        except (OSError, ValueError):
                            _terminate_process_tree(proc, force=False, job=job)
                try:
                    proc.wait(timeout=30.0)
                    return
                except (
                    subprocess.TimeoutExpired,
                    KeyboardInterrupt,
                    _TerminationSignal,
                ):
                    pass
                if proc.poll() is None:
                    _terminate_process_tree(proc, force=False, job=job)
                    try:
                        proc.wait(timeout=5.0)
                    except (
                        subprocess.TimeoutExpired,
                        KeyboardInterrupt,
                        _TerminationSignal,
                        OSError,
                    ):
                        pass
                if proc.poll() is None:
                    _terminate_process_tree(proc, force=True, job=job)
                    try:
                        proc.wait(timeout=5.0)
                    except (subprocess.TimeoutExpired, OSError):
                        pass

            def _proc_running() -> bool:
                poll_fn = getattr(proc, "poll", None)
                return callable(poll_fn) and poll_fn() is None

            def _forward_stop_signal(signum, _frame):
                nonlocal sigterm_received
                sigterm_received = True
                if hasattr(signal, "SIGBREAK") and signum == signal.SIGBREAK:
                    # On Windows, CTRL_BREAK_EVENT is already delivered to the entire
                    # process group (including child train.py). Raise KeyboardInterrupt
                    # so the graceful wait path gives train.py up to 30s to save an
                    # emergency checkpoint instead of immediately calling terminate().
                    raise KeyboardInterrupt("Received SIGBREAK")
                raise _TerminationSignal("Received SIGTERM")

            in_main_thread = threading.current_thread() is threading.main_thread()
            prev_sigterm = (
                signal.signal(signal.SIGTERM, _forward_stop_signal)
                if in_main_thread
                else None
            )
            prev_sigbreak = (
                signal.signal(signal.SIGBREAK, _forward_stop_signal)
                if in_main_thread and hasattr(signal, "SIGBREAK")
                else None
            )
            try:
                exit_code = proc.wait()
                if sigterm_received and exit_code == 0:
                    exit_code = 143
            except _TerminationSignal:
                _terminate_child_gracefully(signal.SIGTERM, send_initial=True)
                exit_code = 143
            except KeyboardInterrupt:
                print(
                    "\n\n⚠️  Training interrupted by user — waiting for checkpoint save..."
                )
                # Interactive Ctrl-C / Windows CTRL_BREAK_EVENT already delivers
                # the stop signal to the process group; wait gracefully instead
                # of sending a duplicate signal or immediately terminating.
                _terminate_child_gracefully(None, send_initial=False)
                exit_code = 143 if sigterm_received else 130
            finally:
                if _proc_running():
                    _terminate_child_gracefully(signal.SIGTERM)
                if job is not None:
                    job.close()
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sigbreak is not None and hasattr(signal, "SIGBREAK"):
                    signal.signal(signal.SIGBREAK, prev_sigbreak)
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        exit_code = 130
    except OSError as error:
        print(f"Error: Could not launch training: {error}", file=sys.stderr)
        exit_code = 1

    # Print summary
    found_wandb, raw_wandb = _lookup_config_option("wandb")
    wandb_enabled = "--wandb" in train_args or (found_wandb and bool(raw_wandb))
    print_summary(
        exit_code,
        wandb_enabled,
        os.environ.get("WANDB_MODE", "online"),
        os.environ.get("WANDB_DIR", "/tmp/wandb"),
    )

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
