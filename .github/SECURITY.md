# Security Policy

WaveDL treats the security of its code and machine learning pipelines as a primary concern. This policy lists supported release lines, vulnerability reporting steps, and the security boundaries for running WaveDL on workstations and HPC clusters.

## Supported Versions

Security fixes target the active minor release lines:

| Version | Supported          |
| ------- | ------------------ |
| 2.0.x   | :white_check_mark: |
| 1.9.x   | :white_check_mark: |
| < 1.9   | :x:                |

## Reporting a Vulnerability

Report suspected security bugs privately instead of opening a public GitHub issue:

- **Primary Contact**: Email the maintainer at [ductho.le@outlook.com](mailto:ductho.le@outlook.com).
- **GitHub Security Advisory**: Open a private draft advisory through [GitHub Security Advisories](https://github.com/ductho-le/WaveDL/security/advisories/new).

We acknowledge reports within 48 hours and coordinate verification and a fix before public disclosure.

---

## Security Boundaries & Safe Usage

### 1. Model Checkpoints, Caches & Pickle Deserialization
PyTorch `.bin`, `.pth`, optimizer, and scheduler archives, and legacy Python `.pkl` files, can run arbitrary code when loaded.

- **Safe Metadata, Caches & Inference (v2.0+)**: WaveDL 2.0+ checkpoints store training metadata in `training_meta.json` and built-in target scalers in `scaler.json`. Weight loading in `wavedl-test` uses `safetensors` or `torch.load(..., weights_only=True)`. From v2.0.1 onward, dataset caches store `data_metadata.json`, and cross-validation epoch resume files (`resume_state.pt`) load with `weights_only=True`. Inference, ONNX export, and CV epoch resumption on these JSON and `weights_only` artifacts run without pickle deserialization.
- **Explicit Opt-In for Legacy `.pkl` Artifacts (v2.0.1+)**: Legacy v1.x `training_meta.pkl`, `scaler.pkl`, and cache `data_metadata.pkl` files are rejected by default as of v2.0.1. Pass `--allow_pickle` (`allow_pickle=True`) only for trusted files. Running `wavedl-train --fresh` archives legacy `.pkl` checkpoint directories under `previous_runs/` without unpickling them.
- **Untrusted Checkpoints & Full Training Resume**: Never pass `--resume` or `--allow_pickle` on checkpoints or caches from untrusted sources. Full training resume calls `accelerator.load_state`, which restores optimizer, scheduler, and RNG state from checkpoint files.
- **Safe Distribution**: Export trained models to ONNX with `wavedl-test --export onnx --export_path model.onnx` before sharing them across systems or edge environments.
- **Filesystem Permissions**: Restrict write permissions on `--output_dir` and `--cache_dir` so untrusted users cannot alter saved checkpoints or caches.

### 2. NumPy NPZ & Data Loading
WaveDL supports NumPy `.npz`, HDF5 `.h5`/`.hdf5`, MATLAB `.mat`, and paired-shard `.txt` datasets:

- NumPy array loading sets `allow_pickle=False` by default.
- Loading trusted legacy `.npz` archives that contain pickled object arrays requires explicit `--allow_pickle`. That flag also enables reading trusted legacy `.pkl` checkpoints, scalers, and cache metadata described in Section 1.

### 3. Safe Expression Evaluation for Physical Constraints
The `--constraint` CLI option accepts mathematical penalty expressions such as `"y0 - y1 * y2"` to enforce physical laws during training:

- Expressions are parsed with Python's Abstract Syntax Tree (`ast.parse`) and restricted to an explicit allowlist of safe tensor operations such as trigonometric, exponential, and clamping functions.
- Dynamic code execution via `eval()`, `exec()`, or arbitrary imports is blocked at parse time. Custom Python files passed through `--constraint_file` run arbitrary Python code and must come from trusted sources.

### 4. Experiment Tracking & Environment
- **WandB**: On HPC clusters and machines with non-writable home directories, `wavedl-train` defaults to `WANDB_MODE=offline` unless configured otherwise. This prevents accidental telemetry uploads on compute nodes. On local workstations, set `WANDB_MODE=offline` when air-gapped logging is needed with `--wandb`.
- **Multi-Process Communication**: Distributed Data Parallel (DDP) training communicates over standard PyTorch backends: NCCL on NVIDIA GPUs and Gloo on CPU or macOS. Run multi-node jobs on isolated internal cluster networks.

### 5. WaveDL Studio (`wavedl-gui`) Local Web Workspace
WaveDL Studio is a **single-user local workstation tool**:

- **Loopback-Only Default**: `wavedl-gui` binds to `127.0.0.1` by default and refuses non-loopback `--host` values unless `--allow-remote` is passed. In local loopback mode, `GET /` embeds the per-session `X-WaveDL-Token` in HTML for single-user convenience.
- **Remote Mode Token & Host Allowlist**: Under `--allow-remote`, `GET /` omits `SESSION_TOKEN` from HTML. Instead, `wavedl-gui` prints the session token in the terminal on startup. The browser prompts for that token, stores it in `sessionStorage`, and sends it in the `X-WaveDL-Token` header on API requests. `Host`, `Origin`, and `Sec-Fetch-Site` checks remain active on every request. Binding wildcard addresses such as `0.0.0.0` or `::` with `--allow-remote` requires explicit `--allowed-hosts`. Pass a comma-separated list of hostnames or IPv4/IPv6 addresses so `Host` and `Origin` checks continue to block DNS rebinding.
- **Remote Execution Scope**: Anyone granted API access to a remote `wavedl-gui` listener can read and write YAML configs and launch training or test jobs. Those jobs can execute arbitrary Python code through `--import` (`import_modules`), `--constraint_file`, or `--allow_pickle`.
- **Recommended Remote Access & Workspace Confinement**: On remote servers or HPC login nodes, keep the default loopback listener with `wavedl-gui --port 8080 --no-browser`. Connect to it over an SSH tunnel such as `ssh -L 8080:127.0.0.1:8080 user@host`. Pass `--restrict-workspace` to confine file browsing, YAML reads and writes, and job paths to the launch workspace directory. That option restricts `data_path`, `val_data_path`, `output_dir`, `cache_dir`, `resume`, `constraint_file`, and file-path entries in `import_modules` inside launched YAML configs, as well as file-path `import_modules` on `/api/test/start`.
