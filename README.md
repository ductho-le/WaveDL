<div align="center">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/wavedl_logo.png" alt="WaveDL Logo" width="500">

### A Scalable Deep Learning Framework for Wave-Based Inverse Problems

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg?style=plastic&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?style=plastic&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Accelerate](https://img.shields.io/badge/Accelerate-Enabled-yellow.svg?style=plastic&logo=huggingface&logoColor=white)](https://huggingface.co/docs/accelerate/)
<br>
[![Tests](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveDL/test.yml?branch=main&style=plastic&logo=githubactions&logoColor=white&label=Tests)](https://github.com/ductho-le/WaveDL/actions/workflows/test.yml)
[![Lint](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveDL/lint.yml?branch=main&style=plastic&logo=ruff&logoColor=white&label=Lint)](https://github.com/ductho-le/WaveDL/actions/workflows/lint.yml)
[![Try it on Colab](https://img.shields.io/badge/Try_it_on_Colab-8E44AD?style=plastic&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ductho-le/WaveDL/blob/main/notebooks/demo.ipynb)
<br>
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https://pypistats.org/api/packages/wavedl/recent?period=month%26mirrors=false&query=data.last_month&style=plastic&logo=pypi&logoColor=white&color=9ACD32&label=Downloads&suffix=/month)](https://pypistats.org/packages/wavedl)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg?style=plastic)](https://github.com/ductho-le/WaveDL/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1016/j.cpc.2026.110400-008080.svg?style=plastic)](https://doi.org/10.1016/j.cpc.2026.110400)

**Production-ready • Multi-GPU DDP • Memory-Efficient • Plug-and-Play**

[Getting Started](#getting-started) •
[Documentation](#documentation) •
[Examples](#examples) •
[Discussions](https://github.com/ductho-le/WaveDL/discussions) •
[Citation](#citation)

---

 **Plug in your model, load your data, and let WaveDL do the heavy lifting**

</div>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/waves.svg" width="24" height="24" align="absmiddle" alt=""> What is WaveDL?

WaveDL is a **deep learning framework** built for **wave-based inverse problems** across ultrasonic NDE, geophysics, and biomedical tissue characterization. It trains 1D, 2D, and 3D neural networks to map wave measurements to physical parameters or dense 2D property fields.

```
Input: Waveforms, spectrograms, B-scans, dispersion curves, ...
   ↓
Output: Material properties, defect dimensions, elasticity/velocity maps, ...
```

The framework handles large datasets, distributed multi-GPU training, and HPC job workflows so experiments stay focused on wave physics and model design.

**Core capabilities:**
- <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/regression.svg" width="18" height="18" align="absmiddle" alt=""> Vector and dense 2D regression with reproducible splits and fair benchmarking
- <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/gpu-cluster.svg" width="18" height="18" align="absmiddle" alt=""> Multi-GPU DDP training on workstations and HPC clusters
- <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/hard-drive.svg" width="18" height="18" align="absmiddle" alt=""> Memory-efficient handling of large-scale datasets
- <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/plug.svg" width="18" height="18" align="absmiddle" alt=""> Simple integration of custom model architectures

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/sparkles.svg" width="24" height="24" align="absmiddle" alt=""> Features

<div align="center">
<table width="100%">
<tr>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/zap.svg" width="20" height="20" align="absmiddle" alt=""> **Dataset Caching**

Prepare data for repeated training:
- Memory-mapped caches (`data_metadata.json`)
- Lazy HDF5, MATLAB v7.3, and paired-shard `.txt` streaming
- Lazy sparse-NPZ and HDF5/MAT cross-validation

</td>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/network.svg" width="20" height="20" align="absmiddle" alt=""> **Models? We've Got Options**

20+ architectures (70+ variants), ready to go:
- CNNs, ResNets, ViTs, SSMs, WaveNets...
- Vector regression plus [dense 2D field models](#dense-2d-field-regression) (`unet_field`, `inversionnet`, `inversionnet_resize`)
- [Add your own](#adding-custom-models) in one line

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/nodes.svg" width="20" height="20" align="absmiddle" alt=""> **Distributed Training**

Coordinate training across ranks:
- Synchronized early stopping
- Collective epoch checkpoints
- Global validation metric aggregation

</td>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/atom.svg" width="20" height="20" align="absmiddle" alt=""> **Physics-Constrained Training**

Make your model respect the laws:
- Enforce bounds, positivity, equations
- Simple expression syntax or Python
- [Custom constraints](#physical-constraints) for various laws

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/cpu.svg" width="20" height="20" align="absmiddle" alt=""> **HPC-Native Design**

Built for high-performance clusters:
- Automatic GPU detection
- WandB experiment tracking
- BF16/FP16 mixed precision

</td>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/refresh.svg" width="20" height="20" align="absmiddle" alt=""> **Training Recovery**

Resume interrupted experiments:
- Model, optimizer, and scheduler checkpoints
- Epoch-boundary resume
- Best-effort emergency saves on interrupt

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/cog.svg" width="20" height="20" align="absmiddle" alt=""> **Flexible & Reproducible Training**

Fully configurable via CLI flags or YAML:
- Loss functions, optimizers, schedulers
- K-fold cross-validation
- See [Configuration](#configuration) for details

</td>
<td width="50%" valign="top">

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/package.svg" width="20" height="20" align="absmiddle" alt=""> **ONNX Export**

Deploy models anywhere:
- One-command export to ONNX
- LabVIEW, MATLAB, C++ compatible
- Validated PyTorch↔ONNX outputs

</td>
</tr>
</table>
</div>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/rocket.svg" width="24" height="24" align="absmiddle" alt=""> Getting Started

### Installation

```bash
pip install --upgrade wavedl
```

Requires **Python 3.11+**, PyTorch 2.13+, torchvision 0.28+, and ONNX 1.22+. Includes training, inference, HPO, WaveDL Studio, and ONNX export.

<details>
<summary><b>Install from Source (Development) &amp; Security Notes</b></summary>

```bash
git clone https://github.com/ductho-le/WaveDL.git
cd WaveDL
pip install -e ".[dev]"
```

- Contributor setup & pre-commit hooks: [CONTRIBUTING.md](https://github.com/ductho-le/WaveDL/blob/main/.github/CONTRIBUTING.md)
- Vulnerability reporting & safe deserialization boundaries: [SECURITY.md](https://github.com/ductho-le/WaveDL/blob/main/.github/SECURITY.md)

</details>

### Quick Start

#### Configuration & Training GUI (WaveDL Studio)

```bash
cd /path/to/your/project
wavedl-gui
```

This command starts a bundled, zero-dependency local web workspace at `http://127.0.0.1:7860`. Running `python -m wavedl.gui` launches the same server. Use the workspace to edit `./config.yaml`, browse files, run `wavedl-train` with live logs, and evaluate or export ONNX models with `wavedl-test`.

By default, `wavedl-gui` binds only to loopback `127.0.0.1`. On remote servers, keep the loopback listener with `wavedl-gui --port 8080 --no-browser` and connect over SSH port forwarding. Non-loopback `--host` binds require `--allow-remote`, and wildcard binds on `0.0.0.0` or `::` also require explicit `--allowed-hosts <host1,host2>` to enforce `Host` and `Origin` checks. Under `--allow-remote`, `wavedl-gui` prints a session token in the terminal instead of embedding it in HTML, and the browser prompts for that token before calling API routes. Pass `--restrict-workspace` to confine file browsing, YAML reads and writes, path keys inside launched training configs, and file-path `import_modules` on `/api/test/start` to the launch directory.

#### Training

```bash
# Vector or dense 2D field regression (auto-detects GPUs & HPC)
wavedl-train --model cnn --data_path train_data.npz --output_dir results
wavedl-train --model unet_field --data_path field_data.npz \
  --batch_size 4 --output_dir field_results

# Detailed configuration (or pass --config config.yaml)
wavedl-train --model inversionnet_resize \
  --model_kwargs '{"base_channels": 16}' --data_path field_data.npz \
  --num_gpus 4 --batch_size 8 --lr 1e-3 --epochs 200 --compile \
  --output_dir results

# Resume automatically with same --output_dir, or restart via --fresh
wavedl-train --model cnn --data_path train.npz --output_dir results --fresh

# List all 74 built-in models (shows vector vs. dense 2D field support)
wavedl-train --list_models
```

<details>
<summary><b>Auto-Resume, HPC Environment &amp; Direct Accelerate Launch</b></summary>

- **Environment detection:** Automatically uses local caching and offline WandB on HPC clusters (SLURM, PBS, etc.) and `~/.cache` on local machines.
- **Auto-resume:** Re-running an incomplete run with the same `--output_dir` resumes automatically (or pass `--resume <checkpoint_dir>`). Epoch checkpoints preserve optimizer and scheduler state; emergency interrupt checkpoints replay the interrupted epoch. OneCycle resumes require an epoch-boundary checkpoint and keep the saved update budget.
- **Isolation:** `--fresh` archives prior artifacts under `previous_runs/` and cannot be combined with `--resume`. Use separate output/cache directories for concurrent runs.
- **Direct `accelerate launch`** (for custom multi-node setups):

```bash
accelerate launch -m wavedl.train --model cnn --data_path train.npz --output_dir results
accelerate launch --num_machines 2 --main_process_ip <ip> -m wavedl.train --model cnn --data_path train.npz
```

</details>

#### Testing & Inference

```bash
# Evaluate, plot, and save physical-unit predictions (CSV or predictions.npz)
wavedl-test --checkpoint results/best_checkpoint --data_path test_data.npz \
  --plot --plot_format png pdf --save_predictions --output_dir test_results

# Export to ONNX with embedded preprocessing & de-normalization
wavedl-test --checkpoint results/best_checkpoint --data_path test_data.npz \
  --export onnx --export_path model.onnx
```

Model architecture, `model_kwargs`, and saved preprocessing settings are restored automatically from checkpoint metadata. Console output reports physical-unit R², Pearson r, RMSE, and MAE, plus relative L2 error for dense 2D fields. The `--plot_format` option defaults to `png` and also supports `pdf`, `svg`, `eps`, and `tiff`. `--data_path` reads `.txt` paired-shard manifests too; `--param_names` sets output labels. Use `--no_tf32` for full FP32 math without TF32, and pass `--input_channels 1` to override shape inference for shallow 3D volumes such as `8×128×128`.

<details>
<summary><a id="dense-2d-field-regression"></a><b>Dense 2D Field Options, <code>--model_kwargs</code> &amp; Checkpoint Compatibility</b></summary>

Use `--model unet_field` (skip-connected, single-channel), `--model inversionnet` (transposed-conv), or `--model inversionnet_resize` (resize-conv) for pixel-wise 2D property maps. `inversionnet` and `inversionnet_resize` support single- or multi-channel inputs (`--input_channels`) and arbitrary input/output aspect ratios. Continue using vector models (e.g., `unet_regression`) for `(N, T)` targets.

**Target layouts** (channels-first; output shape and channel count are detected automatically):

| Stored target layout | Meaning | Model layout |
|---|---|---|
| `(N, H_out, W_out)` | One scalar field per sample | `(N, 1, H_out, W_out)` |
| `(N, C, H_out, W_out)` | `C` property fields per sample | unchanged |

**Model overrides (`--model_kwargs`):** Override model-specific defaults via JSON on the CLI or a YAML mapping (works with any registered model; e.g., `dropout_rate`, `norm`, `output_activation`, `base_channels`, `bottleneck_grid`, `upsample_mode` for InversionNet). Overrides are saved in checkpoints, restored for inference/ONNX export, verified on resume, and supported across CV and HPO:

```yaml
model: inversionnet_resize
model_kwargs:
  base_channels: 16
  bottleneck_grid: 2
  upsample_mode: nearest
```

**Synthetic unequal-grid example:**

```python
import numpy as np

rng = np.random.default_rng(7)
wave_images = rng.normal(size=(80, 64, 96)).astype(np.float32)
property_maps = wave_images[:, ::2, ::2]  # (N, H_out, W_out) = (80, 32, 48)

np.savez(
    "field_data.npz",
    input_train=wave_images[:64], output_train=property_maps[:64],
    input_test=wave_images[64:], output_test=property_maps[64:],
)
```

```bash
wavedl-train --model unet_field --data_path field_data.npz --batch_size 4 --epochs 5 --output_dir field_run
wavedl-test --checkpoint field_run/best_checkpoint --data_path field_data.npz \
  --param_names property --save_predictions --plot --output_dir field_results
```

- **Memory & storage:** Dense decoders use more GPU memory, so start with `--batch_size 1–8`. They write `target_data_cache.dat` (`~N × C × H_out × W_out × 4` bytes) under `--output_dir` or `--cache_dir`.
- **Scope:** Supervised dense inversion learns mappings from paired data. Those predictions work on their own or as a starting model for iterative FWI, since WaveDL does not include a wave-equation solver.
- **Checkpoint compatibility & model notes:**
  - Resume checks verify matching target normalization and `model_kwargs`. Legacy v1.x `.pkl` checkpoints, scalers, and cache metadata are rejected by default and require explicit `--allow_pickle`; `--fresh` archives legacy `.pkl` checkpoint directories without unpickling them.
  - **S4D v2** (`s4d_small`, `s4d`, `s4d_large`): Uses zero-order hold discretization `B_bar = (exp(dt * A) - 1) / A` with per-channel `log_dt` of shape `(d_model, 1)`. A non-zero normal bias with `std=0.1` on `input_proj` keeps gradients stable on zero-padded pulse arrivals. The `s4d_version` buffer keeps existing v1 checkpoints loadable with v1 math.
  - **Mamba & Vision Mamba** (`mamba_1d`, `vim_tiny`, `vim_small`, `vim_base`): Accepts `chunk_size` in `--model_kwargs` with default `256` to bound associative-scan memory on long sequences. Unversioned legacy checkpoints predating the selective-scan fix are rejected explicitly; retrain with `--fresh`.
  - **MaxViT** (`maxvit_tiny`, `maxvit_small`, `maxvit_base`): Rounds inputs up to multiples of its native size: `224`, `384`, or `512`. Because `timm` scales attention windows linearly with image size, inputs larger than the native grid trigger a warning for quadratic memory and compute growth in spatial area.
  - **Singleton-safe normalization**: `compute_num_groups()` caps `GroupNorm` groups at `C // 2` for `C > 1` so tiny grids do not collapse to `InstanceNorm`. BatchNorm-based backbones also wrap BatchNorm layers with `SingletonSafeBatchNorm1d`, `SingletonSafeBatchNorm2d`, and `SingletonSafeBatchNorm3d` so single-sample training passes on `1×1` feature maps do not fail.

</details>

<details>
<summary><a id="adding-custom-models"></a><b>Adding Custom Models (<code>--import</code>)</b></summary>

**Requirements** (for a vector-output model):

1. Inherit from `BaseModel`
2. Accept `in_shape`, `out_size` in `__init__`
3. Return a tensor of shape `(batch, out_size)` from `forward()`

---

**Step 1: Create `my_model.py`**

```python
import torch.nn as nn
import torch.nn.functional as F
from wavedl.models import BaseModel, register_model

@register_model("my_model")  # This name is used with --model flag
class MyModel(BaseModel):
    def __init__(self, in_shape, out_size, **kwargs):
        # in_shape: spatial dimensions, e.g., (128,) or (64, 64) or (32, 32, 32)
        # out_size: number of parameters to predict (auto-detected from data)
        super().__init__(in_shape, out_size)

        # Define your layers (this is just an example for 2D)
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)  # Input always has 1 channel
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc = nn.Linear(128, out_size)

    def forward(self, x):
        # Input x has shape: (batch, 1, *in_shape)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.mean(dim=[-2, -1])  # Global average pooling
        return self.fc(x)  # Output shape: (batch, out_size)
```

**Step 2: Train**

```bash
wavedl-train --import my_model.py --model my_model --data_path train.npz
```

WaveDL handles everything else: training loop, logging, checkpoints, multi-GPU, early stopping, etc.

For a custom dense 2D model, also accept the inferred `out_shape=(C, H_out, W_out)`, set `supports_spatial_output = True` (and `requires_spatial_output = True` if it cannot emit vectors), and return exactly `(batch, C, H_out, W_out)`.

</details>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/folder-tree.svg" width="24" height="24" align="absmiddle" alt=""> Project Structure

<details>
<summary><b>View Project Structure</b></summary>

```
WaveDL/
├── src/
│   └── wavedl/                   # Main package (namespaced)
│       ├── __init__.py           # Package init with __version__
│       ├── train.py              # Training script
│       ├── test.py               # Testing & inference script
│       ├── hpo.py                # Hyperparameter optimization
│       ├── launcher.py           # Training launcher (wavedl-train)
│       ├── gui/                  # Local Web Studio (wavedl-gui)
│       │
│       ├── models/               # Model Zoo (20+ architectures, 70+ variants)
│       │   ├── registry.py       # Model factory (@register_model)
│       │   ├── base.py           # Abstract base class
│       │   └── ...               # See "Available Models" section
│       │
│       └── utils/                # Utilities
│           ├── data.py           # Memory-mapped data pipeline
│           ├── preprocessing.py  # Shard manifests, transforms & lazy loaders
│           ├── targets.py        # Vector & spatial target scaling
│           ├── checkpoint_io.py  # Safe JSON checkpoint metadata & scalers
│           ├── cross_validation.py # K-fold cross-validation
│           ├── metrics.py        # R², Pearson, visualization
│           ├── constraints.py    # Physical constraints for training
│           ├── distributed.py    # DDP synchronization
│           ├── losses.py         # Loss function factory
│           ├── optimizers.py     # Optimizer factory
│           ├── schedulers.py     # LR scheduler factory
│           └── config.py         # YAML configuration support
│
├── configs/                      # YAML config templates
├── examples/                     # Ready-to-run examples
├── notebooks/                    # Jupyter notebooks
├── unit_tests/                   # Pytest test suite
│
├── pyproject.toml                # Package config, dependencies
├── CHANGELOG.md                  # Version history
└── CITATION.cff                  # Citation metadata
```

</details>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/sliders.svg" width="24" height="24" align="absmiddle" alt=""> Configuration

> [!NOTE]
> All configuration options below work with `wavedl-train`. The wrapper script passes all arguments directly to `train.py`.

<details>
<summary><a id="available-models"></a><b>Available Models</b> — 20+ architectures (70+ variants)</summary>

**Output support**

| Output type | Built-in models | Stored target | Model output |
|-------------|-----------------|---------------|--------------|
| Vector regression | Every model except dense field models | `(N,)` or `(N, T)` | `(N, T)` |
| Dense 2D field | `unet_field`, `inversionnet`, `inversionnet_resize` | `(N, H_out, W_out)` or `(N, C, H_out, W_out)` | `(N, C, H_out, W_out)` |

The dimensionality column below describes the **input**. A model accepting 2D
input does not automatically support dense output; look at the output-support
table above when selecting a model.

| Model | Backbone Params | Input Dim |
|-------|-----------------|-----------|
| **── Classic CNNs ──** |||
| **CNN** — Convolutional Neural Network |||
| `cnn` | 1.6M | 1D/2D/3D |
| **ResNet** — Residual Network |||
| `resnet18` | 11.2M | 1D/2D/3D |
| `resnet34` | 21.3M | 1D/2D/3D |
| `resnet50` | 23.5M | 1D/2D/3D |
| `resnet18_pretrained` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 11.2M | 2D |
| `resnet50_pretrained` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 23.5M | 2D |
| **DenseNet** — Densely Connected Network |||
| `densenet121` | 7.0M | 1D/2D/3D |
| `densenet169` | 12.5M | 1D/2D/3D |
| `densenet121_pretrained` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 7.0M | 2D |
| **── Efficient/Mobile CNNs ──** |||
| **MobileNetV3** — Mobile Neural Network V3 |||
| `mobilenet_v3_small` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 0.9M | 2D |
| `mobilenet_v3_large` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 3.0M | 2D |
| **EfficientNet** — Efficient Neural Network |||
| `efficientnet_b0` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 5.3M | 2D |
| `efficientnet_b2` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 9.1M | 2D |
| `efficientnet_b4` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 19M | 2D |
| `efficientnet_b7` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 66M | 2D |
| **EfficientNetV2** — Efficient Neural Network V2 |||
| `efficientnet_v2_s` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 20.2M | 2D |
| `efficientnet_v2_m` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 52.9M | 2D |
| `efficientnet_v2_l` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 117.2M | 2D |
| **RegNet** — Regularized Network |||
| `regnet_y_400mf` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 3.9M | 2D |
| `regnet_y_800mf` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 5.7M | 2D |
| `regnet_y_1_6gf` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 10.3M | 2D |
| `regnet_y_3_2gf` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 17.9M | 2D |
| `regnet_y_8gf` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 37.4M | 2D |
| **── Modern CNNs ──** |||
| **ConvNeXt** — Convolutional Next |||
| `convnext_tiny` | 27.8M | 1D/2D/3D |
| `convnext_small` | 49.5M | 1D/2D/3D |
| `convnext_base` | 87.6M | 1D/2D/3D |
| `convnext_tiny_pretrained` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 27.8M | 2D |
| **ConvNeXt V2** — ConvNeXt with GRN |||
| `convnext_v2_tiny` | 27.9M | 1D/2D/3D |
| `convnext_v2_small` | 49.6M | 1D/2D/3D |
| `convnext_v2_base` | 87.7M | 1D/2D/3D |
| `convnext_v2_tiny_pretrained` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 27.9M | 2D |
| **UniRepLKNet** — Large-Kernel ConvNet |||
| `unireplknet_tiny` | 30.8M | 1D/2D/3D |
| `unireplknet_small` | 56.0M | 1D/2D/3D |
| `unireplknet_base` | 97.6M | 1D/2D/3D |
| **── Vision Transformers ──** |||
| **ViT** — Vision Transformer |||
| `vit_tiny` | 5.4M | 1D/2D |
| `vit_small` | 21.4M | 1D/2D |
| `vit_base` | 85.3M | 1D/2D |
| **Swin** — Shifted Window Transformer |||
| `swin_t` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 27.5M | 2D |
| `swin_s` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 48.8M | 2D |
| `swin_b` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 86.7M | 2D |
| **MaxViT** — Multi-Axis ViT |||
| `maxvit_tiny` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 30.1M | 2D |
| `maxvit_small` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 67.6M | 2D |
| `maxvit_base` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 119.1M | 2D |
| **── Hybrid CNN-Transformer ──** |||
| **FastViT** — Fast Hybrid CNN-ViT |||
| `fastvit_t8` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 4.0M | 2D |
| `fastvit_t12` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 6.8M | 2D |
| `fastvit_s12` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 8.8M | 2D |
| `fastvit_sa12` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 10.9M | 2D |
| **CAFormer** — MetaFormer with Attention |||
| `caformer_s18` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 26.3M | 2D |
| `caformer_s36` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 39.2M | 2D |
| `caformer_m36` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 56.9M | 2D |
| `poolformer_s12` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 11.9M | 2D |
| **EfficientViT** — Memory-Efficient ViT |||
| `efficientvit_m1` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 2.6M | 2D |
| `efficientvit_b1` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 7.5M | 2D |
| `efficientvit_b2` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 21.8M | 2D |
| `efficientvit_l2` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 60.5M | 2D |
| **── State Space Models ──** |||
| **Mamba** — State Space Model |||
| `mamba_1d` | 3.4M | 1D |
| **S4D** — Diagonal Structured State Space |||
| `s4d_small` | 0.10M | 1D |
| `s4d` | 0.60M | 1D |
| `s4d_large` | 2.91M | 1D |
| **Vision Mamba (ViM)** — 2D Mamba |||
| `vim_tiny` | 6.6M | 2D |
| `vim_small` | 51.1M | 2D |
| `vim_base` | 201.4M | 2D |
| **── Specialized Architectures ──** |||
| **TCN** — Temporal Convolutional Network |||
| `tcn_small` | 0.9M | 1D |
| `tcn` | 6.9M | 1D |
| `tcn_large` | 10.0M | 1D |
| **WaveNet** — Gated Dilated Conv Network |||
| `wavenet_small` | 1.0M | 1D |
| `wavenet` | 4.0M | 1D |
| `wavenet_large` | 15M | 1D |
| **ResNet3D** — 3D Residual Network |||
| `resnet3d_18` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> | 33.2M | 3D |
| `mc3_18` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> — Mixed Convolution 3D | 11.5M | 3D |
| **U-Net** — U-shaped Network |||
| `unet_regression` | 31.0M | 1D/2D/3D |
| `unet_field` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/grid.svg" width="16" height="16" align="absmiddle" alt=""> | ~31.0M | 2D |
| **InversionNet** — Skip-Free 2D Encoder-Decoder |||
| `inversionnet` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/grid.svg" width="16" height="16" align="absmiddle" alt=""> | ~17.3M | 2D |
| `inversionnet_resize` <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/grid.svg" width="16" height="16" align="absmiddle" alt=""> | ~16.1M | 2D |


<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> = **Pretrained weights available** (ImageNet-1K for 2D models, Kinetics-400 for 3D ResNet3D/MC3; recommended for smaller datasets). Weights are downloaded automatically on first use.

<img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/grid.svg" width="16" height="16" align="absmiddle" alt=""> = **Dense 2D field output**. Unmarked models produce regression vectors.

- **Cache location**: `~/.cache/torch/hub/checkpoints/` (or `./.torch_cache/` on HPC if home is not writable)
- **Use pretrained weights**: Pass `--pretrained` (default: train from scratch). Effective for all models marked with <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/star.svg" width="16" height="16" align="absmiddle" alt=""> above.

</details>

<details>
<summary><b>HPC Offline Pretrained-Weight Download Script</b></summary>

If compute nodes block internet, run once on a login node to pre-download all TorchVision and `timm` weights:

```bash
# Run once on login node (with internet) — downloads ALL pretrained weights
# Uses download-only approach (no model instantiation) to avoid CPU time limits
python -c "
import os, torch, warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')
os.environ['TORCH_HOME'] = '.torch_cache'  # Match WaveDL's HPC cache location
os.environ['HF_HOME'] = '.hf_cache'        # Match WaveDL's HPC cache for timm models

from torchvision import models as m
from torchvision.models import video as v

# === TorchVision + Video Models — download only, no model instantiation ===
urls = [
    ('ResNet18',         m.ResNet18_Weights.DEFAULT.url),
    ('ResNet50',         m.ResNet50_Weights.DEFAULT.url),
    ('EfficientNet_B0',  m.EfficientNet_B0_Weights.DEFAULT.url),
    ('EfficientNet_B2',  m.EfficientNet_B2_Weights.DEFAULT.url),
    ('EfficientNet_B4',  m.EfficientNet_B4_Weights.DEFAULT.url),
    ('EfficientNet_B7',  m.EfficientNet_B7_Weights.DEFAULT.url),
    ('EfficientNetV2_S', m.EfficientNet_V2_S_Weights.DEFAULT.url),
    ('EfficientNetV2_M', m.EfficientNet_V2_M_Weights.DEFAULT.url),
    ('EfficientNetV2_L', m.EfficientNet_V2_L_Weights.DEFAULT.url),
    ('MobileNetV3_S',    m.MobileNet_V3_Small_Weights.DEFAULT.url),
    ('MobileNetV3_L',    m.MobileNet_V3_Large_Weights.DEFAULT.url),
    ('RegNet_Y_400MF',   m.RegNet_Y_400MF_Weights.DEFAULT.url),
    ('RegNet_Y_800MF',   m.RegNet_Y_800MF_Weights.DEFAULT.url),
    ('RegNet_Y_1_6GF',   m.RegNet_Y_1_6GF_Weights.DEFAULT.url),
    ('RegNet_Y_3_2GF',   m.RegNet_Y_3_2GF_Weights.DEFAULT.url),
    ('RegNet_Y_8GF',     m.RegNet_Y_8GF_Weights.DEFAULT.url),
    ('Swin_T',           m.Swin_T_Weights.DEFAULT.url),
    ('Swin_S',           m.Swin_S_Weights.DEFAULT.url),
    ('Swin_B',           m.Swin_B_Weights.DEFAULT.url),
    ('ConvNeXt_Tiny',    m.ConvNeXt_Tiny_Weights.DEFAULT.url),
    ('DenseNet121',      m.DenseNet121_Weights.DEFAULT.url),
    ('R3D_18',           v.R3D_18_Weights.DEFAULT.url),
    ('MC3_18',           v.MC3_18_Weights.DEFAULT.url),
]
cache = os.path.join(os.environ['TORCH_HOME'], 'hub', 'checkpoints')
os.makedirs(cache, exist_ok=True)
for name, url in urls:
    torch.hub.download_url_to_file(url, os.path.join(cache, os.path.basename(url)))
    print(f'  ✓ {name}')

# === Timm Models — download only via HuggingFace Hub ===
import timm
from huggingface_hub import hf_hub_download
timm_models = [
    'maxvit_tiny_tf_224', 'maxvit_small_tf_224', 'maxvit_base_tf_224',
    'fastvit_t8', 'fastvit_t12', 'fastvit_s12', 'fastvit_sa12',
    'caformer_s18', 'caformer_s36', 'caformer_m36', 'poolformer_s12',
    'convnextv2_tiny',
    'efficientvit_m1', 'efficientvit_b1', 'efficientvit_b2', 'efficientvit_l2',
]
for name in timm_models:
    cfg = timm.get_pretrained_cfg(name)
    if cfg.hf_hub_id:
        hf_hub_download(cfg.hf_hub_id, 'model.safetensors')
    elif cfg.url:
        torch.hub.download_url_to_file(cfg.url, os.path.join(cache, os.path.basename(cfg.url)))
    print(f'  ✓ {name}')

print(f'\n✓ All {len(urls) + len(timm_models)} pretrained weight files cached!')
"
```


</details>

<details>
<summary><b>Training Parameters</b></summary>

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `cnn` | Model architecture |
| `--model_kwargs` | `{}` | Model-specific architecture overrides (CLI JSON object or YAML mapping) |
| `--import` | - | Python file(s) to import for custom models (supports multiple) |
| `--batch_size` | `128` | Per-GPU batch size |
| `--lr` | `1e-3` | Learning rate |
| `--epochs` | `1000` | Maximum epochs |
| `--patience` | `20` | Early stopping patience |
| `--weight_decay` | `1e-4` | AdamW regularization |
| `--grad_clip` | `1.0` | Gradient clipping |
| `--grad_accum_steps` | `1` | Gradient accumulation steps (simulate larger batch sizes) |

</details>

<details>
<summary><b>Data & I/O</b></summary>

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | `train_data.npz` | Dataset path (`.npz`, `.h5`/`.hdf5`, `.mat`, or paired-shard `.txt` manifest) |
| `--val_data_path` | `None` | Fixed validation dataset instead of a random split |
| `--input_channels` | inferred | Channels-first 2D input channel count (manifests infer it from shards) |
| `--input_transform` | `none` | Input transform (`none` or `signed_log_minmax` with `--input_range`) |
| `--input_range` | `None` | Physical input bounds `MIN MAX` for `signed_log_minmax` preprocessing |
| `--target_scaling` | `standard` | Target scaling (`standard` or `minmax` to `[-1, 1]` with `--target_range`) |
| `--target_range` | `None` | Physical target bounds `MIN MAX` for min-max target scaling |
| `--workers` | `-1` | DataLoader workers per GPU (-1=auto-detect) |
| `--seed` | `2025` | Random seed |
| `--output_dir` | `.` | Output directory for checkpoints |
| `--cache_dir` | `None` | Optional shared directory for dataset caches (defaults to `--output_dir`) |
| `--selection_metric` | `loss` | Select checkpoints by configured loss or normalized `mse`; CV supports `loss` |
| `--allow_pickle` | `False` | Opt in to trusted legacy NPZ object arrays and legacy v1.x `.pkl` checkpoints, scalers, and cache metadata (new caches write `data_metadata.json`) |
| `--resume` | `None` | Checkpoint to resume (auto-detected if not set) |
| `--save_every` | `50` | Checkpoint frequency |
| `--fresh` | `False` | Archive previous training artifacts (including legacy `.pkl` runs without unpickling) or clear CV fold state and start fresh |
| `--single_channel` | `False` | Confirm data is single-channel (for shallow 3D volumes like `(8, 128, 128)`) |

</details>

<details>
<summary><b>Performance</b></summary>

| Argument | Default | Description |
|----------|---------|-------------|
| `--compile` | `False` | Enable `torch.compile` (recommended for long runs) |
| `--precision` | `bf16` | Mixed precision mode (`bf16`, `fp16`, `no`) |
| `--no_tf32` | `False` | Disable matmul and cuDNN TF32 for full FP32 execution |
| `--wandb` | `False` | Enable W&B logging |
| `--wandb_watch` | `False` | Enable W&B gradient watching (adds overhead) |
| `--project_name` | `DL-Training` | W&B project name |
| `--run_name` | `None` | W&B run name (auto-generated if not set) |

**Automatic GPU Optimizations:**

WaveDL automatically enables performance optimizations for modern GPUs:

| Optimization | Effect | GPU Support |
|--------------|--------|-------------|
| **TF32 precision** | ~2x speedup for float32 matmul | A100, H100 (Ampere+) |
| **cuDNN benchmark** | Auto-tuned convolutions | All NVIDIA GPUs |
| **Worker scaling** | Up to 16 workers per GPU | All systems |

> [!NOTE]
> These optimizations are **backward compatible** — they have no effect on older GPUs (V100, T4, GTX) or CPU-only systems. No configuration needed.

**HPC Best Practices:**
- Stage data to `$SLURM_TMPDIR` (local NVMe) for maximum I/O throughput
- Use `--compile` for training runs > 50 epochs
- Increase `--workers` manually if auto-detection is suboptimal

</details>

<details>
<summary><b>Distributed Training Arguments</b></summary>

| Argument | Default | Description |
|----------|---------|-------------|
| `--num_gpus` | **Auto-detected** | Number of GPUs to use. By default, automatically detected via `nvidia-smi`. Set explicitly to override |
| `--num_machines` | `1` | Number of machines in distributed setup |
| `--precision` | `bf16` | Precision mode: `bf16`, `fp16`, or `no` |
| `--dynamo_backend` | `no` | PyTorch Dynamo backend |

**Environment Variables (for logging):**

| Variable | Default | Description |
|----------|---------|-------------|
| `WANDB_MODE` | `offline` (HPC) / `online` (local) | WandB mode: `offline` or `online` |

</details>

<details>
<summary><a id="loss-functions"></a><b>Loss Functions</b></summary>

| Loss | Flag | Best For | Notes |
|------|------|----------|-------|
| `mse` | `--loss mse` | Default, smooth gradients | Standard Mean Squared Error |
| `mae` | `--loss mae` | Outlier-robust, linear penalty | Mean Absolute Error (L1) |
| `huber` | `--loss huber --huber_delta 1.0` | Best of MSE + MAE | Robust, smooth transition |
| `smooth_l1` | `--loss smooth_l1` | Similar to Huber | PyTorch native implementation |
| `log_cosh` | `--loss log_cosh` | Smooth approximation to MAE | Differentiable everywhere |
| `weighted_mse` | `--loss weighted_mse --loss_weights "2.0,1.0,1.0"` | Prioritize specific targets/properties | Per-vector-target or per-field-channel weighting |

**Example:**
```bash
# Use Huber loss for noisy NDE data
wavedl-train --model cnn --loss huber --huber_delta 0.5

# Weighted MSE: prioritize thickness (first target)
wavedl-train --model cnn --loss weighted_mse --loss_weights "2.0,1.0,1.0"

# Dense maps: weight the first property channel twice as strongly
wavedl-train --model unet_field --loss weighted_mse --loss_weights "2.0,1.0" \
    --data_path field_data.npz --batch_size 4
```

</details>

<details>
<summary><a id="optimizers"></a><b>Optimizers</b></summary>

| Optimizer | Flag | Best For | Key Parameters |
|-----------|------|----------|----------------|
| `adamw` | `--optimizer adamw` | Default, most cases | `--betas "0.9,0.999"` |
| `adam` | `--optimizer adam` | Legacy compatibility | `--betas "0.9,0.999"` |
| `sgd` | `--optimizer sgd` | Better generalization | `--momentum 0.9 --nesterov` |
| `nadam` | `--optimizer nadam` | Adam + Nesterov | Faster convergence |
| `radam` | `--optimizer radam` | Variance-adaptive | More stable training |
| `rmsprop` | `--optimizer rmsprop` | RNN/LSTM models | `--momentum 0.9` |

**Example:**
```bash
# SGD with Nesterov momentum (often better generalization)
wavedl-train --model cnn --optimizer sgd --lr 0.01 --momentum 0.9 --nesterov

# RAdam for more stable training
wavedl-train --model cnn --optimizer radam --lr 1e-3
```

</details>

<details>
<summary><a id="learning-rate-schedulers"></a><b>Learning Rate Schedulers</b></summary>

| Scheduler | Flag | Best For | Key Parameters |
|-----------|------|----------|----------------|
| `plateau` | `--scheduler plateau` | Default, adaptive | `--scheduler_patience 10 --scheduler_factor 0.5` |
| `cosine` | `--scheduler cosine` | Long training, smooth decay | `--min_lr 1e-6` |
| `cosine_restarts` | `--scheduler cosine_restarts` | Escape local minima | Warm restarts |
| `onecycle` | `--scheduler onecycle` | Fast convergence | Super-convergence |
| `step` | `--scheduler step` | Simple decay | `--step_size 30 --scheduler_factor 0.1` |
| `multistep` | `--scheduler multistep` | Custom milestones | `--milestones "30,60,90"` |
| `exponential` | `--scheduler exponential` | Continuous decay | `--scheduler_factor 0.95` |
| `linear_warmup` | `--scheduler linear_warmup` | Warmup phase | `--warmup_epochs 5` |

**Example:**
```bash
# Cosine annealing for 1000 epochs
wavedl-train --model cnn --scheduler cosine --epochs 1000 --min_lr 1e-7

# OneCycleLR for super-convergence
wavedl-train --model cnn --scheduler onecycle --lr 1e-2 --epochs 50

# MultiStep with custom milestones
wavedl-train --model cnn --scheduler multistep --milestones "100,200,300"
```

</details>

<details>
<summary><b>Cross-Validation</b></summary>

Add `--cv <K>` to run K-fold cross-validation:

```bash
# 5-fold cross-validation
wavedl-train --model cnn --cv 5 --data_path train_data.npz

# Dense 2D field cross-validation (non-stratified)
wavedl-train --model unet_field --cv 5 --data_path field_data.npz \
    --batch_size 4

# Stratified CV for unbalanced vector targets
wavedl-train --model cnn --cv 5 --cv_stratify --loss huber --epochs 100

# Full configuration with torch.compile
wavedl-train --model cnn --cv 5 --cv_stratify --compile \
    --loss huber --optimizer adamw --scheduler cosine \
    --output_dir ./cv_results

# Parallel single-fold CV (e.g., SLURM job array with WAVEDL_CV_FOLD=1..5)
WAVEDL_CV_FOLD=1 wavedl-train --model cnn --cv 5 --data_path train_data.npz \
    --compile --output_dir ./cv_results
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--cv` | `0` | Number of CV folds (0=disabled, normal training) |
| `--cv_stratify` | `False` | Bin vector targets for stratified splitting; unsupported for dense fields |
| `--cv_bins` | `10` | Number of bins for stratified CV |

**Output:**
- `cv_summary.json`: Aggregated physical-unit metrics across folds: mean ± std for R², MAE, RMSE, MAPE, and validation loss
- `cv_results.csv`: Per-fold detailed metrics with per-target R², MAE, RMSE, and MAPE
- `fold_*/`: Per-fold `model.pth`, `scaler.json`, `training_meta.json`, `history.csv`, `fold_results.json`, and temporary `resume_state.pt` while training is in progress

**Resumption, Preemption & Parallel Folds:**
CV resumes automatically at both fold and epoch boundaries. Completed folds write `fold_results.json` atomically after saving `model.pth`, `scaler.json`, `training_meta.json`, and `history.csv`. Every 5 epochs, `resume_state.pt` saves model, optimizer, scheduler, `GradScaler`, and PyTorch/CUDA/NumPy RNG states and reloads safely with `weights_only=True`. Both `fold_results.json` and `resume_state.pt` store a configuration and split fingerprint so mismatched reruns fail fast; pass `--fresh` to clear existing fold files and restart CV.

On POSIX clusters, `SIGUSR1` saves `resume_state.pt` at the next epoch boundary or stops before starting the next fold, then exits with code `75` so schedulers such as SLURM can requeue the job. Parallel fold jobs share `--output_dir` by setting `WAVEDL_CV_FOLD=1..K`. Atomic writes prevent file conflicts. Deterministic 0-based `seed + fold` seeding keeps parallel folds identical to sequential CV, and the final job writes `cv_summary.json` and `cv_results.csv` once all folds finish.

**Memory, Performance & Scope:**
On-disk HDF5 and dense MATLAB v7.3 inputs stream lazily per sample across DataLoader workers instead of copying full folds into host RAM. NPZ archives holding 1-D object arrays of per-sample sparse matrices stay sparse via `keep_sparse=True` and densify on the fly per sample. Dense NPZ arrays, legacy MAT v5/v7 files, and target arrays still load into host memory. On CUDA, `--compile` compiles fold models using fold- and PID-isolated Triton and Inductor caches, and 2D inputs automatically use `channels_last` memory format.

CV preserves custom loss weights, Huber delta, `model_kwargs`, and pretrained initialization. It runs in a single process and selects checkpoints by configured loss (`--selection_metric loss`). Do not combine `--cv_stratify` with dense 2D fields, and use standard training when physical constraints or gradient accumulation are needed.

</details>

<details>
<summary><b>Configuration Files (YAML)</b></summary>

Use YAML files for reproducible experiments. CLI arguments can override any config value.

```bash
# Use a config file
wavedl-train --config configs/config.yaml --data_path train.npz

# Override specific values from config
wavedl-train --config configs/config.yaml --lr 5e-4 --epochs 500
```

**Example config (`configs/config.yaml`):**
```yaml
# Model & Training
model: cnn
batch_size: 128
lr: 0.001
epochs: 1000
patience: 20

# Loss, Optimizer, Scheduler
loss: mse
optimizer: adamw
scheduler: plateau

# Cross-Validation (0 = disabled)
cv: 0

# Performance
precision: bf16
compile: false
seed: 2025
```

> See [`configs/config.yaml`](https://github.com/ductho-le/WaveDL/blob/main/configs/config.yaml) for the complete template with all available options documented.

</details>

<details>
<summary><a id="physical-constraints"></a><b>Physical Constraints</b> — Enforce Physics During Training</summary>

Add penalty terms to the loss function to enforce physical laws:

```
Total Loss = Data Loss + weight × penalty(violation)
```

### Expression Constraints

```bash
# Positivity
--constraint "y0 > 0"

# Bounds
--constraint "y0 >= 0" "y0 <= 1"

# Equations (penalize deviations from zero)
--constraint "y2 - y0 * y1"

# Input-dependent constraints
--constraint "y0 - 2*x[0]"

# Multiple constraints with different weights
--constraint "y0 > 0" "y1 - y2" --constraint_weight 0.1 1.0
```

### Custom Python Constraints

For complex physics (matrix operations, implicit equations):

```python
# my_constraint.py
import torch

def constraint(pred, inputs=None):
    """
    Args:
        pred:   (batch, num_outputs) vectors or (batch, C, H, W) fields
        inputs: (batch, features) or (batch, C, H, W) or (batch, C, D, H, W)
    Returns:
        Violation tensor; WaveDL reduces all returned values to one penalty.
    """
    # For vectors, y0/y1/y2 are (batch,). For dense outputs they are
    # (batch, H, W), so this same expression applies at every pixel.
    y0, y1, y2 = pred[:, 0], pred[:, 1], pred[:, 2]

    # Inputs — Tabular: (batch, features)
    # x0 = inputs[:, 0]                    # Feature 0
    # x_sum = inputs.sum(dim=1)            # Sum all features

    # Inputs — Images: (batch, C, H, W)
    # pixel = inputs[:, 0, 3, 5]           # Pixel at (3,5), channel 0
    # img_mean = inputs.mean(dim=(1,2,3))  # Mean over C,H,W

    # Inputs — 3D Volumes: (batch, C, D, H, W)
    # voxel = inputs[:, 0, 2, 3, 5]        # Voxel at (2,3,5), channel 0

    # Example constraints:
    # return y2 - y0 * y1                                    # Wave equation
    # return y0 - 2 * inputs[:, 0]                           # Output = 2×input
    # return inputs[:, 0, 3, 5] * y0 + inputs[:, 0, 6, 7] * y1  # Mixed

    return y0 - y1 * y2
```

```bash
--constraint_file my_constraint.py --constraint_weight 1.0
```

---

### Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--constraint` | — | Expression(s): `"y0 > 0"`, `"y0 - y1*y2"` |
| `--constraint_file` | — | Python file with `constraint(pred, inputs)` |
| `--constraint_weight` | `0.1` | Penalty weight(s) |
| `--constraint_reduction` | `mse` | `mse` (squared) or `mae` (linear) |

#### Expression Syntax

| Variable | Meaning |
|----------|---------|
| `y0`, `y1`, ... | Vector outputs `(B,)` or dense property channels `(B,H,W)` |
| `x[0]`, `x[1]`, ... | Input values (1D tabular) |
| `x[i,j]`, `x[i,j,k]` | Input values (2D/3D: images, volumes) |
| `x_mean`, `x_sum`, `x_max`, `x_min`, `x_std` | Input aggregates |

**Operators:** `+`, `-`, `*`, `/`, `**`, `>`, `<`, `>=`, `<=`, `==`

**Functions:** `sin`, `cos`, `exp`, `log`, `sqrt`, `sigmoid`, `softplus`, `tanh`, `relu`, `abs`

</details>

<details>
<summary><b>Hyperparameter Search (HPO)</b></summary>

Automatically find the best training configuration using [Optuna](https://optuna.org/).

**Run HPO:**

```bash
# Basic HPO (50 trials, auto-detects GPUs)
wavedl-hpo --data_path train.npz --n_trials 50

# Quick search (minimal search space, fastest)
wavedl-hpo --data_path train.npz --n_trials 30 --quick

# Medium search (balanced between quick and full)
wavedl-hpo --data_path train.npz --n_trials 50 --medium

# Full search with specific models
wavedl-hpo --data_path train.npz --n_trials 100 --models cnn resnet18 efficientnet_b0

# Dense field search (auto-selects dense 2D models and small batch candidates)
wavedl-hpo --data_path field_data.npz --n_trials 30

# In-process mode (enables pruning, faster, single-GPU)
wavedl-hpo --data_path train.npz --n_trials 50 --inprocess
```

> [!TIP]
> **GPU Detection**: HPO auto-detects GPUs and runs one trial per GPU in parallel. Use `--inprocess` for single-GPU with pruning support (early stopping of bad trials).

HPO inspects the target shape before creating a study. Vector data uses the
standard CNN/ResNet model presets and batch candidates 16/32/64/128. Dense data
uses `unet_field`, `inversionnet`, and `inversionnet_resize` with batch
candidates 1/2/4/8 (automatically filtering out models incompatible with the
dataset's input channel count). Explicit `--models` values are
validated against the target and input-channel contract before any trials launch; use
`--batch_sizes` to override the memory-conscious dense defaults.

HPO compares trials using the same normalized validation MSE, even when their
training losses differ. It seeds the sampler and records a study signature covering
the dataset, search settings, and objective. Use a new study name when those
settings change or when migrating a legacy study without this signature; mixing
incompatible trials is rejected. Parallel trials lease distinct visible GPUs.

**Train with best parameters**

After HPO completes, it prints the optimal command:
```bash
wavedl-train --data_path train.npz --model cnn --lr 3.2e-4 --batch_size 128 ...
```

---

**What Gets Searched:**

| Parameter | Default | You Can Override With |
|-----------|---------|----------------------|
| Models | Vector: cnn, resnet18, resnet34; dense: unet_field, inversionnet, inversionnet_resize | `--models X Y Z` |
| Optimizers | [all 6](#optimizers) | `--optimizers X Y` |
| Schedulers | [all 8](#learning-rate-schedulers) | `--schedulers X Y` |
| Losses | [5 unweighted losses](#loss-functions) | `--losses X Y` (all 6 supported) |
| Learning rate | 1e-5 → 1e-2 | (always searched) |
| Batch size | Vector: 16, 32, 64, 128; dense: 1, 2, 4, 8 | `--batch_sizes N ...` |

**Search Presets:**

| Mode | Vector models | Dense models | Optimizers | Schedulers | Use Case |
|------|---------------|--------------|------------|------------|----------|
| Full (default) | cnn, resnet18, resnet34 | unet_field, inversionnet, inversionnet_resize | all 6 | all 8 | Production search |
| `--medium` | cnn, resnet18 | unet_field, inversionnet, inversionnet_resize | adamw, adam, sgd | plateau, cosine, onecycle | Balanced exploration |
| `--quick` | cnn | unet_field, inversionnet, inversionnet_resize | adamw | plateau | Fast validation |

**Execution Modes:**

| Mode | Flag | Pruning | GPU Memory | Best For |
|------|------|---------|------------|----------|
| Subprocess (default) | — | <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/x.svg" width="16" height="16" align="absmiddle" alt=""> No | Isolated | Multi-GPU parallel trials |
| In-process | `--inprocess` | <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/check.svg" width="16" height="16" align="absmiddle" alt=""> Yes | Shared | Single-GPU with early stopping |

> [!TIP]
> Use `--inprocess` when running single-GPU trials. It enables MedianPruner to stop unpromising trials early, reducing total search time.

---

**All Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | (required) | Training data file or shard manifest |
| `--input_channels` | `None` | Explicit input channel count for multi-channel arrays |
| `--single_channel` | `False` | Confirm 4D array data is a single-channel 3D volume `(N, D, H, W)` |
| `--models` | Target-aware | Compatible models to search (specify any number) |
| `--n_trials` | `50` | Number of trials to run |
| `--quick` | `False` | Quick mode: minimal search space |
| `--medium` | `False` | Medium mode: balanced search space |
| `--inprocess` | `False` | Run trials in-process (enables pruning) |
| `--optimizers` | all 6 | Optimizers to search |
| `--schedulers` | all 8 | Schedulers to search |
| `--losses` | 5 unweighted | Losses to search (pass `--losses` to include `weighted_mse`) |
| `--batch_sizes` | Target-aware | Batch sizes to search |
| `--precision` | auto | Mixed precision mode (`bf16`, `fp16`, `no`) |
| `--n_jobs` | `-1` | Parallel trials (`-1` = auto-detect GPUs; capped to visible GPUs) |
| `--max_epochs` | `50` | Max epochs per trial |
| `--output` | `hpo_results.json` | Output file |


> See [Available Models](#available-models) for all 20+ architectures (70+ variants) you can search.

</details>

---

## <a id="-data-preparation"></a><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/database.svg" width="24" height="24" align="absmiddle" alt=""> Data Preparation

WaveDL supports multiple data formats for training and inference:

| Format | Extension | Key Advantages |
|--------|-----------|----------------|
| **NPZ** | `.npz` | Native NumPy, fast loading, recommended |
| **HDF5** | `.h5`, `.hdf5` | Large datasets, hierarchical, cross-platform |
| **MAT** | `.mat` | MATLAB compatibility (v7.3+ lazy HDF5 recommended; legacy v5/v7 loaded in memory via SciPy) |
| **Shard Manifest** | `.txt` | Lazy paired `.npy` shards (`<input.npy><TAB><target.npy>`) for large multi-file datasets |

**The framework automatically detects file format and data dimensionality** (1D, 2D, or 3D) — you only need to provide the appropriate model architecture.

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `input_train` / `input_test` | `(N, L)`, `(N, H, W)`, or `(N, D, H, W)` | `float32` | N samples of 1D/2D/3D representations |
| `output_train` / `output_test` | `(N,)`, `(N, T)`, `(N, H, W)`, or `(N, C, H, W)` | `float32` | Scalar/vector targets, scalar 2D fields, or channels-first multi-property 2D fields |

> [!TIP]
> - **Flexible Key Names**: WaveDL auto-detects common key pairs:
>   - `input_train`/`output_train`, `input_test`/`output_test` (WaveDL standard)
>   - `X`/`Y`, `x`/`y` (ML convention)
>   - `data`/`labels`, `inputs`/`outputs`, `features`/`targets`
> - **Automatic Dimension Detection**: Channel dimension is added automatically. No manual reshaping required!
> - **Sparse Matrix Support**: NPZ and MAT v7.3 files with scipy/MATLAB sparse matrices are automatically converted to dense arrays.
> - **Auto-Normalization**: Vector targets are standardized per parameter. Dense targets are standardized per property channel over all training samples and pixels. MAE is reported in original physical units.
> - **Dense Target Layout**: Store a scalar map as `(N, H, W)` or multiple property maps as `(N, C, H, W)`. Convert channels-last targets explicitly before saving.

> [!IMPORTANT]
> **MATLAB Users**: Save large MAT files with `-v7.3` for memory-efficient lazy HDF5 loading:
> ```matlab
> save('data.mat', 'input_train', 'output_train', '-v7.3')
> ```
> Legacy MAT v5/v7 files are also supported automatically via `scipy.io.loadmat` (loaded into host memory).

<details>
<summary><b>Data Preparation &amp; Validation Examples</b></summary>

**Basic NPZ Preparation**
```python
import numpy as np

X = np.array(images, dtype=np.float32)  # (N, H, W)
y = np.array(labels, dtype=np.float32)  # (N, T)

np.savez('train_data.npz', input_train=X, output_train=y)
```

**From Image Files + CSV**
```python
import numpy as np
from PIL import Image
from pathlib import Path
import pandas as pd

images = [np.array(Image.open(f).convert('L'), dtype=np.float32)
          for f in sorted(Path("images/").glob("*.png"))]
X = np.stack(images)
y = pd.read_csv("labels.csv").values.astype(np.float32)

np.savez('train_data.npz', input_train=X, output_train=y)
```

**From MATLAB (`.mat`)**
```python
import numpy as np
from scipy.io import loadmat

data = loadmat('simulation_data.mat')
X = data['spectrograms'].astype(np.float32)
y = data['parameters'].astype(np.float32)
if X.ndim == 3 and X.shape[2] < X.shape[0]:
    X = np.transpose(X, (2, 0, 1))

np.savez('train_data.npz', input_train=X, output_train=y)
```

**Quick Validation Script**
```python
import numpy as np

data = np.load('train_data.npz')
assert data['input_train'].ndim >= 2, "Input must be at least 2D: (N, ...)"
assert data['output_train'].ndim in (1, 2, 3, 4), \
    "Output must be (N,), (N,T), (N,H,W), or (N,C,H,W)"
assert len(data['input_train']) == len(data['output_train']), "Sample mismatch"

print(f"✓ Input:  {data['input_train'].shape} {data['input_train'].dtype}")
print(f"✓ Output: {data['output_train'].shape} {data['output_train'].dtype}")
```

</details>


---

## <a id="examples"></a><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/terminal.svg" width="24" height="24" align="absmiddle" alt=""> Examples [![Try it on Colab](https://img.shields.io/badge/Try_it_on_Colab-8E44AD?style=plastic&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ductho-le/WaveDL/blob/main/notebooks/demo.ipynb)

The `examples/` folder contains a **complete, ready-to-run example** for **material characterization of isotropic plates**. The pre-trained MobileNetV3 predicts three physical parameters from Lamb wave dispersion curves:

| Parameter | Unit | Description |
|-----------|------|-------------|
| $h$ | mm | Plate thickness |
| $\sqrt{E/\rho}$ | km/s | Square root of Young's modulus over density |
| $\nu$ | — | Poisson's ratio |

> [!NOTE]
> This example is based on our paper at **SPIE Smart Structures + NDE 2026**: [*"A lightweight deep learning model for ultrasonic assessment of plate thickness and elasticity"*](https://doi.org/10.1117/12.3090206) (Proc. SPIE 13951, 1395106).

**Sample Dispersion Data:**

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/dispersion_samples.png" alt="Dispersion curve samples" width="700"><br>
  <em>Test samples showing the wavenumber-frequency relationship for different plate properties</em>
</p>

**Try it yourself:**

```bash
# Run inference on the example data
wavedl-test --checkpoint ./examples/elasticity_prediction/best_checkpoint \
  --data_path ./examples/elasticity_prediction/Test_data_100.mat \
  --plot --save_predictions \
  --output_dir ./examples/elasticity_prediction/test_results

# Export to ONNX (already included as model.onnx)
wavedl-test --checkpoint ./examples/elasticity_prediction/best_checkpoint \
  --data_path ./examples/elasticity_prediction/Test_data_100.mat \
  --export onnx --export_path ./examples/elasticity_prediction/model.onnx
```

<details>
<summary><b>View Included Files, Training Curve &amp; All 10 Diagnostic Plots</b></summary>

**What's Included:**

| File | Description |
|------|-------------|
| `best_checkpoint/` | Pre-trained MobileNetV3 checkpoint |
| `Test_data_100.mat` | 100 sample test set (500×500 dispersion curves → $h$, $\sqrt{E/\rho}$, $\nu$) |
| `dispersion_samples.png` | Visualization of sample dispersion curves with material parameters |
| `model.onnx` | ONNX export with embedded de-normalization |
| `training_history.csv` | Epoch-by-epoch training metrics (loss, R², LR, etc.) |
| `training_curves.png` | Training/validation loss and learning rate plot |
| `test_results/` | Example predictions and diagnostic plots |
| `WaveDL_ONNX_Inference.m` | MATLAB script for ONNX inference |

**Training Progress:**

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/training_curves.png" alt="Training curves" width="600"><br>
  <em>Training and validation loss with <code>plateau</code> learning rate schedule</em>
</p>

**Inference Results:**

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/scatter_all.png" alt="Scatter plot" width="700"><br>
  <em>Figure 1: Predictions vs ground truth for all three elastic parameters</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/error_histogram.png" alt="Error histogram" width="700"><br>
  <em>Figure 2: Distribution of prediction errors showing near-zero mean bias</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/residuals.png" alt="Residual plot" width="700"><br>
  <em>Figure 3: Residuals vs predicted values (no heteroscedasticity detected)</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/bland_altman.png" alt="Bland-Altman plot" width="700"><br>
  <em>Figure 4: Bland-Altman analysis with ±1.96 SD limits of agreement</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/qq_plot.png" alt="Q-Q plot" width="700"><br>
  <em>Figure 5: Q-Q plots confirming normally distributed prediction errors</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/error_correlation.png" alt="Error correlation" width="300"><br>
  <em>Figure 6: Error correlation matrix between parameters</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/relative_error.png" alt="Relative error" width="700"><br>
  <em>Figure 7: Relative error (%) vs true value for each parameter</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/error_cdf.png" alt="Error CDF" width="500"><br>
  <em>Figure 8: Cumulative error distribution — 95% of predictions within indicated bounds</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/prediction_vs_index.png" alt="Prediction vs index" width="700"><br>
  <em>Figure 9: True vs predicted values by sample index</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/elasticity_prediction/test_results/error_boxplot.png" alt="Error box plot" width="400"><br>
  <em>Figure 10: Error distribution summary (median, quartiles, outliers)</em>
</p>

</details>

### <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/seismic.svg" width="20" height="20" align="absmiddle" alt=""> OpenFWI Style-A: 2D Subsurface Velocity-Map Regression

For dense 2D property-map reconstruction with decoupled input/output grids and shard manifests, see [`examples/openfwi_style_a/`](https://github.com/ductho-le/WaveDL/blob/main/examples/openfwi_style_a/README.md). It trains a multi-shot U-Net (`unet_fwi.py`, loaded via `--import`) on 60,000 five-shot seismic gathers `(5, 1000, 70)` to predict 70×70 velocity maps `(1, 70, 70)` in `[1500, 4500]` m/s, and includes manifest generation, OpenFWI-normalized MAE/RMSE/SSIM scoring, and sample visualization scripts.

<p align="center">
  <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/examples/openfwi_style_a/sample_prediction.png" alt="OpenFWI Style-A 2D velocity reconstruction" width="800"><br>
  <em>Held-out OpenFWI Style-A test sample: (a) gained seismic shot gathers (S1, S3, S5), (b) ground-truth velocity map, (c) WaveDL U-Net prediction, and (d) signed error map</em>
</p>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/compass.svg" width="24" height="24" align="absmiddle" alt=""> Broader Applications

<details>
<summary><b>View Broader Applications (NDE/SHM, Geophysics, Biomedical Ultrasound)</b></summary>

Beyond the material characterization example above, the WaveDL pipeline can be adapted for a wide range of **wave-based inverse problems** across multiple domains:

### <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/ultrasonic.svg" width="20" height="20" align="absmiddle" alt=""> Non-Destructive Evaluation & Structural Health Monitoring

| Application | Input | Output |
|-------------|-------|--------|
| Defect Sizing | A-scans, phased array images, FMC/TFM, ... | Crack length, depth, ... |
| Corrosion Estimation | Thickness maps, resonance spectra, ... | Wall thickness, corrosion rate, ... |
| Weld Quality Assessment | Phased array images, TOFD, ... | Porosity %, penetration depth, ... |
| RUL Prediction | Acoustic emission (AE), vibration spectra, ... | Cycles to failure, ... |
| Damage Localization | Wavefield images, DAS/DVS data, ... | Damage coordinates (x, y, z) |

### <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/globe.svg" width="20" height="20" align="absmiddle" alt=""> Geophysics & Seismology

| Application | Input | Output |
|-------------|-------|--------|
| Seismic Inversion | Shot gathers, seismograms, ... | Velocity models, density profiles, ... |
| Subsurface Characterization | Surface wave dispersion, receiver functions, ... | Layer thickness, shear modulus, ... |
| Earthquake Source Parameters | Waveforms, spectrograms, ... | Magnitude, depth, focal mechanism, ... |
| Reservoir Characterization | Reflection seismic, AVO attributes, ... | Porosity, fluid saturation, ... |

### <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/pulse.svg" width="20" height="20" align="absmiddle" alt=""> Biomedical Ultrasound & Elastography

| Application | Input | Output |
|-------------|-------|--------|
| Tissue Elastography | Shear wave data, strain images, ... | Shear modulus, Young's modulus, ... |
| Liver Fibrosis Staging | Elastography images, US RF data, ... | Stiffness (kPa), fibrosis score, ... |
| Tumor Characterization | B-mode + elastography, ARFI data, ... | Lesion stiffness, size, ... |
| Bone QUS | Axial-transmission signals, ... | Porosity, cortical thickness, elastic modulus ... |

> [!NOTE]
> Adapting WaveDL to these applications requires preparing your own dataset and choosing a suitable model architecture to match your input and target dimensionality. Dense maps use supervised `unet_field`, `inversionnet`, or `inversionnet_resize` training; conventional FWI still requires an external wave solver and data-misfit optimization loop.

</details>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/book-open.svg" width="24" height="24" align="absmiddle" alt=""> Documentation

| Resource | Description |
|----------|-------------|
| [Technical Paper](https://doi.org/10.1016/j.cpc.2026.110400) | In-depth framework description (*Computer Physics Communications*, 2026) |
| [`_template.py`](https://github.com/ductho-le/WaveDL/blob/main/src/wavedl/models/_template.py) | Template for custom architectures |

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/quote.svg" width="24" height="24" align="absmiddle" alt=""> Citation

If you use WaveDL in your research, please cite our published paper:

```bibtex
@article{le2026wavedl,
  author = {Le, Ductho and Phan, Haidang and Sacchi, Mauricio D. and Le, Lawrence H.},
  title = {{WaveDL}: A Scalable Deep Learning Framework for Wave-Based Inverse Problems},
  journal = {Computer Physics Communications},
  volume = {329},
  pages = {110400},
  year = {2026},
  doi = {10.1016/j.cpc.2026.110400},
  url = {https://doi.org/10.1016/j.cpc.2026.110400}
}
```

Or in APA format:
> Le, D., Phan, H., Sacchi, M. D., & Le, L. H. (2026). WaveDL: A scalable deep learning framework for wave-based inverse problems. *Computer Physics Communications*, 329, 110400. https://doi.org/10.1016/j.cpc.2026.110400

<details>
<summary><b>Related Paper (SPIE 2026 — Elasticity Prediction Example)</b></summary>

```bibtex
@inproceedings{le2026lightweight,
  author = {Le, Ductho and Sacchi, Mauricio D. and Zhang, Xu and Ta, Dean and Lou, Edmond and Le, Lawrence H.},
  title = {A lightweight deep learning model for ultrasonic assessment of plate thickness and elasticity},
  booktitle = {Health Monitoring of Structural and Biological Systems XX},
  volume = {13951},
  pages = {1395106},
  year = {2026},
  publisher = {SPIE},
  doi = {10.1117/12.3090206},
  url = {https://doi.org/10.1117/12.3090206}
}
```

Or in APA format:
> Le, D., Sacchi, M. D., Zhang, X., Ta, D., Lou, E., & Le, L. H. (2026). A lightweight deep learning model for ultrasonic assessment of plate thickness and elasticity. *Proc. SPIE 13951, Health Monitoring of Structural and Biological Systems XX*, 1395106. https://doi.org/10.1117/12.3090206

</details>

---

## <img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/icons/award.svg" width="24" height="24" align="absmiddle" alt=""> Acknowledgments

Ductho Le would like to acknowledge [NSERC](https://www.nserc-crsng.gc.ca/) and [Alberta Innovates](https://albertainnovates.ca/) for supporting his study and research by means of a research assistantship and a graduate doctoral fellowship.

This research was enabled in part by support provided by [Compute Ontario](https://www.computeontario.ca/), [Calcul Québec](https://www.calculquebec.ca/), and the [Digital Research Alliance of Canada](https://alliancecan.ca/).

The development of WaveDL v2 is supported by the [National Foundation for Science and Technology Development (NAFOSTED)](https://nafosted.gov.vn).

<br>

<p align="center">
  <a href="https://www.ualberta.ca/"><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/ualberta.png" alt="University of Alberta" height="60"></a>
  &emsp;&emsp;
  <a href="https://albertainnovates.ca/"><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/alberta_innovates.png" alt="Alberta Innovates" height="60"></a>
  &emsp;&emsp;
  <a href="https://www.nserc-crsng.gc.ca/"><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/nserc.png" alt="NSERC" height="60"></a>
</p>

<p align="center">
  <a href="https://alliancecan.ca/"><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/drac.png" alt="Digital Research Alliance of Canada" height="50"></a>
  &emsp;&emsp;
  <a href="https://nafosted.gov.vn"><img src="https://raw.githubusercontent.com/ductho-le/WaveDL/main/logos/nafosted.png" alt="National Foundation for Science and Technology Development (NAFOSTED)" height="55"></a>
</p>

---

<div align="center">

**[Ductho Le](mailto:ductho.le@outlook.com)** · University of Alberta | International University - VNU HCMC

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3073--1416-a6ce39?style=plastic&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-3073-1416)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=plastic&logo=google-scholar&logoColor=white)](https://scholar.google.ca/citations?user=OlwMr9AAAAAJ)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=plastic&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Ductho-Le)

</div>
