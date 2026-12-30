"""
Unit Tests for CLI Entry Points
===============================

Consolidated tests for all CLI entry points in WaveDL:
    - wavedl-train (wavedl.launcher)
    - wavedl-test (wavedl.test)
    - wavedl-hpo (wavedl.hpo)

**Tested Components**:
    - Argument parsing and validation
    - Configuration defaults
    - Helper functions (metrics, GPU detection, environment setup)

Author: Ductho Le (ductho.le@outlook.com)
"""

import os
import pickle
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch import nn


# Check for optional ONNX dependencies
try:
    import onnx  # noqa: F401

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# ==============================================================================
# TRAINING MODULE TESTS (wavedl.train)
# ==============================================================================
class TestTrainParseArgs:
    """Tests for training argument parsing."""

    def test_default_values(self):
        """Test default argument values."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            ["wavedl-train", "--model", "cnn", "--data_path", "/fake/path.npz"],
        ):
            args, _parser = parse_args()

            assert args.model == "cnn"
            assert args.data_path == "/fake/path.npz"
            assert args.epochs == 1000
            assert args.batch_size == 128
            assert args.lr == 1e-3
            assert args.optimizer == "adamw"
            assert args.scheduler == "plateau"
            assert args.grad_accum_steps == 1

    def test_grad_accum_steps_custom_value(self):
        """Test that --grad_accum_steps parses a custom value."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "cnn",
                "--data_path",
                "/fake/path.npz",
                "--grad_accum_steps",
                "8",
            ],
        ):
            args, _ = parse_args()
            assert args.grad_accum_steps == 8

    def test_model_argument(self):
        """Test that model argument is parsed correctly."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            ["wavedl-train", "--model", "resnet18", "--data_path", "/fake/path.npz"],
        ):
            args, _ = parse_args()
            assert args.model == "resnet18"

    def test_hyperparameter_arguments(self):
        """Test hyperparameter argument parsing."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "cnn",
                "--data_path",
                "/fake/path.npz",
                "--epochs",
                "200",
                "--batch_size",
                "64",
                "--lr",
                "0.01",
                "--weight_decay",
                "0.05",
                "--patience",
                "15",
            ],
        ):
            args, _ = parse_args()
            assert args.epochs == 200
            assert args.batch_size == 64
            assert args.lr == 0.01
            assert args.weight_decay == 0.05
            assert args.patience == 15

    def test_optimizer_choices(self):
        """Test optimizer argument parsing."""
        from wavedl.train import parse_args

        for optimizer in ["adamw", "adam", "sgd", "nadam", "radam", "rmsprop"]:
            with patch.object(
                sys,
                "argv",
                [
                    "wavedl-train",
                    "--model",
                    "cnn",
                    "--data_path",
                    "/fake/path.npz",
                    "--optimizer",
                    optimizer,
                ],
            ):
                args, _ = parse_args()
                assert args.optimizer == optimizer

    def test_scheduler_choices(self):
        """Test scheduler argument parsing."""
        from wavedl.train import parse_args

        for scheduler in ["plateau", "cosine", "step", "onecycle"]:
            with patch.object(
                sys,
                "argv",
                [
                    "wavedl-train",
                    "--model",
                    "cnn",
                    "--data_path",
                    "/fake/path.npz",
                    "--scheduler",
                    scheduler,
                ],
            ):
                args, _ = parse_args()
                assert args.scheduler == scheduler

    def test_loss_choices(self):
        """Test loss function argument parsing."""
        from wavedl.train import parse_args

        for loss in ["mse", "mae", "huber", "smooth_l1"]:
            with patch.object(
                sys,
                "argv",
                [
                    "wavedl-train",
                    "--model",
                    "cnn",
                    "--data_path",
                    "/fake/path.npz",
                    "--loss",
                    loss,
                ],
            ):
                args, _ = parse_args()
                assert args.loss == loss

    def test_precision_choices(self):
        """Test precision argument parsing."""
        from wavedl.train import parse_args

        for precision in ["bf16", "fp16", "no"]:
            with patch.object(
                sys,
                "argv",
                [
                    "wavedl-train",
                    "--model",
                    "cnn",
                    "--data_path",
                    "/fake/path.npz",
                    "--precision",
                    precision,
                ],
            ):
                args, _ = parse_args()
                assert args.precision == precision

    def test_compile_flag(self):
        """Test compile flag parsing."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "cnn",
                "--data_path",
                "/fake/path.npz",
                "--compile",
            ],
        ):
            args, _ = parse_args()
            assert args.compile is True

    def test_list_models_flag(self):
        """Test that --list_models flag is recognized."""
        from wavedl.train import parse_args

        with patch.object(sys, "argv", ["wavedl-train", "--list_models"]):
            args, _ = parse_args()
            assert args.list_models is True

    def test_launcher_list_models_shows_output_contract(self, capsys):
        """The installed CLI should identify the field-only architecture."""
        from wavedl.launcher import handle_fast_path_args

        with patch.object(sys, "argv", ["wavedl-train", "--list_models"]):
            assert handle_fast_path_args() == 0

        output = capsys.readouterr().out
        assert "unet_field" in output
        assert "dense 2D field" in output
        assert "cnn" in output
        assert "vector" in output

    def test_output_and_seed_arguments(self):
        """Test output directory and seed argument parsing."""
        from wavedl.train import parse_args

        with patch.object(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "cnn",
                "--data_path",
                "/fake/path.npz",
                "--output_dir",
                "/custom/output",
                "--seed",
                "42",
                "--workers",
                "8",
            ],
        ):
            args, _ = parse_args()
            assert args.output_dir == "/custom/output"
            assert args.seed == 42
            assert args.workers == 8


# ==============================================================================
# INFERENCE MODULE TESTS (wavedl.test)
# ==============================================================================
class TestComputeMetrics:
    """Tests for regression metrics computation."""

    def test_basic_metrics(self):
        """Test that basic metrics are computed correctly."""
        from wavedl.test import compute_metrics

        y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_pred = np.array([[1.1, 2.1], [3.1, 4.1], [5.1, 6.1]])

        metrics = compute_metrics(y_true, y_pred)

        assert "r2_score" in metrics
        assert "pearson_corr" in metrics
        assert "mae_avg" in metrics
        assert "rmse" in metrics

    def test_perfect_predictions(self):
        """Test metrics for perfect predictions."""
        from wavedl.test import compute_metrics

        y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_pred = y_true.copy()

        metrics = compute_metrics(y_true, y_pred)

        assert metrics["r2_score"] == pytest.approx(1.0)
        assert metrics["mae_avg"] == pytest.approx(0.0)
        assert metrics["rmse"] == pytest.approx(0.0)

    def test_per_parameter_mae(self):
        """Test that per-parameter MAE is computed."""
        from wavedl.test import compute_metrics

        y_true = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        y_pred = np.array([[1.1, 2.2, 3.3], [4.1, 5.2, 6.3]])

        metrics = compute_metrics(y_true, y_pred)

        assert metrics["mae_p0"] == pytest.approx(0.1, abs=1e-6)
        assert metrics["mae_p1"] == pytest.approx(0.2, abs=1e-6)
        assert metrics["mae_p2"] == pytest.approx(0.3, abs=1e-6)

    def test_single_sample_handling(self):
        """Test that single sample case is handled gracefully."""
        from wavedl.test import compute_metrics

        y_true = np.array([[1.0, 2.0]])
        y_pred = np.array([[1.5, 2.5]])

        metrics = compute_metrics(y_true, y_pred)

        assert np.isnan(metrics["r2_score"])
        assert np.isnan(metrics["pearson_corr"])
        assert metrics["mae_avg"] == pytest.approx(0.5)


class TestModelWithDenormalization:
    """Tests for the ONNX denormalization wrapper."""

    def test_wraps_model(self):
        """Test that wrapper correctly wraps a model."""
        from wavedl.test import ModelWithDenormalization

        base_model = nn.Linear(10, 3)
        scaler_mean = np.array([0.0, 1.0, 2.0])
        scaler_scale = np.array([1.0, 2.0, 3.0])

        wrapper = ModelWithDenormalization(base_model, scaler_mean, scaler_scale)

        assert hasattr(wrapper, "model")
        assert hasattr(wrapper, "scaler_mean")
        assert hasattr(wrapper, "scaler_scale")

    def test_denormalization_output(self):
        """Test that forward pass applies denormalization correctly."""
        from wavedl.test import ModelWithDenormalization

        class ConstantModel(nn.Module):
            def forward(self, x):
                return torch.zeros(x.size(0), 3)

        wrapper = ModelWithDenormalization(
            ConstantModel(),
            np.array([10.0, 20.0, 30.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        output = wrapper(torch.randn(2, 10))
        expected = torch.tensor([[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]])
        assert torch.allclose(output, expected)

    def test_buffers_are_registered(self):
        """Test that scaler values are registered as buffers."""
        from wavedl.test import ModelWithDenormalization

        wrapper = ModelWithDenormalization(
            nn.Linear(10, 3),
            np.array([0.0, 1.0, 2.0]),
            np.array([1.0, 2.0, 3.0]),
        )

        buffer_names = [name for name, _ in wrapper.named_buffers()]
        assert "scaler_mean" in buffer_names
        assert "scaler_scale" in buffer_names


# ==============================================================================
# HPO MODULE TESTS (wavedl.hpo - requires optuna)
# ==============================================================================
try:
    import optuna

    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


@pytest.mark.skipif(not HAS_OPTUNA, reason="optuna not installed")
class TestHPOConstants:
    """Tests for HPO default configuration constants."""

    @pytest.fixture(autouse=True)
    def import_hpo(self):
        """Import HPO module for tests."""
        from wavedl.hpo import (
            DEFAULT_LOSSES,
            DEFAULT_MODELS,
            DEFAULT_OPTIMIZERS,
            DEFAULT_SCHEDULERS,
            DENSE_MODELS,
            MEDIUM_LOSSES,
            MEDIUM_MODELS,
            MEDIUM_OPTIMIZERS,
            MEDIUM_SCHEDULERS,
            QUICK_LOSSES,
            QUICK_MODELS,
            QUICK_OPTIMIZERS,
            QUICK_SCHEDULERS,
        )

        self.DEFAULT_MODELS = DEFAULT_MODELS
        self.DENSE_MODELS = DENSE_MODELS
        self.DEFAULT_OPTIMIZERS = DEFAULT_OPTIMIZERS
        self.DEFAULT_SCHEDULERS = DEFAULT_SCHEDULERS
        self.DEFAULT_LOSSES = DEFAULT_LOSSES
        self.QUICK_MODELS = QUICK_MODELS
        self.QUICK_OPTIMIZERS = QUICK_OPTIMIZERS
        self.QUICK_SCHEDULERS = QUICK_SCHEDULERS
        self.QUICK_LOSSES = QUICK_LOSSES
        self.MEDIUM_MODELS = MEDIUM_MODELS
        self.MEDIUM_OPTIMIZERS = MEDIUM_OPTIMIZERS
        self.MEDIUM_SCHEDULERS = MEDIUM_SCHEDULERS
        self.MEDIUM_LOSSES = MEDIUM_LOSSES

    def test_default_lists_not_empty(self):
        """Test that all default lists are populated."""
        assert len(self.DEFAULT_MODELS) > 0
        assert self.DENSE_MODELS == [
            "unet_field",
            "inversionnet",
            "inversionnet_resize",
        ]
        assert len(self.DEFAULT_OPTIMIZERS) > 0
        assert len(self.DEFAULT_SCHEDULERS) > 0
        assert len(self.DEFAULT_LOSSES) > 0

    def test_quick_lists_are_subsets(self):
        """Test that quick lists are subsets of default lists."""
        for opt in self.QUICK_OPTIMIZERS:
            assert opt in self.DEFAULT_OPTIMIZERS
        for sched in self.QUICK_SCHEDULERS:
            assert sched in self.DEFAULT_SCHEDULERS
        for loss in self.QUICK_LOSSES:
            assert loss in self.DEFAULT_LOSSES

    def test_medium_lists_are_subsets(self):
        """Test that medium lists are subsets of default lists."""
        for model in self.MEDIUM_MODELS:
            assert model in self.DEFAULT_MODELS
        for opt in self.MEDIUM_OPTIMIZERS:
            assert opt in self.DEFAULT_OPTIMIZERS
        for sched in self.MEDIUM_SCHEDULERS:
            assert sched in self.DEFAULT_SCHEDULERS
        for loss in self.MEDIUM_LOSSES:
            assert loss in self.DEFAULT_LOSSES

    def test_medium_larger_than_quick(self):
        """Test that medium lists are larger than or equal to quick lists."""
        assert len(self.MEDIUM_MODELS) >= len(self.QUICK_MODELS)
        assert len(self.MEDIUM_OPTIMIZERS) >= len(self.QUICK_OPTIMIZERS)
        assert len(self.MEDIUM_SCHEDULERS) >= len(self.QUICK_SCHEDULERS)
        assert len(self.MEDIUM_LOSSES) >= len(self.QUICK_LOSSES)


@pytest.mark.skipif(not HAS_OPTUNA, reason="optuna not installed")
class TestHPOObjective:
    """Tests for Optuna objective function creation."""

    def test_returns_callable(self):
        """Test that create_objective returns a callable."""
        from wavedl.hpo import create_objective

        args = MagicMock()
        args.data_path = "/fake/path.npz"
        args.max_epochs = 10
        args.quick = False
        args.medium = False
        args.inprocess = False
        args.seed = 2025
        args.timeout = 3600
        args.models = None
        args.optimizers = None
        args.schedulers = None
        args.losses = None
        args.batch_sizes = None
        args.n_jobs = 1

        objective = create_objective(args)
        assert callable(objective)

    def test_returns_callable_with_medium(self):
        """Test that create_objective works with --medium mode."""
        from wavedl.hpo import create_objective

        args = MagicMock()
        args.data_path = "/fake/path.npz"
        args.max_epochs = 10
        args.quick = False
        args.medium = True
        args.inprocess = False
        args.seed = 2025
        args.timeout = 3600
        args.models = None
        args.optimizers = None
        args.schedulers = None
        args.losses = None
        args.batch_sizes = None
        args.n_jobs = 1

        objective = create_objective(args)
        assert callable(objective)

    def test_returns_callable_with_inprocess(self):
        """Test that create_objective works with --inprocess mode."""
        from wavedl.hpo import create_objective

        args = MagicMock()
        args.data_path = "/fake/path.npz"
        args.max_epochs = 10
        args.quick = True
        args.medium = False
        args.inprocess = True
        args.seed = 2025
        args.timeout = 3600
        args.models = None
        args.optimizers = None
        args.schedulers = None
        args.losses = None
        args.batch_sizes = None
        args.n_jobs = 1

        objective = create_objective(args)
        assert callable(objective)

    def test_dense_targets_select_field_models(self):
        """Dense HPO defaults must not launch trials with vector-only models."""
        from wavedl.hpo import _resolve_models_for_target

        assert _resolve_models_for_target((2, 32, 48)) == [
            "unet_field",
            "inversionnet",
            "inversionnet_resize",
        ]

    def test_dense_targets_use_smaller_default_batches(self):
        """Field sweeps should avoid the vector-oriented batch-size defaults."""
        from wavedl.hpo import _resolve_batch_sizes

        assert _resolve_batch_sizes((2, 32, 48)) == [1, 2, 4, 8]
        assert _resolve_batch_sizes((2, 32, 48), [2, 6]) == [2, 6]

    def test_hpo_detects_scalar_field_shape(self, tmp_path):
        """HPO canonicalizes scalar maps before selecting its model space."""
        from wavedl.hpo import _detect_target_shape

        data_path = tmp_path / "field.npz"
        np.savez(
            data_path,
            input_train=np.zeros((3, 8, 8), dtype=np.float32),
            output_train=np.zeros((3, 5, 6), dtype=np.float32),
        )

        assert _detect_target_shape(str(data_path)) == (1, 5, 6)

    def test_dense_targets_reject_explicit_vector_model(self):
        """An explicit incompatible search space should fail before trials start."""
        from wavedl.hpo import _resolve_models_for_target

        with pytest.raises(ValueError, match="incompatible with dense 2D field"):
            _resolve_models_for_target((1, 32, 48), ["cnn", "unet_field"])

    def test_vector_targets_reject_field_only_model(self):
        """Field-only architectures should not enter a vector HPO sweep."""
        from wavedl.hpo import _resolve_models_for_target

        with pytest.raises(ValueError, match="incompatible with vector"):
            _resolve_models_for_target((3,), ["unet_field"])

    def test_direct_dense_objective_uses_field_search_space(self):
        """create_objective remains target-aware outside the CLI main path."""
        from wavedl.hpo import create_objective

        args = MagicMock()
        args.data_path = "/fake/field.npz"
        args.target_shape = (2, 8, 9)
        args.max_epochs = 1
        args.quick = False
        args.medium = False
        args.inprocess = True
        args.seed = 2025
        args.timeout = 30
        args.models = None
        args.optimizers = ["adamw"]
        args.schedulers = ["plateau"]
        args.losses = ["mse"]
        args.batch_sizes = None
        args.n_jobs = 1

        choices_seen = {}
        trial = MagicMock()
        trial.number = 0

        def choose(name, choices):
            choices_seen[name] = list(choices)
            return choices[0]

        trial.suggest_categorical.side_effect = choose
        trial.suggest_float.side_effect = lambda _name, low, _high, **_kw: low
        trial.suggest_int.side_effect = lambda _name, low, _high, **_kw: low

        with patch(
            "wavedl.train.train_single_trial",
            return_value={
                "pruned": False,
                "best_val_loss": 0.5,
                "epochs_trained": 1,
            },
        ):
            assert create_objective(args)(trial) == 0.5

        assert choices_seen["model"] == [
            "unet_field",
            "inversionnet",
            "inversionnet_resize",
        ]
        assert choices_seen["batch_size"] == [1, 2, 4, 8]

    def test_hpo_model_kwargs_forwarding_and_validation(self):
        """create_objective validates model_kwargs and forwards them to trials."""
        import json
        from pathlib import Path
        from types import SimpleNamespace

        from wavedl.hpo import create_objective

        base = {
            "data_path": "/fake/field.npz",
            "target_shape": (1, 16, 16),
            "in_channels": 1,
            "max_epochs": 1,
            "quick": False,
            "medium": False,
            "inprocess": True,
            "seed": 2025,
            "timeout": 30,
            "models": ["inversionnet_resize"],
            "optimizers": ["adamw"],
            "schedulers": ["plateau"],
            "losses": ["mse"],
            "batch_sizes": [2],
            "n_jobs": 1,
            "import_modules": [],
            "allow_pickle": False,
            "model_kwargs": {"base_channels": 4, "upsample_mode": "nearest"},
        }

        # Invalid override rejected upfront
        bad_args = SimpleNamespace(**{**base, "model_kwargs": {"not_a_key": 1}})
        with pytest.raises(ValueError, match="Unknown model_kwargs"):
            create_objective(bad_args)

        trial = MagicMock()
        trial.number = 0
        trial.suggest_categorical.side_effect = lambda _name, choices: choices[0]
        trial.suggest_float.side_effect = lambda _name, low, _high, **_kw: low
        trial.suggest_int.side_effect = lambda _name, low, _high, **_kw: low

        # In-process mode forwards model_kwargs dict to train_single_trial
        captured = {}

        def fake_trial(**kwargs):
            captured.update(kwargs)
            return {"pruned": False, "best_val_loss": 0.25, "epochs_trained": 1}

        with patch("wavedl.train.train_single_trial", side_effect=fake_trial):
            assert create_objective(SimpleNamespace(**base))(trial) == 0.25
        assert captured["model_kwargs"] == {
            "base_channels": 4,
            "upsample_mode": "nearest",
        }

        # Subprocess mode appends --model_kwargs JSON argument
        sub_args = SimpleNamespace(**{**base, "inprocess": False})
        seen_cmd = {}

        def fake_run(cmd, **_kwargs):
            seen_cmd["cmd"] = cmd
            out_dir = Path(cmd[cmd.index("--output_dir") + 1])
            (out_dir / "training_history.csv").write_text(
                "epoch,val_loss\n1,0.3\n", encoding="utf-8"
            )
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("subprocess.run", side_effect=fake_run):
            assert create_objective(sub_args)(trial) == pytest.approx(0.3)
        idx = seen_cmd["cmd"].index("--model_kwargs")
        assert json.loads(seen_cmd["cmd"][idx + 1]) == {
            "base_channels": 4,
            "upsample_mode": "nearest",
        }

    def test_inprocess_forces_single_job(self):
        """Test that --inprocess mode overrides n_jobs to 1.

        Regression test: n_jobs was passed through unconditionally, allowing
        multiple in-process trials to contend for the same GPU.

        This test calls hpo.main() directly to exercise the full
        parse_args → n_jobs override → optimize production path.
        """
        from wavedl import hpo

        captured_n_jobs = {}

        def mock_optimize(objective, **kwargs):
            """Capture n_jobs as received by study.optimize."""
            captured_n_jobs["value"] = kwargs.get("n_jobs")

        with (
            patch.object(
                sys,
                "argv",
                [
                    "wavedl-hpo",
                    "--data_path",
                    "/fake/path.npz",
                    "--n_trials",
                    "1",
                    "--n_jobs",
                    "4",  # user requests 4 parallel
                    "--inprocess",
                    "--quick",
                    "--storage",
                    "none",
                ],
            ),
            patch("pathlib.Path.exists", return_value=True),
            patch("wavedl.hpo._detect_target_shape", return_value=(3,)),
            patch("wavedl.hpo._detect_input_channels", return_value=1),
            patch("optuna.create_study") as mock_study,
            patch("builtins.open", MagicMock()),  # suppress file output
        ):
            # Build a fake completed trial
            mock_trial = MagicMock()
            mock_trial.state = optuna.trial.TrialState.COMPLETE
            mock_trial.number = 0
            mock_trial.value = 0.01
            mock_trial.params = {"model": "cnn"}

            mock_study.return_value.optimize = mock_optimize
            mock_study.return_value.trials = [mock_trial]
            mock_study.return_value.best_trial = mock_trial
            mock_study.return_value.best_value = 0.01
            mock_study.return_value.best_params = {"model": "cnn"}

            hpo.main()

        assert captured_n_jobs["value"] == 1, (
            "In-process mode should override n_jobs to 1 to prevent "
            "GPU memory contention"
        )


@pytest.mark.skipif(not HAS_OPTUNA, reason="optuna not installed")
class TestHPOIntegration:
    """Integration tests for HPO configuration against registries."""

    def test_all_default_optimizers_are_valid(self):
        """Test that all default optimizers exist in registry."""
        from wavedl.hpo import DEFAULT_OPTIMIZERS
        from wavedl.utils import list_optimizers

        available = list_optimizers()
        for opt in DEFAULT_OPTIMIZERS:
            assert opt in available

    def test_all_default_schedulers_are_valid(self):
        """Test that all default schedulers exist in registry."""
        from wavedl.hpo import DEFAULT_SCHEDULERS
        from wavedl.utils import list_schedulers

        available = list_schedulers()
        for sched in DEFAULT_SCHEDULERS:
            assert sched in available

    def test_all_default_losses_are_valid(self):
        """Test that all default losses exist in registry."""
        from wavedl.hpo import DEFAULT_LOSSES
        from wavedl.utils import list_losses

        available = list_losses()
        for loss in DEFAULT_LOSSES:
            assert loss in available

    def test_all_medium_optimizers_are_valid(self):
        """Test that all medium optimizers exist in registry."""
        from wavedl.hpo import MEDIUM_OPTIMIZERS
        from wavedl.utils import list_optimizers

        available = list_optimizers()
        for opt in MEDIUM_OPTIMIZERS:
            assert opt in available

    def test_all_medium_schedulers_are_valid(self):
        """Test that all medium schedulers exist in registry."""
        from wavedl.hpo import MEDIUM_SCHEDULERS
        from wavedl.utils import list_schedulers

        available = list_schedulers()
        for sched in MEDIUM_SCHEDULERS:
            assert sched in available

    def test_all_medium_losses_are_valid(self):
        """Test that all medium losses exist in registry."""
        from wavedl.hpo import MEDIUM_LOSSES
        from wavedl.utils import list_losses

        available = list_losses()
        for loss in MEDIUM_LOSSES:
            assert loss in available


# ==============================================================================
# LAUNCHER MODULE TESTS (wavedl.launcher)
# ==============================================================================
class TestHPCDetectGPUs:
    """Tests for GPU auto-detection functionality."""

    def test_no_nvidia_smi(self):
        """Test fallback when nvidia-smi is not available."""
        from wavedl.launcher import detect_gpus

        with patch("shutil.which", return_value=None):
            assert detect_gpus() == 1

    def test_nvidia_smi_success(self):
        """Test successful GPU detection."""
        from wavedl.launcher import detect_gpus

        mock_result = MagicMock()
        mock_result.stdout = "GPU 0: A100\nGPU 1: A100\nGPU 2: A100\n"

        with (
            patch("shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch("subprocess.run", return_value=mock_result),
        ):
            assert detect_gpus() == 3

    def test_nvidia_smi_failure(self):
        """Test fallback when nvidia-smi fails."""
        import subprocess

        from wavedl.launcher import detect_gpus

        with (
            patch("shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch(
                "subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "nvidia-smi"),
            ),
        ):
            assert detect_gpus() == 1

    def test_empty_nvidia_smi_output(self):
        """Test GPU detection returns 0 (then fallback 1) on empty nvidia-smi output.

        Regression test: ''.split('\n') yields [''], which has len 1,
        incorrectly reporting 1 GPU on a machine with none.
        """
        from wavedl.launcher import detect_gpus

        mock_result = MagicMock()
        mock_result.stdout = ""  # Empty output

        with (
            patch("shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch("subprocess.run", return_value=mock_result),
        ):
            # gpu_count is 0, so falls through to "No GPUs detected" fallback
            assert detect_gpus() == 1


class TestHPCEnvironment:
    """Tests for HPC environment configuration."""

    def test_sets_default_env_vars(self, tmp_path, monkeypatch):
        """Test that default environment variables are set when home is not writable."""
        from wavedl.launcher import setup_environment

        env_vars = [
            "MPLCONFIGDIR",
            "WANDB_MODE",
            "WANDB_DIR",
            "WANDB_CACHE_DIR",
            "WANDB_CONFIG_DIR",
            "TORCH_HOME",
            "HF_HOME",
            "TRITON_CACHE_DIR",
            "XDG_CACHE_HOME",
            "FONTCONFIG_CACHE",
        ]
        for var in env_vars:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)

        # Mock home directory as non-writable (simulates HPC environment)
        with patch("os.access", return_value=False):
            setup_environment()
            assert "MPLCONFIGDIR" in os.environ
            assert os.environ["WANDB_MODE"] == "offline"
            assert str(tmp_path) in os.environ["MPLCONFIGDIR"]


class TestHPCParseArgs:
    """Tests for HPC argument parsing."""

    def test_default_values(self):
        """Test default argument values."""
        from wavedl.launcher import parse_args

        with patch.object(sys, "argv", ["wavedl-hpc"]):
            args, remaining = parse_args()

            assert args.num_gpus is None
            assert args.num_machines == 1
            assert args.mixed_precision == "bf16"
            assert remaining == []

    def test_passthrough_args(self):
        """Test that unknown args are passed through to train.py."""
        from wavedl.launcher import parse_args

        with patch.object(
            sys,
            "argv",
            ["wavedl-hpc", "--num_gpus", "2", "--model", "cnn", "--epochs", "100"],
        ):
            args, remaining = parse_args()

            assert args.num_gpus == 2
            assert "--model" in remaining
            assert "cnn" in remaining


class TestHPCPrintSummary:
    """Tests for training summary output."""

    def test_success_message(self, capsys):
        """Test success summary output."""
        from wavedl.launcher import print_summary

        print_summary(
            exit_code=0,
            wandb_enabled=True,
            wandb_mode="offline",
            wandb_dir="/tmp/wandb",
        )

        captured = capsys.readouterr()
        assert "Training completed successfully" in captured.out
        assert "wandb sync" in captured.out

    def test_failure_message(self, capsys):
        """Test failure summary output."""
        from wavedl.launcher import print_summary

        print_summary(
            exit_code=1,
            wandb_enabled=True,
            wandb_mode="offline",
            wandb_dir="/tmp/wandb",
        )

        captured = capsys.readouterr()
        assert "Training failed" in captured.out

    def test_success_without_wandb(self, capsys):
        """Test success message when wandb is disabled."""
        from wavedl.launcher import print_summary

        print_summary(
            exit_code=0,
            wandb_enabled=False,
            wandb_mode="offline",
            wandb_dir="/tmp/wandb",
        )

        captured = capsys.readouterr()
        assert "Training completed successfully" in captured.out
        assert "wandb sync" not in captured.out


# ==============================================================================
# TRAINING MODULE CACHE SETUP TESTS
# ==============================================================================
class TestHPCCacheSetup:
    """Tests for HPC cache directory setup in wavedl.utils."""

    _CACHE_ENV_VARS = (
        "TORCH_HOME",
        "HF_HOME",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "FONTCONFIG_CACHE",
    )

    def test_setup_hpc_cache_dirs_respects_existing_env(self, tmp_path, monkeypatch):
        """Test that setup_hpc_cache_dirs respects existing environment variables."""
        from wavedl.utils import setup_hpc_cache_dirs

        for var in self._CACHE_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TORCH_HOME", "/custom/torch/path")

        setup_hpc_cache_dirs()
        # Should not overwrite user-set value
        assert os.environ["TORCH_HOME"] == "/custom/torch/path"

    def test_setup_hpc_cache_dirs_callable(self, tmp_path, monkeypatch):
        """Test that setup_hpc_cache_dirs can be called without error."""
        from wavedl.utils import setup_hpc_cache_dirs

        for var in self._CACHE_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)

        # Should not raise any exceptions
        setup_hpc_cache_dirs()

    def test_setup_hpc_cache_dirs_creates_dirs_when_home_not_writable(
        self, tmp_path, monkeypatch
    ):
        """Test that directories are created when home is not writable."""
        from wavedl.utils import setup_hpc_cache_dirs

        for var in self._CACHE_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.chdir(tmp_path)

        with patch("os.access", return_value=False):
            setup_hpc_cache_dirs()

        # Verify TORCH_HOME was set to a path in tmp_path
        torch_home = os.environ.get("TORCH_HOME", "")
        assert ".torch_cache" in torch_home
        assert str(tmp_path) in torch_home


class TestTrainSuppressLogging:
    """Tests for logging suppression context manager."""

    def test_suppress_accelerate_logging_restores_level(self):
        """Test that suppress_accelerate_logging restores original log level."""
        import logging

        from wavedl.train import suppress_accelerate_logging

        accelerate_logger = logging.getLogger("accelerate.checkpointing")
        original_level = accelerate_logger.level

        with suppress_accelerate_logging():
            assert accelerate_logger.level == logging.WARNING

        assert accelerate_logger.level == original_level


# ==============================================================================
# INFERENCE MODULE TESTS (wavedl.test) - EXTENDED
# ==============================================================================
class TestLoadCheckpoint:
    """Tests for checkpoint loading functionality."""

    def test_load_checkpoint_success(self, temp_checkpoint_dir):
        """Test successful checkpoint loading (legacy .pkl requires allow_pickle=True)."""
        from wavedl.test import load_checkpoint

        with pytest.raises(ValueError, match="--allow_pickle"):
            load_checkpoint(
                temp_checkpoint_dir,
                in_shape=(64, 64),
                out_size=5,
                model_name="cnn",
            )

        model, scaler = load_checkpoint(
            temp_checkpoint_dir,
            in_shape=(64, 64),
            out_size=5,
            model_name="cnn",
            allow_pickle=True,
        )

        assert model is not None
        assert hasattr(scaler, "mean_")
        assert hasattr(scaler, "scale_")

    def test_load_checkpoint_auto_detects_model(self, temp_checkpoint_dir):
        """Test that model is auto-detected from metadata."""
        from wavedl.test import load_checkpoint

        model, _scaler = load_checkpoint(
            temp_checkpoint_dir,
            in_shape=(64, 64),
            out_size=5,
            model_name=None,  # Auto-detect
            allow_pickle=True,
        )

        assert model is not None

    def test_load_checkpoint_missing_raises(self):
        """Test that missing checkpoint raises FileNotFoundError."""
        from wavedl.test import load_checkpoint

        with pytest.raises(FileNotFoundError):
            load_checkpoint(
                "/nonexistent/checkpoint",
                in_shape=(64, 64),
                out_size=5,
            )


class TestRunInference:
    """Tests for batch inference functionality."""

    def test_run_inference_produces_correct_shape(self):
        """Test that inference produces correct output shape."""
        from wavedl.models.cnn import CNN
        from wavedl.test import run_inference

        model = CNN(in_shape=(64, 64), out_size=5)
        X = torch.randn(20, 1, 64, 64)

        predictions = run_inference(model, X, batch_size=8)

        assert predictions.shape == (20, 5)
        assert isinstance(predictions, np.ndarray)

    def test_run_inference_single_sample(self):
        """Test inference with single sample."""
        from wavedl.models.cnn import CNN
        from wavedl.test import run_inference

        model = CNN(in_shape=(32, 32), out_size=3)
        X = torch.randn(1, 1, 32, 32)

        predictions = run_inference(model, X, batch_size=1)

        assert predictions.shape == (1, 3)

    def test_run_inference_deterministic(self):
        """Test that inference is deterministic in eval mode."""
        from wavedl.models.cnn import CNN
        from wavedl.test import run_inference

        model = CNN(in_shape=(32, 32), out_size=3)
        X = torch.randn(10, 1, 32, 32)

        pred1 = run_inference(model, X, batch_size=4)
        pred2 = run_inference(model, X, batch_size=4)

        np.testing.assert_array_almost_equal(pred1, pred2)


class TestSavePredictions:
    """Tests for prediction saving functionality."""

    def test_save_predictions_creates_csv(self, temp_dir):
        """Test that save_predictions creates a valid CSV file."""
        from wavedl.test import save_predictions

        y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_pred = np.array([[1.1, 2.1], [3.1, 4.1], [5.1, 6.1]])
        output_path = os.path.join(temp_dir, "predictions.csv")

        save_predictions(y_true, y_pred, output_path)

        assert os.path.exists(output_path)

        # Verify CSV content
        import pandas as pd

        df = pd.read_csv(output_path)
        assert "True_P0" in df.columns
        assert "Pred_P0" in df.columns
        assert "Error_P0" in df.columns
        assert len(df) == 3

    def test_save_predictions_with_param_names(self, temp_dir):
        """Test save_predictions with custom parameter names."""
        from wavedl.test import save_predictions

        y_true = np.array([[1.0, 2.0, 3.0]])
        y_pred = np.array([[1.1, 2.1, 3.1]])
        output_path = os.path.join(temp_dir, "predictions.csv")
        param_names = ["height", "velocity", "density"]

        save_predictions(y_true, y_pred, output_path, param_names=param_names)

        import pandas as pd

        df = pd.read_csv(output_path)
        assert "True_height" in df.columns
        assert "Pred_velocity" in df.columns


class TestPrintResults:
    """Tests for result printing functionality."""

    def test_print_results_outputs_metrics(self, capsys):
        """Test that print_results outputs expected metrics."""
        from wavedl.test import compute_metrics, print_results

        y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_pred = np.array([[1.1, 2.1], [3.1, 4.1], [5.1, 6.1]])
        metrics = compute_metrics(y_true, y_pred)

        print_results(y_true, y_pred, metrics)

        captured = capsys.readouterr()
        assert "R² Score" in captured.out
        assert "Pearson" in captured.out
        assert "MAE" in captured.out


@pytest.mark.skipif(not HAS_ONNX, reason="onnx not installed")
class TestONNXExport:
    """Tests for ONNX export functionality."""

    def test_export_creates_file(self, temp_dir):
        """Test that ONNX export creates a file."""
        from wavedl.models.cnn import CNN
        from wavedl.test import export_to_onnx

        model = CNN(in_shape=(32, 32), out_size=3)
        sample_input = torch.randn(1, 1, 32, 32)
        output_path = os.path.join(temp_dir, "model.onnx")

        success = export_to_onnx(model, sample_input, output_path, validate=False)

        assert success
        assert os.path.exists(output_path)

    def test_export_with_denormalization(self, temp_dir, mock_scaler):
        """Test ONNX export with denormalization layer."""
        from wavedl.models.cnn import CNN
        from wavedl.test import export_to_onnx

        model = CNN(in_shape=(32, 32), out_size=5)
        sample_input = torch.randn(1, 1, 32, 32)
        output_path = os.path.join(temp_dir, "model_denorm.onnx")

        success = export_to_onnx(
            model,
            sample_input,
            output_path,
            scaler=mock_scaler,
            include_denorm=True,
            validate=False,
        )

        assert success
        assert os.path.exists(output_path)

    def test_export_creates_output_dir(self, temp_dir):
        """Nested output directories are created automatically for export."""
        from wavedl.models.cnn import CNN
        from wavedl.test import export_to_onnx

        model = CNN(in_shape=(32, 32), out_size=3)
        sample_input = torch.randn(1, 1, 32, 32)

        # Missing parent directories should be created by the export helper.
        nested_dir = os.path.join(temp_dir, "nonexistent", "subdir")
        output_path = os.path.join(nested_dir, "model.onnx")
        result = export_to_onnx(model, sample_input, output_path, validate=False)
        assert result
        assert os.path.isfile(output_path)

        # Part 2: succeeds when callers create parent dirs (production pattern)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        result = export_to_onnx(model, sample_input, output_path, validate=False)
        assert result, "ONNX export should succeed with existing parent directories"
        assert os.path.exists(output_path), "ONNX file should exist after export"

    def test_get_onnx_model_info(self, temp_dir):
        """Test ONNX model info extraction."""
        from wavedl.models.cnn import CNN
        from wavedl.test import export_to_onnx, get_onnx_model_info

        model = CNN(in_shape=(32, 32), out_size=3)
        sample_input = torch.randn(1, 1, 32, 32)
        output_path = os.path.join(temp_dir, "model.onnx")

        export_to_onnx(model, sample_input, output_path, validate=False)
        info = get_onnx_model_info(output_path)

        assert "input_name" in info or "error" in info
        if "error" not in info:
            assert "output_name" in info
            assert "file_size_mb" in info


class TestLoadDataForInference:
    """Tests for inference data loading."""

    def test_load_data_for_inference_npz(self, temp_dir):
        """Test loading NPZ data for inference."""
        from wavedl.test import load_data_for_inference

        X = np.random.randn(20, 64, 64).astype(np.float32)
        y = np.random.randn(20, 5).astype(np.float32)
        path = os.path.join(temp_dir, "test.npz")
        np.savez(path, input_test=X, output_test=y)

        X_loaded, y_loaded = load_data_for_inference(path)

        assert X_loaded.shape == (20, 1, 64, 64)  # Channel added
        assert y_loaded.shape == (20, 5)

    def test_load_data_for_inference_without_targets(self, temp_dir):
        """Test loading data without target values."""
        from wavedl.test import load_data_for_inference

        X = np.random.randn(10, 32, 32).astype(np.float32)
        path = os.path.join(temp_dir, "inputs_only.npz")
        np.savez(path, input_test=X)

        X_loaded, y_loaded = load_data_for_inference(path)

        assert X_loaded.shape == (10, 1, 32, 32)
        assert y_loaded is None


# ==============================================================================
# SAFETENSORS HANDLING TESTS
# ==============================================================================
class TestSafetensorsHandling:
    """Tests for safetensors checkpoint loading behavior."""

    def test_safetensors_unavailable_gives_helpful_error(
        self, temp_checkpoint_dir_safetensors
    ):
        """Test that helpful ImportError is raised when safetensors unavailable."""
        import wavedl.test as test_module

        # Mock HAS_SAFETENSORS to False to simulate safetensors not installed
        with (
            patch.object(test_module, "HAS_SAFETENSORS", False),
            pytest.raises(ImportError, match="safetensors"),
        ):
            test_module.load_checkpoint(
                temp_checkpoint_dir_safetensors,
                in_shape=(64, 64),
                out_size=5,
                model_name="cnn",
                allow_pickle=True,
            )


# ==============================================================================
# SCALER PORTABILITY TESTS
# ==============================================================================
class TestScalerPortability:
    """Tests for scaler checkpoint portability."""

    def test_scaler_overwrite_on_retrain(self, temp_dir):
        """Test that scaler is overwritten (not stale) when saving best checkpoint.

        Regression test: calls the production _save_best_checkpoint function
        (with a mocked accelerator) to verify that scaler.pkl is copied from
        output_dir into best_checkpoint/, replacing any stale version.
        """
        from wavedl.train import _save_best_checkpoint

        # Setup directories matching production layout
        output_dir = temp_dir
        ckpt_dir = os.path.join(temp_dir, "best_checkpoint")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Create "old" scaler in checkpoint (simulates previous training)
        old_scaler = {"version": 1, "mean": 0.0, "std": 1.0}
        with open(os.path.join(ckpt_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(old_scaler, f)

        # Create "new" scaler in output_dir (simulates new training run)
        new_scaler = {"version": 2, "mean": 0.5, "std": 2.0}
        with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(new_scaler, f)

        # Mock accelerator and model so we can call _save_best_checkpoint
        mock_accelerator = MagicMock()
        mock_accelerator.is_main_process = True
        mock_accelerator.save_state = MagicMock()
        mock_accelerator.unwrap_model = MagicMock(
            return_value=MagicMock(state_dict=MagicMock(return_value={}))
        )

        mock_args = MagicMock()
        mock_args.output_dir = output_dir
        mock_args.model = "cnn"

        mock_logger = MagicMock()

        _save_best_checkpoint(
            accelerator=mock_accelerator,
            model=MagicMock(),
            args=mock_args,
            epoch=5,
            best_val_loss=0.01,
            in_shape=(32, 32),
            out_dim=3,
            scaler=None,  # not used by function
            logger=mock_logger,
        )

        # Verify the checkpoint now has the NEW scaler, not stale old one
        with open(os.path.join(ckpt_dir, "scaler.pkl"), "rb") as f:
            loaded_scaler = pickle.load(f)

        assert loaded_scaler["version"] == 2, (
            "Scaler in checkpoint should be overwritten with latest version"
        )
        assert loaded_scaler["mean"] == 0.5
        assert loaded_scaler["std"] == 2.0


# ==============================================================================
# AUDIT REGRESSION TESTS (UNWRAP, CHECKPOINT MTIME, SPATIAL DENORM)
# ==============================================================================
class TestAuditRegressions:
    """Regression tests for checkpoint unwrap, mtime resolution, and spatial ONNX denorm."""

    def test_unwrap_compiled_model_ignores_custom_module_child(self):
        """Custom nn.Module with a child named `self.module` must not be unwrapped."""
        from wavedl.train import _unwrap_compiled_model

        class CustomWithModuleAttr(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.module = torch.nn.Linear(4, 2)
                self.head = torch.nn.Linear(2, 1)

        custom = CustomWithModuleAttr()
        accel = MagicMock()
        accel.unwrap_model = lambda m: m
        assert _unwrap_compiled_model(accel, custom) is custom

        # Simulated torch.compile OptimizedModule exposes `_orig_mod`
        wrapper = torch.nn.Module()
        wrapper._orig_mod = custom
        assert _unwrap_compiled_model(accel, wrapper) is custom

    def test_load_checkpoint_prefers_fresher_weights_file(self, tmp_path):
        """When both safetensors and pytorch_model.bin exist, newer mtime wins."""
        pytest.importorskip("safetensors.torch")
        from safetensors.torch import save_file
        from sklearn.preprocessing import StandardScaler

        from wavedl.models.cnn import CNN
        from wavedl.test import load_checkpoint
        from wavedl.utils.checkpoint_io import save_scaler

        ckpt_dir = tmp_path / "best_checkpoint"
        ckpt_dir.mkdir()

        scaler = StandardScaler()
        scaler.fit(np.zeros((4, 3), dtype=np.float32))
        save_scaler(scaler, ckpt_dir)

        m_old = CNN(in_shape=(32, 32), out_size=3)
        m_new = CNN(in_shape=(32, 32), out_size=3)
        with torch.no_grad():
            for p in m_old.parameters():
                p.fill_(0.125)
            for p in m_new.parameters():
                p.fill_(0.75)

        st_path = ckpt_dir / "model.safetensors"
        bin_path = ckpt_dir / "pytorch_model.bin"
        save_file(m_old.state_dict(), str(st_path))
        torch.save(m_new.state_dict(), bin_path)

        # Make pytorch_model.bin strictly newer than model.safetensors
        os.utime(st_path, (1_700_000_000, 1_700_000_000))
        os.utime(bin_path, (1_700_000_100, 1_700_000_100))

        loaded, _ = load_checkpoint(
            str(ckpt_dir), in_shape=(32, 32), out_size=3, model_name="cnn"
        )
        first_param = next(loaded.parameters())
        assert torch.allclose(first_param, torch.full_like(first_param, 0.75))

    def test_model_with_denormalization_broadcasts_4d_spatial_fields(self):
        """1D channel mean_/scale_ (C,) must broadcast cleanly over (N, C, H, W) outputs."""
        from wavedl.test import ModelWithDenormalization

        class DummyFieldModel(torch.nn.Module):
            def forward(self, x):
                return torch.ones(x.size(0), 2, 8, 8, dtype=x.dtype, device=x.device)

        mean = np.array([10.0, 20.0], dtype=np.float32)
        scale = np.array([2.0, 3.0], dtype=np.float32)
        wrapped = ModelWithDenormalization(DummyFieldModel(), mean, scale)

        out = wrapped(torch.zeros(3, 1, 8, 8))
        assert out.shape == (3, 2, 8, 8)
        assert torch.allclose(out[:, 0], torch.full((3, 8, 8), 12.0))
        assert torch.allclose(out[:, 1], torch.full((3, 8, 8), 23.0))


# ==============================================================================
# LAUNCHER PROCESS LIFECYCLE & DIRECT SINGLE-GPU LAUNCH TESTS
# ==============================================================================
class TestLauncherProcessLifecycle:
    """Tests for direct single-GPU launch, multi-GPU accelerate launch, and tree teardown."""

    def test_single_gpu_launches_train_directly_without_accelerate(self, monkeypatch):
        """Single-process runs bypass accelerate.commands.launch to avoid middleman signal bugs."""
        from types import SimpleNamespace

        from wavedl import launcher

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(launcher, "setup_environment", lambda: None)
        monkeypatch.setattr(launcher.subprocess, "run", fake_run)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wavedl-train",
                "--num_gpus",
                "1",
                "--model",
                "cnn",
                "--precision",
                "fp16",
                "--epochs",
                "5",
            ],
        )

        assert launcher.main() == 0
        assert captured == [
            [
                sys.executable,
                "-m",
                "wavedl.train",
                "--model",
                "cnn",
                "--epochs",
                "5",
                "--precision",
                "fp16",
            ]
        ]

    @pytest.mark.parametrize(
        ("extra_args", "expected_flag"),
        [
            (["--num_gpus", "2"], "--multi_gpu"),
            (
                [
                    "--num_gpus",
                    "1",
                    "--num_machines",
                    "2",
                    "--main_process_ip",
                    "10.0.0.1",
                ],
                "--num_machines=2",
            ),
            (
                ["--num_gpus", "1", "--dynamo_backend", "inductor"],
                "--dynamo_backend=inductor",
            ),
        ],
    )
    def test_multi_gpu_multinode_or_dynamo_uses_accelerate_launch(
        self, monkeypatch, extra_args, expected_flag
    ):
        """Multi-GPU, multi-node, and dynamo runs still route through accelerate.commands.launch."""
        from types import SimpleNamespace

        from wavedl import launcher

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(launcher, "setup_environment", lambda: None)
        monkeypatch.setattr(launcher.subprocess, "run", fake_run)
        monkeypatch.setattr(
            sys,
            "argv",
            ["wavedl-train", *extra_args, "--model", "cnn", "--precision", "no"],
        )

        assert launcher.main() == 0
        cmd = captured[0]
        assert cmd[:3] == [sys.executable, "-m", "accelerate.commands.launch"]
        assert expected_flag in cmd
        assert "--mixed_precision=no" in cmd
        assert cmd[-4:] == ["--model", "cnn", "--precision", "no"]
        assert "-m" in cmd[3:]
        assert "wavedl.train" in cmd

    def test_posix_process_tree_escalation_signals_descendants_without_self_pgrp(
        self, monkeypatch
    ):
        """POSIX teardown signals child and descendants without signaling launcher's own pgrp."""
        from wavedl import launcher

        killed: list[tuple[int, int]] = []
        killed_pgids: list[tuple[int, int]] = []

        class _FakeProc:
            pid = 2000

            def poll(self):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        monkeypatch.setattr(launcher.sys, "platform", "linux")
        monkeypatch.setattr(launcher.signal, "SIGKILL", 9, raising=False)
        monkeypatch.setattr(
            launcher, "_posix_descendant_pids", lambda pid: [2001, 2002]
        )
        monkeypatch.setattr(launcher.os, "getpgrp", lambda: 1000, raising=False)
        monkeypatch.setattr(
            launcher.os,
            "getpgid",
            lambda pid: 2002 if pid == 2002 else 1000,
            raising=False,
        )
        monkeypatch.setattr(
            launcher.os,
            "killpg",
            lambda pgid, sig: killed_pgids.append((pgid, sig)),
            raising=False,
        )
        monkeypatch.setattr(
            launcher.os,
            "kill",
            lambda pid, sig: killed.append((pid, sig)),
        )

        launcher._terminate_process_tree(_FakeProc(), force=True)

        # Separate descendant pgrp signaled, launcher's own pgrp (1000) never signaled
        assert killed_pgids == [(2002, 9)]
        assert killed == [(2002, 9), (2001, 9), (2000, 9)]

    def test_launcher_sigterm_escalates_via_process_tree_teardown(self, monkeypatch):
        """SIGTERM handler must break out of proc.wait() and invoke process-tree teardown."""
        import signal

        from wavedl import launcher

        tree_calls: list[bool] = []
        registered: dict[int, object] = {}

        class _FakeProc:
            pid = 99999

            def __init__(self):
                self.wait_calls = 0
                self._done = False

            def poll(self):
                return 0 if self._done else None

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls == 1:
                    handler = registered[signal.SIGTERM]
                    assert callable(handler)
                    handler(signal.SIGTERM, None)
                self._done = True
                return 143

        fake_proc = _FakeProc()

        def fake_terminate_tree(proc, *, force, job=None):
            tree_calls.append(force)

        def fake_signal(sig, handler):
            registered[sig] = handler
            return signal.SIG_DFL

        monkeypatch.setattr(launcher.signal, "signal", fake_signal)
        monkeypatch.setattr(launcher, "_terminate_process_tree", fake_terminate_tree)
        monkeypatch.setattr(launcher, "setup_environment", lambda: None)
        monkeypatch.setattr(launcher.subprocess, "Popen", lambda cmd: fake_proc)
        monkeypatch.setattr(
            sys, "argv", ["wavedl-train", "--num_gpus", "1", "--model", "cnn"]
        )

        code = launcher.main()
        assert code == 143
        assert tree_calls == [False]

    @pytest.mark.skipif(
        sys.platform != "win32", reason="Windows-only process-tree test"
    )
    def test_windows_process_tree_teardown_kills_grandchild_workers(self):
        """Both Win32 Job Object (even after leader exits) and taskkill /F /T kill grandchildren."""
        import ctypes
        import ctypes.wintypes as wt
        import subprocess
        import time

        from wavedl.launcher import _terminate_process_tree, _WindowsJobObject

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.OpenProcess.restype = wt.HANDLE
        k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
        k32.GetExitCodeProcess.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        def _is_alive(pid: int) -> bool:
            h = k32.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            code = wt.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok and code.value == 259)

        # 1) Dead-leader case: parent spawns grandchild and exits; Job Object reaps grandchild
        dead_leader_script = (
            "import subprocess, sys, time; "
            "time.sleep(0.15); "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print(c.pid, flush=True); "
            "sys.exit(0)"
        )
        job = _WindowsJobObject()
        proc1 = subprocess.Popen(
            [sys.executable, "-c", dead_leader_script],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert job.assign(proc1) is True
        assert proc1.stdout is not None
        gc1_pid = int(proc1.stdout.readline().strip())
        proc1.wait(timeout=5)
        assert _is_alive(gc1_pid) is True
        assert job.terminate() is True
        job.close()
        deadline = time.monotonic() + 3.0
        while _is_alive(gc1_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _is_alive(gc1_pid) is False

        # 2) Fallback taskkill /F /T path (job=None): kills both live child and grandchild
        live_tree_script = (
            "import subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print(c.pid, flush=True); "
            "time.sleep(30)"
        )
        proc2 = subprocess.Popen(
            [sys.executable, "-c", live_tree_script],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc2.stdout is not None
            gc2_pid = int(proc2.stdout.readline().strip())
            assert _is_alive(gc2_pid) is True
            _terminate_process_tree(proc2, force=True, job=None)
            proc2.wait(timeout=5)
            deadline = time.monotonic() + 3.0
            while _is_alive(gc2_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert _is_alive(gc2_pid) is False
        finally:
            if proc2.poll() is None:
                proc2.kill()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows CTRL_BREAK_EVENT test")
    def test_windows_ctrl_break_waits_for_emergency_checkpoint(self, tmp_path):
        """Live Windows CTRL_BREAK_EVENT must save interrupted_checkpoint before launcher exits."""
        import signal
        import subprocess
        import time

        data_npz = tmp_path / "train.npz"
        rng = np.random.default_rng(42)
        np.savez(
            data_npz,
            input_train=rng.normal(size=(32, 32)).astype(np.float32),
            output_train=rng.normal(size=(32, 2)).astype(np.float32),
        )
        out_dir = tmp_path / "run"

        env = os.environ.copy()
        env.pop("PYTHONUTF8", None)
        env.pop("PYTHONIOENCODING", None)
        env["ACCELERATE_USE_CPU"] = "true"
        env["PYTHONUNBUFFERED"] = "1"
        src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        env["PYTHONPATH"] = (
            src_root + os.pathsep + env["PYTHONPATH"]
            if env.get("PYTHONPATH")
            else src_root
        )

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "wavedl.launcher",
                "--num_gpus",
                "1",
                "--model",
                "cnn",
                "--data_path",
                str(data_npz),
                "--output_dir",
                str(out_dir),
                "--epochs",
                "500",
                "--batch_size",
                "2",
                "--workers",
                "0",
                "--precision",
                "no",
                "--save_every",
                "0",
                "--patience",
                "500",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            assert proc.stdout is not None
            started = False
            deadline = time.monotonic() + 60.0
            output_lines: list[str] = []
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                output_lines.append(line)
                if "1    |" in line:
                    started = True
                    break
            assert started, f"Training did not start:\n{''.join(output_lines)}"

            proc.send_signal(signal.CTRL_BREAK_EVENT)
            remaining_out, _ = proc.communicate(timeout=25.0)
            rc = proc.returncode
            # Emergency checkpoint must already be published at the exact moment launcher exits
            ckpt_weights = out_dir / "interrupted_checkpoint" / "model_weights.pth"
            full_log = "".join(output_lines) + (remaining_out or "")
            assert rc == 143, f"Expected rc=143, got {rc}:\n{full_log}"
            assert ckpt_weights.is_file(), (
                "interrupted_checkpoint was missing when launcher exited after "
                f"CTRL_BREAK_EVENT:\n{full_log}"
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_hpo_input_channels_help_matches_train(self):
        """HPO --input_channels help string must match train.py's --single_channel guidance."""
        from pathlib import Path

        hpo_src = (
            Path(__file__).resolve().parents[1] / "src" / "wavedl" / "hpo.py"
        ).read_text(encoding="utf-8")
        expected_help = (
            "Channels-first 2D input channel count; "
            "use --single_channel for shallow 3D volumes"
        )
        assert expected_help in hpo_src
        assert "or shallow 3D volumes" not in hpo_src.replace(
            "use --single_channel for shallow 3D volumes", ""
        )
