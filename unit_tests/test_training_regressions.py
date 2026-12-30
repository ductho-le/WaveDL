"""Regression coverage for dense metrics and cross-validation configuration."""

import logging
import sys

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

from wavedl.utils.metrics import StreamingFieldMetrics
from wavedl.utils.targets import flatten_targets_by_channel


@pytest.mark.parametrize("offset", [0.0, 1e9])
def test_streaming_field_metrics_match_full_metrics_with_large_offsets(offset):
    rng = np.random.default_rng(19)
    target = offset + rng.normal(size=(7, 2, 3, 5))
    prediction = target + rng.normal(scale=0.2, size=target.shape)
    scales = np.array([2.0, 7.0]).reshape(2, 1, 1)
    tracker = StreamingFieldMetrics(2, scales)
    for start in range(0, len(target), 3):
        tracker.update(target[start : start + 3], prediction[start : start + 3])
    r2, pcc, mae = tracker.compute()

    true_flat = flatten_targets_by_channel(target)
    pred_flat = flatten_targets_by_channel(prediction)
    expected_pcc = np.mean(
        [pearsonr(true_flat[:, c], pred_flat[:, c]).statistic for c in range(2)]
    )
    assert r2 == pytest.approx(r2_score(true_flat, pred_flat), abs=1e-8)
    assert pcc == pytest.approx(expected_pcc, abs=1e-8)
    np.testing.assert_allclose(
        mae, np.abs((prediction - target) * scales).mean((0, 2, 3))
    )


def test_streaming_field_metrics_constant_target_small_error_is_not_perfect():
    target = np.ones((3, 1, 2, 2))
    tracker = StreamingFieldMetrics(1, np.ones((1, 1, 1)))
    tracker.update(target, target + 1e-8)
    r2, pcc, _mae = tracker.compute()
    assert r2 == 0.0
    assert pcc == 0.0


def test_streaming_single_pixel_has_undefined_r2_and_correlation():
    tracker = StreamingFieldMetrics(1, np.ones((1, 1, 1)))
    tracker.update(np.ones((1, 1, 1, 1)), np.zeros((1, 1, 1, 1)))
    r2, pcc, mae = tracker.compute()
    assert np.isnan(r2)
    assert np.isnan(pcc)
    np.testing.assert_array_equal(mae, [1.0])


class _SmallFieldModel(torch.nn.Module):
    supports_spatial_output = True
    requires_spatial_output = True

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1, 2, 1, 1))

    def forward(self, values):
        return self.bias.expand(len(values), 2, 3, 4)

    def get_optimizer_groups(self, _lr, _weight_decay):
        return self.parameters()


@pytest.mark.parametrize("dense", [False, True])
def test_cv_physical_mae_matches_direct_inverse_transform(dense):
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl.utils.cross_validation import train_fold
    from wavedl.utils.targets import create_target_scaler

    targets = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32)
    if dense:
        targets = np.broadcast_to(targets[:, :, None, None], (2, 2, 3, 4)).copy()
    scales = np.array([10.0, 0.25]).reshape((2, 1, 1) if dense else (2,))
    physical = 20 + targets * scales
    scaler = create_target_scaler(physical)
    normalized = scaler.transform(physical).astype(np.float32)
    model = _SmallFieldModel() if dense else torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    loader = DataLoader(
        TensorDataset(torch.ones(2, 1), torch.from_numpy(normalized)), batch_size=1
    )
    result = train_fold(
        fold=0,
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=torch.nn.MSELoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0),
        scheduler=None,
        device=torch.device("cpu"),
        epochs=1,
        patience=2,
        grad_clip=0,
        scaler=scaler,
        logger=logging.getLogger(__name__),
    )
    errors = np.abs(physical - scaler.inverse_transform(np.zeros_like(normalized)))
    expected = flatten_targets_by_channel(errors).mean(axis=0)
    assert result["mae_normalized"] == pytest.approx(1.0)
    assert result["mae_physical"] == pytest.approx(expected.mean())
    assert result["history"][0]["mae"] == pytest.approx(expected.mean())
    for channel, mae in enumerate(expected):
        assert result[f"mae_target_{channel}"] == pytest.approx(mae)


@pytest.mark.parametrize(
    ("loss_name", "loss_weights", "huber_delta", "expected_unit_loss"),
    [("weighted_mse", [1.0, 4.0], 1.0, 2.5), ("huber", None, 0.25, 0.21875)],
)
def test_dense_cross_validation_preserves_loss_configuration(
    tmp_path, monkeypatch, loss_name, loss_weights, huber_delta, expected_unit_loss
):
    from wavedl import models
    from wavedl.utils import cross_validation

    rng = np.random.default_rng(11)
    inputs = rng.normal(size=(6, 4, 5)).astype(np.float32)
    targets = rng.normal(size=(6, 2, 3, 4)).astype(np.float32)
    forwarded_pretrained = []

    def build_model(_name, **kwargs):
        forwarded_pretrained.append(kwargs["pretrained"])
        assert kwargs["out_shape"] == (2, 3, 4)
        return _SmallFieldModel()

    monkeypatch.setattr(models, "get_model", lambda _name: _SmallFieldModel)
    monkeypatch.setattr(models, "build_model", build_model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    original_train_fold = cross_validation.train_fold
    losses_checked = []

    def train_fold(**kwargs):
        ones = torch.ones((2, 2, 3, 4))
        actual_loss = kwargs["criterion"](ones, torch.zeros_like(ones)).item()
        losses_checked.append(actual_loss)
        return original_train_fold(**kwargs)

    monkeypatch.setattr(cross_validation, "train_fold", train_fold)
    summary = cross_validation.run_cross_validation(
        X=inputs,
        y=targets,
        model_name="test_field",
        in_shape=(4, 5),
        out_size=2,
        folds=2,
        batch_size=2,
        epochs=1,
        workers=0,
        loss_name=loss_name,
        loss_weights=loss_weights,
        huber_delta=huber_delta,
        pretrained=True,
        output_dir=str(tmp_path),
        logger=logging.getLogger(__name__),
    )
    assert losses_checked == pytest.approx([expected_unit_loss] * 2)
    assert forwarded_pretrained == [True, True]
    assert np.isfinite(summary["val_loss_mean"])
    assert summary["config"]["loss_weights"] == loss_weights
    assert summary["config"]["huber_delta"] == huber_delta


def test_inprocess_hpo_uses_same_pretrained_default_as_cli(tmp_path, monkeypatch):
    from wavedl import train

    rng = np.random.default_rng(12)
    path = tmp_path / "dense.npz"
    np.savez(
        path,
        input_train=rng.normal(size=(6, 16, 16)).astype(np.float32),
        output_train=rng.normal(size=(6, 2, 3, 4)).astype(np.float32),
    )
    initializations = []

    def build_model(_name, _shape, _channels, _scaler, **kwargs):
        initializations.append(kwargs["pretrained"])
        return _SmallFieldModel(), (2, 3, 4)

    monkeypatch.setattr(train, "_build_model_for_targets", build_model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = train.train_single_trial(
        str(path), "unet_field", epochs=1, batch_size=2, workers=0, precision="no"
    )
    assert initializations == [False]
    assert np.isfinite(result["best_val_loss"])


@pytest.mark.parametrize(
    "unsupported_args",
    [
        ["--constraint", "y0 > 0"],
        ["--constraint_file", "constraint.py"],
        ["--grad_accum_steps", "2"],
        ["--selection_metric", "mse"],
    ],
)
def test_cv_rejects_unsupported_training_settings(
    monkeypatch, capsys, unsupported_args
):
    from wavedl.train import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["wavedl-train", "--cv", "2", "--data_path", "unused.npz", *unsupported_args],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "Cross-validation does not support" in capsys.readouterr().err


class _TinyVectorModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.constant_(self.linear.weight, 0.2)

    def forward(self, inputs):
        return self.linear(inputs)

    def get_optimizer_groups(self, _lr, _weight_decay):
        return self.parameters()

    def parameter_summary(self):
        return {"trainable_parameters": 1, "total_mb": 0.0}


@pytest.fixture
def tiny_training(monkeypatch, tmp_path):
    """Exercise the production loop with real optimizer/checkpoint machinery."""
    from accelerate import Accelerator
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl import train
    from wavedl.utils.checkpoint_io import save_scaler

    x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = x * 2
    scaler = StandardScaler().fit(y.numpy())
    model_instances = []

    def prepare_data(args, *_args, **_kwargs):
        save_scaler(scaler, tmp_path)
        loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size)
        return loader, loader, scaler, (1,), 1

    def build_model(*_args, **_kwargs):
        model = _TinyVectorModel()
        model_instances.append(model)
        return model, (1,)

    monkeypatch.setattr(train, "prepare_data", prepare_data)
    monkeypatch.setattr(train, "_build_model_for_targets", build_model)
    monkeypatch.setattr(
        train,
        "create_training_curves",
        lambda *a, **k: __import__("matplotlib").pyplot.figure(),
    )

    def run(*extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train",
                "--output_dir",
                str(tmp_path),
                "--workers",
                "0",
                "--precision",
                "no",
                "--epochs",
                "2",
                "--batch_size",
                "2",
                "--optimizer",
                "sgd",
                "--momentum",
                "0",
                "--weight_decay",
                "0",
                "--lr",
                "0.001",
                "--grad_clip",
                "0",
                "--save_every",
                "1",
                *extra,
            ],
        )
        args, _parser = train.parse_args()
        accelerator = Accelerator(
            cpu=True,
            mixed_precision="no",
            gradient_accumulation_steps=args.grad_accum_steps,
        )
        try:
            train._run_training(args, accelerator)
        finally:
            accelerator.free_memory()
        return model_instances[-1] if model_instances else None

    return run, x, y


def test_accumulation_partial_window_matches_sample_mean(tiny_training):
    run, x, y = tiny_training
    actual = run("--epochs", "1", "--grad_accum_steps", "4")
    expected = _TinyVectorModel()
    optimizer = torch.optim.SGD(expected.parameters(), lr=0.001)
    torch.nn.functional.mse_loss(expected(x), y).backward()
    optimizer.step()
    torch.testing.assert_close(actual.linear.weight, expected.linear.weight)


def test_epoch_scheduler_checkpoint_contains_next_epoch_state(tiny_training, tmp_path):
    run, _, _ = tiny_training
    run(
        "--epochs",
        "2",
        "--scheduler",
        "step",
        "--step_size",
        "1",
        "--scheduler_factor",
        "0.5",
    )
    state = torch.load(
        tmp_path / "epoch_2_checkpoint" / "custom_checkpoint_0.pkl", weights_only=False
    )
    assert state["last_epoch"] == 2
    assert state["_last_lr"] == pytest.approx([0.00025])


def test_onecycle_counts_optimizer_updates_with_accumulation(tiny_training, tmp_path):
    run, _, _ = tiny_training
    run("--epochs", "2", "--grad_accum_steps", "2", "--scheduler", "onecycle")
    state = torch.load(
        tmp_path / "epoch_2_checkpoint" / "scheduler.bin", weights_only=True
    )
    assert state["total_steps"] == 4
    assert state["last_epoch"] == 4


@pytest.mark.parametrize("checkpoint_epoch", [1, 2])
def test_onecycle_resume_rejects_extension_without_rewriting_checkpoint(
    tiny_training, tmp_path, monkeypatch, checkpoint_epoch
):
    from wavedl import train

    run, _, _ = tiny_training
    run("--scheduler", "onecycle")
    checkpoint = tmp_path / f"epoch_{checkpoint_epoch}_checkpoint"
    original = (checkpoint / "scheduler.bin").read_bytes()
    monkeypatch.setattr(
        train,
        "_flag_nonfinite_loss",
        lambda *args: pytest.fail("extension must fail before training updates"),
    )
    with pytest.raises(ValueError, match="Cannot extend a resumed OneCycleLR"):
        run("--scheduler", "onecycle", "--epochs", "4", "--resume", str(checkpoint))
    assert (checkpoint / "scheduler.bin").read_bytes() == original
    assert not (tmp_path / "epoch_3_checkpoint").exists()


def test_fresh_archives_old_checkpoint_and_completion_state(tmp_path):
    from wavedl.train import _archive_previous_run

    (tmp_path / "epoch_100_checkpoint").mkdir()
    (tmp_path / "training_complete.flag").write_text("old completion")
    (tmp_path / "interrupted_checkpoint").mkdir()
    (tmp_path / "scaler.pkl").write_bytes(b"old scaler")
    (tmp_path / "user_notes.txt").write_text("keep")
    archive = _archive_previous_run(str(tmp_path))
    assert not (tmp_path / "training_complete.flag").exists()
    assert not (tmp_path / "epoch_100_checkpoint").exists()
    assert (archive / "epoch_100_checkpoint").is_dir()
    assert (archive / "scaler.pkl").read_bytes() == b"old scaler"
    assert (tmp_path / "scaler.pkl").exists()
    assert (tmp_path / "user_notes.txt").read_text() == "keep"


def test_nonfinite_training_fails_without_completion_flag(
    tiny_training, tmp_path, monkeypatch
):
    run, _, _ = tiny_training
    from wavedl import train

    class BadLoss(torch.nn.Module):
        def forward(self, pred, target):
            return pred.mean() * float("nan")

    monkeypatch.setattr(train, "get_loss", lambda **_: BadLoss())
    with pytest.raises(FloatingPointError, match="non-finite"):
        run()
    assert not (tmp_path / "training_complete.flag").exists()


def test_training_interrupt_propagates_and_saves_recovery(
    tiny_training, tmp_path, monkeypatch
):
    run, _, _ = tiny_training
    from wavedl import train

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "_flag_nonfinite_loss", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert (tmp_path / "interrupted_checkpoint" / "model_weights.pth").is_file()
    assert not (tmp_path / "training_complete.flag").exists()


def test_completed_run_returns_before_loading_data(
    tiny_training, tmp_path, monkeypatch
):
    run, _, _ = tiny_training
    from wavedl import train

    (tmp_path / "training_complete.flag").write_text("done")
    monkeypatch.setattr(
        train,
        "prepare_data",
        lambda *a, **k: pytest.fail("completed runs must not reload data"),
    )
    run()


def test_resuming_epoch_checkpoint_matches_uninterrupted_weights(
    tiny_training, tmp_path
):
    run, _, _ = tiny_training
    full = run("--scheduler", "step", "--step_size", "1")
    expected = full.linear.weight.detach().clone()
    resumed = run(
        "--scheduler",
        "step",
        "--step_size",
        "1",
        "--resume",
        str(tmp_path / "epoch_1_checkpoint"),
    )
    torch.testing.assert_close(resumed.linear.weight, expected, rtol=0, atol=0)


def test_training_cleanup_runs_when_setup_fails(monkeypatch):
    from unittest.mock import MagicMock

    from wavedl import train

    accelerator = MagicMock()
    monkeypatch.setattr(sys, "argv", ["train"])
    monkeypatch.setattr(train, "Accelerator", lambda **kwargs: accelerator)

    def fail(*args):
        raise RuntimeError("setup failure")

    monkeypatch.setattr(train, "_run_training", fail)
    with pytest.raises(RuntimeError, match="setup failure"):
        train.main()
    accelerator.end_training.assert_called_once()
    accelerator.free_memory.assert_called_once()


@pytest.mark.parametrize("loss_name", ["mae", "huber"])
def test_hpo_uses_comparable_mse_for_different_training_losses(
    tmp_path, monkeypatch, loss_name
):
    from wavedl import train

    rng = np.random.default_rng(12)
    path = tmp_path / "dense.npz"
    np.savez(
        path,
        input_train=rng.normal(size=(6, 16, 16)).astype(np.float32),
        output_train=rng.normal(size=(6, 2, 3, 4)).astype(np.float32),
    )
    monkeypatch.setattr(
        train,
        "_build_model_for_targets",
        lambda *a, **k: (_SmallFieldModel(), (2, 3, 4)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reference = train.train_single_trial(
        str(path), lr=0, epochs=1, batch_size=2, loss_name="mse", selection_metric="mse"
    )
    candidate = train.train_single_trial(
        str(path),
        lr=0,
        epochs=1,
        batch_size=2,
        loss_name=loss_name,
        selection_metric="mse",
    )
    assert candidate["best_val_loss"] == pytest.approx(reference["best_val_loss"])


def test_failed_onnx_validation_preserves_previous_export(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    from wavedl import test

    destination = tmp_path / "production.onnx"
    destination.write_bytes(b"previous validated artifact")
    monkeypatch.setattr(test, "_validate_onnx_export", lambda *a, **k: False)
    assert not test.export_to_onnx(
        _TinyVectorModel(), torch.ones(1, 1), str(destination)
    )
    assert destination.read_bytes() == b"previous validated artifact"
    assert not list(tmp_path.glob(".wavedl-export-*"))


def test_inference_rejects_nonfinite_predictions():
    from wavedl.test import run_inference

    model = _TinyVectorModel()
    model.linear.weight.data.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite"):
        run_inference(model, torch.ones(2, 1), device=torch.device("cpu"))


def test_failed_export_cli_has_nonzero_outcome(tmp_path, monkeypatch):
    from sklearn.preprocessing import StandardScaler

    from wavedl import test

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--data_path",
            "unused.npz",
            "--checkpoint",
            str(tmp_path),
            "--out_size",
            "1",
            "--export",
            "onnx",
        ],
    )
    monkeypatch.setattr(
        test,
        "load_data_for_inference",
        lambda *a, **k: (torch.ones(2, 1, 1), torch.ones(2, 1)),
    )
    monkeypatch.setattr(
        test,
        "load_checkpoint",
        lambda *a, **k: (_TinyVectorModel(), StandardScaler().fit([[0.0], [1.0]])),
    )
    monkeypatch.setattr(test, "export_to_onnx", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="ONNX export failed"):
        test.main()


def test_launcher_cv_and_precision_use_single_consistent_process(monkeypatch):
    from types import SimpleNamespace

    from wavedl import launcher

    captured = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sys, "argv", ["train", "--cv", "2", "--precision", "no"])
    monkeypatch.setattr(launcher, "detect_gpus", lambda: 4)
    monkeypatch.setattr(launcher, "setup_environment", lambda: None)
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    assert launcher.main() == 0
    assert captured[0][:3] == [sys.executable, "-m", "wavedl.train"]
    assert "accelerate.commands.launch" not in captured[0]
    assert captured[0][-2:] == ["--precision", "no"]
    assert "--multi_gpu" not in captured[0]


def test_gpu_detection_respects_allocated_visibility(monkeypatch):
    from wavedl import hpo, launcher

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,GPU-unique-id")
    assert launcher.detect_gpus() == 2
    assert hpo._detect_gpu_count() == 2


def test_custom_imports_same_filename_are_distinct_and_idempotent(tmp_path):
    from wavedl.models import MODEL_REGISTRY, import_model_modules

    saved = MODEL_REGISTRY.copy()
    try:
        modules = []
        for name in ("production_custom_a", "production_custom_b"):
            directory = tmp_path / name
            directory.mkdir()
            module = directory / "model.py"
            module.write_text(
                f"import torch\nfrom wavedl.models import register_model\n"
                f"@register_model('{name}')\nclass Model(torch.nn.Module): pass\n"
            )
            modules.append(str(module))
        import_model_modules(modules)
        import_model_modules(modules)
        assert "production_custom_a" in MODEL_REGISTRY
        assert "production_custom_b" in MODEL_REGISTRY
    finally:
        MODEL_REGISTRY.clear()
        MODEL_REGISTRY.update(saved)


def test_hpo_gpu_leases_never_overlap_and_preserve_visible_ids(monkeypatch):
    import csv
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Lock
    from types import SimpleNamespace

    import optuna

    from wavedl import hpo

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    active = set()
    lock = Lock()

    def subprocess_run(command, **kwargs):
        gpu = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
        with lock:
            assert gpu in {"3", "7"}
            assert gpu not in active
            active.add(gpu)
        try:
            time.sleep(0.02 if gpu == "3" else 0.001)
            output = Path(command[command.index("--output_dir") + 1])
            with (output / "training_history.csv").open("w") as file:
                writer = csv.writer(file)
                writer.writerow(["val_loss"])
                writer.writerow([0.5])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        finally:
            with lock:
                active.remove(gpu)

    monkeypatch.setattr(hpo.subprocess, "run", subprocess_run)
    args = SimpleNamespace(
        target_shape=(1,),
        models=["cnn"],
        quick=True,
        medium=False,
        optimizers=None,
        schedulers=None,
        losses=None,
        batch_sizes=[1],
        data_path="unused.npz",
        inprocess=False,
        n_jobs=2,
        n_gpus=2,
        max_epochs=1,
        seed=1,
        timeout=2,
        allow_pickle=False,
    )
    objective = hpo.create_objective(args)
    params = {
        "model": "cnn",
        "lr": 0.001,
        "batch_size": 1,
        "optimizer": "adamw",
        "scheduler": "plateau",
        "loss": "mse",
        "weight_decay": 0.0001,
        "patience": 10,
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda index: objective(optuna.trial.FixedTrial(params, number=index)),
                range(6),
            )
        )
    assert results == [0.5] * 6


def test_inprocess_trial_enforces_timeout(tmp_path, monkeypatch):
    from wavedl import train

    path = tmp_path / "dense.npz"
    np.savez(
        path,
        input_train=np.zeros((6, 16, 16), dtype=np.float32),
        output_train=np.ones((6, 2, 3, 4), dtype=np.float32),
    )
    monkeypatch.setattr(
        train,
        "_build_model_for_targets",
        lambda *a, **k: (_SmallFieldModel(), (2, 3, 4)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(TimeoutError, match="Trial exceeded"):
        train.train_single_trial(str(path), epochs=1, timeout_seconds=0)


def test_launcher_preserves_precision_from_yaml(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from wavedl import launcher

    config = tmp_path / "config.yaml"
    config.write_text("precision: 'no'\n")
    captured = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher, "setup_environment", lambda: None)
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    # Single-GPU launches wavedl.train directly with --precision no
    monkeypatch.setattr(
        sys, "argv", ["train", "--config", str(config), "--num_gpus", "1"]
    )
    assert launcher.main() == 0
    assert captured[0][:3] == [sys.executable, "-m", "wavedl.train"]
    assert captured[0][-2:] == ["--precision", "no"]

    # Multi-GPU still routes through accelerate with --mixed_precision=no
    monkeypatch.setattr(
        sys, "argv", ["train", "--config", str(config), "--num_gpus", "2"]
    )
    assert launcher.main() == 0
    assert "accelerate.commands.launch" in captured[1]
    assert "--mixed_precision=no" in captured[1]
    assert "--multi_gpu" in captured[1]
    assert captured[1][-2:] == ["--precision", "no"]


@pytest.mark.parametrize("explicit_resume", [False, True])
@pytest.mark.parametrize("requested_scheduler", ["onecycle", "step"])
def test_onecycle_emergency_resume_rejected_before_data_loading(
    tiny_training, tmp_path, monkeypatch, explicit_resume, requested_scheduler
):
    from wavedl import train

    run, _, _ = tiny_training
    original = train._flag_nonfinite_loss
    batches = 0

    def interrupt_after_one_update(loss, nonfinite):
        nonlocal batches
        batches += 1
        if batches == 2:
            raise KeyboardInterrupt
        return original(loss, nonfinite)

    monkeypatch.setattr(train, "_flag_nonfinite_loss", interrupt_after_one_update)
    with pytest.raises(KeyboardInterrupt):
        run("--scheduler", "onecycle")
    checkpoint = tmp_path / "interrupted_checkpoint"
    saved_files = {path.name: path.read_bytes() for path in checkpoint.iterdir()}
    scheduler = torch.load(checkpoint / "scheduler.pt", weights_only=True)
    assert scheduler["last_epoch"] == 1

    monkeypatch.setattr(train, "_flag_nonfinite_loss", original)
    monkeypatch.setattr(
        train,
        "prepare_data",
        lambda *a, **k: pytest.fail("unsafe recovery must fail before loading data"),
    )
    resume_options = ["--resume", str(checkpoint)] if explicit_resume else []
    with pytest.raises(ValueError, match=r"epoch_\*_checkpoint.*--fresh"):
        run("--scheduler", requested_scheduler, *resume_options)
    assert {
        path.name: path.read_bytes() for path in checkpoint.iterdir()
    } == saved_files
    assert not (tmp_path / "training_complete.flag").exists()


def test_onecycle_recovers_from_epoch_boundary_after_interruption(
    tiny_training, tmp_path, monkeypatch
):
    from wavedl import train

    run, _, _ = tiny_training
    original = train._flag_nonfinite_loss
    batches = 0

    def interrupt_during_second_epoch(loss, nonfinite):
        nonlocal batches
        batches += 1
        if batches == 5:
            raise KeyboardInterrupt
        return original(loss, nonfinite)

    monkeypatch.setattr(train, "_flag_nonfinite_loss", interrupt_during_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        run("--scheduler", "onecycle")
    assert (tmp_path / "epoch_1_checkpoint").is_dir()
    assert (tmp_path / "interrupted_checkpoint").is_dir()

    monkeypatch.setattr(train, "_flag_nonfinite_loss", original)
    run("--scheduler", "onecycle", "--resume", str(tmp_path / "epoch_1_checkpoint"))
    completed = torch.load(
        tmp_path / "epoch_2_checkpoint" / "scheduler.bin", weights_only=True
    )
    assert completed["last_epoch"] == completed["total_steps"] == 6
    assert (tmp_path / "training_complete.flag").is_file()


def test_epoch_scheduler_emergency_recovery_remains_usable_with_warning(
    tiny_training, tmp_path, monkeypatch, caplog
):
    from wavedl import train

    run, _, _ = tiny_training
    original = train._flag_nonfinite_loss
    batches = 0

    def interrupt_after_one_update(loss, nonfinite):
        nonlocal batches
        batches += 1
        if batches == 2:
            raise KeyboardInterrupt
        return original(loss, nonfinite)

    monkeypatch.setattr(train, "_flag_nonfinite_loss", interrupt_after_one_update)
    with pytest.raises(KeyboardInterrupt):
        run("--scheduler", "step")
    monkeypatch.setattr(train, "_flag_nonfinite_loss", original)
    caplog.clear()
    run("--scheduler", "step")
    assert "This recovery is not exact" in caplog.text
    assert (tmp_path / "training_complete.flag").is_file()
    assert (tmp_path / "epoch_2_checkpoint").is_dir()


@pytest.mark.parametrize("positional", [False, True])
def test_inprocess_pruned_trial_records_best_val_loss_and_supports_patience_one(
    tmp_path, monkeypatch, positional
):
    from wavedl import train

    path = tmp_path / "dense.npz"
    np.savez(
        path,
        input_train=np.zeros((6, 16, 16), dtype=np.float32),
        output_train=np.ones((6, 2, 3, 4), dtype=np.float32),
    )
    monkeypatch.setattr(
        train,
        "_build_model_for_targets",
        lambda *a, **k: (_SmallFieldModel(), (2, 3, 4)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _PruneFirstEpochTrial:
        def report(self, value, step):
            self.reported = (value, step)

        def should_prune(self):
            return True

    trial = _PruneFirstEpochTrial()
    if positional:
        # Preserve every positional parameter in the pre-grad_clip public API.
        result = train.train_single_trial(
            str(path),
            "cnn",
            1e-3,
            32,
            2,
            1,
            "adamw",
            "plateau",
            "mse",
            1e-4,
            2025,
            "no",
            0,
            1.0,
            0.9,
            trial,
            False,
            "mse",
            False,
            None,
            grad_clip=0.0,
        )
    else:
        result = train.train_single_trial(
            str(path),
            epochs=2,
            patience=1,
            scheduler_name="plateau",
            trial=trial,
        )
    assert result["pruned"] is True
    assert result["epochs_trained"] == 1
    assert np.isfinite(result["best_val_loss"])
    assert result["best_val_loss"] == pytest.approx(result["final_val_loss"])
    assert trial.reported == (result["final_val_loss"], 0)


def test_launcher_detects_wandb_from_yaml_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from wavedl import launcher

    config = tmp_path / "config.yaml"
    config.write_text("wandb: true\n")
    summary_calls = []
    monkeypatch.setattr(
        sys, "argv", ["train", "--config", str(config), "--num_gpus", "1"]
    )
    monkeypatch.setattr(launcher, "setup_environment", lambda: None)
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        launcher,
        "print_summary",
        lambda code, wandb_enabled, *a: summary_calls.append((code, wandb_enabled)),
    )
    assert launcher.main() == 0
    assert summary_calls == [(0, True)]


class _TinyTrainVectorModel(torch.nn.Module):
    supports_spatial_output = False
    requires_spatial_output = False
    supported_input_channels = None

    def __init__(self, in_shape=(4,), out_size=1, in_channels=1, **kwargs):
        super().__init__()
        self.in_shape = in_shape
        self.out_size = out_size
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(in_channels * in_shape[0], out_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_optimizer_groups(self, lr: float, weight_decay: float):
        return [
            {"params": list(self.parameters()), "lr": lr, "weight_decay": weight_decay}
        ]

    def parameter_summary(self) -> dict[str, float]:
        n_params = sum(p.numel() for p in self.parameters())
        return {"trainable_parameters": n_params, "total_mb": n_params * 4 / (1024**2)}


def test_resume_rejects_in_place_validation_change_and_objective_mismatch(
    tmp_path, monkeypatch
):
    """Changing fixed validation targets in place or changing selection objective must fail resume."""
    from wavedl import train
    from wavedl.models.registry import MODEL_REGISTRY
    from wavedl.utils.checkpoint_io import load_training_meta

    monkeypatch.setitem(MODEL_REGISTRY, "tiny_resume_reg", _TinyTrainVectorModel)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")

    train_npz = tmp_path / "train.npz"
    val_npz = tmp_path / "val.npz"
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(8, 4)).astype(np.float32)
    y_tr = rng.normal(size=(8, 1)).astype(np.float32)
    x_va = rng.normal(size=(4, 4)).astype(np.float32)
    y_va = rng.normal(size=(4, 1)).astype(np.float32)
    np.savez(train_npz, input_train=x_tr, output_train=y_tr)
    np.savez(val_npz, input_train=x_va, output_train=y_va)

    out_dir = tmp_path / "run"

    def _run_train(*extra_args: str):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "tiny_resume_reg",
                "--data_path",
                str(train_npz),
                "--val_data_path",
                str(val_npz),
                "--output_dir",
                str(out_dir),
                "--epochs",
                "1",
                "--batch_size",
                "4",
                "--workers",
                "0",
                "--precision",
                "no",
                "--save_every",
                "1",
                *extra_args,
            ],
        )
        train.main()

    _run_train()
    ckpt = out_dir / "best_checkpoint"
    assert ckpt.is_dir()
    meta = load_training_meta(ckpt)
    assert meta is not None
    assert meta["data_fingerprint"] is not None
    assert meta["val_data_fingerprint"] is not None
    assert meta["selection_objective"] == {"selection_metric": "loss", "loss": "mse"}

    # Matching data & selection objective succeeds
    _run_train("--resume", str(ckpt), "--epochs", "2")

    # Mutate validation targets in place (unchanged filename, training data, and scaler)
    np.savez(val_npz, input_train=x_va, output_train=y_va + 500.0)
    with pytest.raises(ValueError, match="validation dataset changed"):
        _run_train("--resume", str(ckpt), "--epochs", "3")

    # Restore validation data, then change selection objective
    np.savez(val_npz, input_train=x_va, output_train=y_va)
    with pytest.raises(ValueError, match="selection_objective"):
        _run_train("--resume", str(ckpt), "--epochs", "3", "--selection_metric", "mse")
    with pytest.raises(ValueError, match="selection_objective"):
        _run_train("--resume", str(ckpt), "--epochs", "3", "--loss", "mae")


def test_startup_recovers_backup_checkpoint_after_crash_between_renames(
    tmp_path, monkeypatch
):
    """Auto-resume must recover .best_checkpoint.prev if killed between the two renames."""
    import csv
    import os

    from wavedl import train
    from wavedl.models.registry import MODEL_REGISTRY
    from wavedl.utils.checkpoint_io import load_training_meta

    monkeypatch.setitem(MODEL_REGISTRY, "tiny_recover_reg", _TinyTrainVectorModel)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")

    data_npz = tmp_path / "data.npz"
    rng = np.random.default_rng(11)
    np.savez(
        data_npz,
        input_train=rng.normal(size=(8, 4)).astype(np.float32),
        output_train=rng.normal(size=(8, 1)).astype(np.float32),
    )

    out_dir = tmp_path / "run"

    def _run_train(*extra_args: str):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wavedl-train",
                "--model",
                "tiny_recover_reg",
                "--data_path",
                str(data_npz),
                "--output_dir",
                str(out_dir),
                "--epochs",
                "2",
                "--batch_size",
                "4",
                "--workers",
                "0",
                "--precision",
                "no",
                "--save_every",
                "0",
                *extra_args,
            ],
        )
        train.main()

    _run_train()
    (out_dir / "training_complete.flag").unlink(missing_ok=True)
    ckpt = out_dir / "best_checkpoint"
    saved_meta = load_training_meta(ckpt)
    assert saved_meta is not None
    saved_epoch = saved_meta["epoch"]
    assert saved_epoch >= 1

    # Recreate state between os.replace(ckpt_dir, backup_dir) and os.replace(staging_dir, ckpt_dir)
    backup = out_dir / ".best_checkpoint.prev"
    staging = out_dir / ".best_checkpoint.staging"
    os.replace(ckpt, backup)
    staging.mkdir()
    (staging / "partial.tmp").write_text("incomplete", encoding="utf-8")
    assert not ckpt.exists()

    _run_train("--epochs", str(saved_epoch + 1))

    assert ckpt.is_dir()
    assert not backup.exists()
    assert not staging.exists()
    with (out_dir / "training_history.csv").open("r", encoding="utf-8") as hist_file:
        history_rows = list(csv.DictReader(hist_file))
    assert int(history_rows[-1]["epoch"]) == saved_epoch + 1


def test_recover_staged_checkpoint_handles_all_interruption_points(tmp_path):
    """Startup recovery must handle crashes at each checkpoint replacement step."""
    from pathlib import Path

    from wavedl.train import _archive_previous_run, _recover_staged_checkpoint
    from wavedl.utils.checkpoint_io import load_training_meta, save_training_meta

    def _make_valid_ckpt(path: Path, epoch: int):
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"w": torch.tensor([float(epoch)])}, path / "model.bin")
        save_training_meta({"epoch": epoch, "best_val_loss": 0.1}, path)

    # Crash during staging before first rename (best intact, partial staging)
    d1 = tmp_path / "step_a"
    _make_valid_ckpt(d1 / "best_checkpoint", epoch=5)
    (d1 / ".best_checkpoint.staging").mkdir()
    assert _recover_staged_checkpoint(str(d1), "best_checkpoint") is False
    assert load_training_meta(d1 / "best_checkpoint")["epoch"] == 5
    assert not (d1 / ".best_checkpoint.staging").exists()

    # Crash between backup rename and staging promotion
    d2 = tmp_path / "step_b"
    _make_valid_ckpt(d2 / ".best_checkpoint.prev", epoch=7)
    (d2 / ".best_checkpoint.staging").mkdir()
    assert _recover_staged_checkpoint(str(d2), "best_checkpoint") is True
    assert load_training_meta(d2 / "best_checkpoint")["epoch"] == 7
    assert not (d2 / ".best_checkpoint.prev").exists()
    assert not (d2 / ".best_checkpoint.staging").exists()

    # Crash after staging promotion, before backup deletion
    d3 = tmp_path / "step_c"
    _make_valid_ckpt(d3 / "best_checkpoint", epoch=9)
    _make_valid_ckpt(d3 / ".best_checkpoint.prev", epoch=8)
    assert _recover_staged_checkpoint(str(d3), "best_checkpoint") is False
    assert load_training_meta(d3 / "best_checkpoint")["epoch"] == 9
    assert not (d3 / ".best_checkpoint.prev").exists()

    # --fresh archives the recovered backup instead of discarding it
    d4 = tmp_path / "step_d"
    _make_valid_ckpt(d4 / ".best_checkpoint.prev", epoch=11)
    assert _recover_staged_checkpoint(str(d4), "best_checkpoint") is True
    archive = _archive_previous_run(str(d4))
    assert archive is not None
    assert load_training_meta(archive / "best_checkpoint")["epoch"] == 11


@pytest.mark.parametrize("name", ["best_checkpoint", "interrupted_checkpoint"])
def test_failed_checkpoint_publish_and_rollback_preserve_backup(
    tmp_path, monkeypatch, name
):
    import os
    from pathlib import Path

    from wavedl.train import _publish_staged_checkpoint, _recover_staged_checkpoint
    from wavedl.utils.checkpoint_io import load_training_meta, save_training_meta

    checkpoint = tmp_path / name
    staging = tmp_path / f".{name}.staging"
    backup = tmp_path / f".{name}.prev"
    for directory, epoch in ((checkpoint, 1), (staging, 2)):
        directory.mkdir()
        torch.save({"w": torch.tensor([epoch])}, directory / "model.bin")
        save_training_meta({"epoch": epoch}, directory)

    replace = os.replace

    def fail_publish_and_rollback(src, dst):
        if Path(dst) == checkpoint and Path(src) in (staging, backup):
            raise OSError("simulated storage error")
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_publish_and_rollback)
        with pytest.raises(OSError, match="simulated storage error"):
            _publish_staged_checkpoint(str(staging), str(checkpoint), str(backup))

    assert load_training_meta(backup)["epoch"] == 1
    assert _recover_staged_checkpoint(str(tmp_path), name)
    assert load_training_meta(checkpoint)["epoch"] == 1


def test_hpo_persistent_study_rejects_edited_manifest_shard(tmp_path, monkeypatch):
    """Edits outside the fast-hash windows must still reject study reuse."""
    import shutil

    optuna = pytest.importorskip("optuna")
    from wavedl import hpo
    from wavedl.utils.data import _compute_dataset_fingerprint

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    x_path = shard_dir / "x0.npy"
    y_path = shard_dir / "y0.npy"
    np.save(x_path, np.ones((12, 1, 8, 8), dtype=np.float32))
    np.save(y_path, np.ones((12, 1, 256, 256), dtype=np.float32))
    manifest = shard_dir / "train.txt"
    manifest.write_text("x0.npy\ty0.npy\n", encoding="utf-8")

    fp_before = _compute_dataset_fingerprint(manifest)
    fast_before = _compute_dataset_fingerprint(manifest, mode="fast")
    manifest_text_before = manifest.read_text(encoding="utf-8")

    # Relocating identical manifest + shards preserves portable fingerprint
    relocated = tmp_path / "moved"
    shutil.copytree(shard_dir, relocated)
    assert _compute_dataset_fingerprint(relocated / "train.txt") == fp_before

    db_file = tmp_path / "study.db"
    storage_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setattr(hpo, "create_objective", lambda args: (lambda trial: 0.25))

    def _run_hpo():
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wavedl-hpo",
                "--data_path",
                str(manifest),
                "--models",
                "unet_field",
                "--n_trials",
                "1",
                "--n_jobs",
                "1",
                "--quick",
                "--study_name",
                "shard_regression",
                "--storage",
                storage_url,
                "--output",
                str(tmp_path / "out.json"),
            ],
        )
        hpo.main()

    _run_hpo()

    shard = np.load(y_path, mmap_mode="r+")
    shard[6] = 99.0
    shard.flush()
    del shard
    assert manifest.read_text(encoding="utf-8") == manifest_text_before
    assert _compute_dataset_fingerprint(manifest, mode="fast") == fast_before
    assert _compute_dataset_fingerprint(manifest) != fp_before

    with pytest.raises(SystemExit) as exc:
        _run_hpo()
    assert exc.value.code == 2

    study = optuna.load_study(study_name="shard_regression", storage=storage_url)
    assert len(study.trials) == 1


def test_wandb_watch_runs_after_tracker_init_offline(tmp_path, monkeypatch, caplog):
    """--wandb --wandb_watch must initialize trackers before calling wandb.watch()."""
    pytest.importorskip("wandb")
    from wavedl import train
    from wavedl.models.registry import MODEL_REGISTRY

    monkeypatch.setitem(MODEL_REGISTRY, "tiny_wandb_reg", _TinyTrainVectorModel)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb_logs"))
    monkeypatch.setenv("WANDB_SILENT", "true")

    data_npz = tmp_path / "data.npz"
    rng = np.random.default_rng(19)
    np.savez(
        data_npz,
        input_train=rng.normal(size=(8, 4)).astype(np.float32),
        output_train=rng.normal(size=(8, 1)).astype(np.float32),
    )

    events: list[str] = []
    orig_init_trackers = train.Accelerator.init_trackers

    def _recording_init_trackers(self, *args, **kwargs):
        events.append("init_trackers")
        result = orig_init_trackers(self, *args, **kwargs)
        active_watch = train.wandb.watch

        def _recording_watch(*w_args, **w_kwargs):
            events.append("watch")
            assert train.wandb.run is not None
            return active_watch(*w_args, **w_kwargs)

        monkeypatch.setattr(train.wandb, "watch", _recording_watch)
        return result

    monkeypatch.setattr(train.Accelerator, "init_trackers", _recording_init_trackers)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wavedl-train",
            "--model",
            "tiny_wandb_reg",
            "--data_path",
            str(data_npz),
            "--output_dir",
            str(tmp_path / "run"),
            "--epochs",
            "1",
            "--batch_size",
            "4",
            "--workers",
            "0",
            "--precision",
            "no",
            "--save_every",
            "0",
            "--wandb",
            "--wandb_watch",
            "--project_name",
            "wavedl_offline_test",
        ],
    )
    with caplog.at_level(logging.INFO):
        train.main()
    assert events == ["init_trackers", "watch"]
    assert "WandB gradient watching enabled" in caplog.text


def test_hpo_detects_five_channel_npz_and_forwards_input_channels(
    tmp_path, monkeypatch, capsys
):
    """A five-channel dataset keeps the same channel count in trials and retraining."""
    import shlex

    from wavedl import hpo, train
    from wavedl.hpo import _detect_input_channels, _resolve_models_for_target

    path = tmp_path / "five_ch.npz"
    np.savez(
        path,
        input_train=np.zeros((4, 5, 32, 32), dtype=np.float32),
        output_train=np.zeros((4, 1, 16, 16), dtype=np.float32),
    )
    assert _detect_input_channels(str(path)) == 5

    models = _resolve_models_for_target((1, 16, 16), in_channels=5)
    assert "unet_field" not in models
    assert "inversionnet" in models

    assert _detect_input_channels(str(path), single_channel=True) == 1

    trial_settings = {}

    def train_trial(**kwargs):
        trial_settings.update(kwargs)
        return {"best_val_loss": 0.25, "epochs_trained": 1, "pruned": False}

    monkeypatch.setattr(train, "train_single_trial", train_trial)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wavedl-hpo",
            "--data_path",
            str(path),
            "--models",
            "inversionnet",
            "--n_trials",
            "1",
            "--n_jobs",
            "1",
            "--inprocess",
            "--storage",
            "none",
            "--precision",
            "no",
            "--output",
            str(tmp_path / "result.json"),
        ],
    )
    hpo.main()
    assert trial_settings["input_channels"] == 5
    command = capsys.readouterr().out.partition("wavedl-train \\\n")[2]
    flags = shlex.split(command.replace("\\\n", ""))
    assert flags[flags.index("--input_channels") + 1] == "5"
    assert flags[flags.index("--precision") + 1] == trial_settings["precision"]


def test_hpo_gpu_queue_enforces_exclusive_leasing_when_n_jobs_exceeds_gpus(
    tmp_path, monkeypatch
):
    """Even when n_jobs > visible GPU count, concurrent trials must never share a GPU."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Lock
    from types import SimpleNamespace

    optuna = pytest.importorskip("optuna")
    from wavedl import hpo

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    active: set[str] = set()
    lock = Lock()
    max_concurrent_seen = 0

    def fake_run(command, **kwargs):
        nonlocal max_concurrent_seen
        gpu = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
        with lock:
            assert gpu in {"3", "7"}
            assert gpu not in active, f"GPU {gpu} leased to two concurrent trials!"
            active.add(gpu)
            max_concurrent_seen = max(max_concurrent_seen, len(active))
        try:
            time.sleep(0.02)
            out = Path(command[command.index("--output_dir") + 1])
            with (out / "training_history.csv").open("w", encoding="utf-8") as f:
                f.write("val_loss\n0.42\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        finally:
            with lock:
                active.remove(gpu)

    monkeypatch.setattr(hpo.subprocess, "run", fake_run)
    args = SimpleNamespace(
        target_shape=(1,),
        models=["cnn"],
        quick=True,
        medium=False,
        optimizers=None,
        schedulers=None,
        losses=None,
        batch_sizes=[1],
        data_path="unused.npz",
        inprocess=False,
        n_jobs=6,
        n_gpus=2,
        max_epochs=1,
        seed=1,
        timeout=5,
        allow_pickle=False,
    )
    objective = hpo.create_objective(args)
    params = {
        "model": "cnn",
        "lr": 0.001,
        "batch_size": 1,
        "optimizer": "adamw",
        "scheduler": "plateau",
        "loss": "mse",
        "weight_decay": 0.0001,
        "patience": 10,
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda i: objective(optuna.trial.FixedTrial(params, number=i)),
                range(6),
            )
        )
    assert results == [0.42] * 6
    assert max_concurrent_seen <= 2


@pytest.mark.parametrize("scheduler_name", ["step", "onecycle"])
def test_auto_resume_prefers_exact_boundary_over_interrupted_tie(
    tiny_training, tmp_path, monkeypatch, caplog, scheduler_name
):
    """H8: Equal-epoch interrupted_checkpoint must not override an exact boundary checkpoint."""
    from wavedl import train

    run, _, _ = tiny_training
    original = train._flag_nonfinite_loss
    batches = 0

    def interrupt_during_second_epoch(loss, nonfinite):
        nonlocal batches
        batches += 1
        if batches == 5:
            raise KeyboardInterrupt
        return original(loss, nonfinite)

    monkeypatch.setattr(train, "_flag_nonfinite_loss", interrupt_during_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        run("--scheduler", scheduler_name)

    assert (tmp_path / "epoch_1_checkpoint").is_dir()
    assert (tmp_path / "interrupted_checkpoint").is_dir()

    monkeypatch.setattr(train, "_flag_nonfinite_loss", original)
    with caplog.at_level(logging.INFO):
        run("--scheduler", scheduler_name)

    assert (tmp_path / "training_complete.flag").is_file()
    assert "Ignoring emergency checkpoint" in caplog.text


@pytest.mark.gpu
def test_fp16_partial_window_overflow_preserves_finite_weights(monkeypatch, tmp_path):
    """H14: FP16 partial-window rescaling overflow must not write NaN into weights."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FP16 GradScaler regression")

    from accelerate import Accelerator, GradScalerKwargs
    from accelerate.state import AcceleratorState, PartialState
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl import train

    monkeypatch.delenv("ACCELERATE_USE_CPU", raising=False)
    PartialState._reset_state()
    AcceleratorState._reset_state()

    x = torch.ones(2, 1)
    y = torch.ones(2, 1)
    scaler = StandardScaler().fit(np.array([[0.0], [2.0]]))
    model = _TinyVectorModel()
    torch.nn.init.constant_(model.linear.weight, 1.0)

    # On the first backward pass only, inject a large finite gradient that
    # overflows FP32 upon partial-window rescaling (factor = 4*64 / 2 = 128).
    injected = {"done": False}

    def _inject_huge_finite_grad(grad):
        if not injected["done"]:
            injected["done"] = True
            return torch.full_like(grad, 1e37)
        return grad

    model.linear.weight.register_hook(_inject_huge_finite_grad)

    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    monkeypatch.setattr(
        train, "prepare_data", lambda *a, **k: (loader, loader, scaler, (1,), 1)
    )
    monkeypatch.setattr(
        train, "_build_model_for_targets", lambda *a, **k: (model, (1,))
    )
    monkeypatch.setattr(
        train,
        "create_training_curves",
        lambda *a, **k: __import__("matplotlib").pyplot.figure(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--output_dir",
            str(tmp_path),
            "--workers",
            "0",
            "--precision",
            "fp16",
            "--epochs",
            "2",
            "--batch_size",
            "64",
            "--grad_accum_steps",
            "4",
            "--grad_clip",
            "1.0",
            "--save_every",
            "0",
        ],
    )
    args, _ = train.parse_args()
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=4,
        kwargs_handlers=[GradScalerKwargs(init_scale=1.0)],
    )
    assert accelerator.scaler is not None
    try:
        train._run_training(args, accelerator)
        assert injected["done"] is True
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
        assert accelerator.scaler.get_scale() < 1.0
    finally:
        accelerator.free_memory()
        PartialState._reset_state()
        AcceleratorState._reset_state()


def test_checkpoint_io_pickle_gating_and_scaler_validation(tmp_path):
    """H16 & M33: Legacy .pkl requires allow_pickle=True; scaler JSON rejects invalid moments."""
    import json
    import pickle

    from sklearn.preprocessing import StandardScaler

    from wavedl.utils.checkpoint_io import (
        _encode_json_value,
        load_scaler,
        load_scaler_from_path,
        load_training_meta,
        save_scaler,
    )
    from wavedl.utils.targets import SpatialTargetScaler

    # np.bool_ encoding
    assert _encode_json_value(np.bool_(True)) is True
    assert _encode_json_value(np.bool_(False)) is False

    # Legacy pickle rejection by default, allowed with allow_pickle=True
    with (tmp_path / "training_meta.pkl").open("wb") as f:
        pickle.dump({"epoch": 3}, f)
    with pytest.raises(ValueError, match="--allow_pickle"):
        load_training_meta(tmp_path)
    assert load_training_meta(tmp_path, allow_pickle=True)["epoch"] == 3

    sc = StandardScaler().fit(np.array([[1.0, 2.0], [3.0, 5.0]]))
    with (tmp_path / "scaler.pkl").open("wb") as f:
        pickle.dump(sc, f)
    with pytest.raises(ValueError, match="--allow_pickle"):
        load_scaler(tmp_path)
    loaded_sc, _ = load_scaler(tmp_path, allow_pickle=True)
    np.testing.assert_allclose(loaded_sc.mean_, sc.mean_)

    # Serialization rejects non-finite moments
    bad_sc = StandardScaler().fit(np.array([[1.0], [2.0]]))
    bad_sc.mean_[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        save_scaler(bad_sc, tmp_path / "bad_ser")

    # Deserialization rejects scale_ <= 0, non-finite dicts, and shape mismatch
    bad_json = tmp_path / "bad_scale.json"
    bad_json.write_text(
        json.dumps(
            {
                "format": "wavedl_scaler_v1",
                "type": "spatial",
                "eps": 1e-12,
                "mean_": [[[0.0]]],
                "scale_": [[[0.0]]],
                "var_": [[[0.0]]],
                "target_shape_": [1, 4, 4],
                "n_features_in_": 1,
                "normalization_version_": SpatialTargetScaler.NORMALIZATION_VERSION,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strictly positive"):
        load_scaler_from_path(bad_json)

    bad_nonfinite = tmp_path / "bad_nan.json"
    bad_nonfinite.write_text(
        json.dumps(
            {
                "format": "wavedl_scaler_v1",
                "type": "standard",
                "with_mean": True,
                "with_std": True,
                "mean_": [{"__wavedl_nonfinite__": "nan"}],
                "scale_": [1.0],
                "var_": [1.0],
                "n_features_in_": 1,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        load_scaler_from_path(bad_nonfinite)


def test_onnx_validation_uses_per_channel_atol(tmp_path, monkeypatch):
    """H17: Large-scale channel must not mask huge errors on small-scale channel."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from wavedl.test import ModelWithDenormalization, _validate_onnx_export

    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    wrapped = ModelWithDenormalization(
        _Identity(),
        scaler_mean=np.array([0.0, 0.0], dtype=np.float64),
        scaler_scale=np.array([1e-3, 1e10], dtype=np.float64),
    ).eval()
    sample = torch.tensor([[1.0, 1.0]], dtype=torch.float32)

    class _FakeSession:
        def __init__(self, *_a, **_k):
            pass

        def run(self, *_a, **_k):
            # Channel 0 has a 500,000x error (500.0 vs 0.001), channel 1 exact
            return [np.array([[500.0, 1e10]], dtype=np.float32)]

    monkeypatch.setattr(onnx, "load", lambda *_a, **_k: object())
    monkeypatch.setattr(onnx.checker, "check_model", lambda *_a, **_k: None)
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)

    assert _validate_onnx_export(wrapped, sample, str(tmp_path / "dummy.onnx")) is False


def test_periodic_checkpoint_recovery_and_empty_dir_skip(tmp_path):
    """M5: Staged periodic checkpoints recover from .prev; empty dirs are ignored."""
    from wavedl.train import _is_valid_checkpoint_dir, _recover_staged_checkpoint
    from wavedl.utils.checkpoint_io import load_training_meta, save_training_meta

    empty_dir = tmp_path / "epoch_1_checkpoint"
    empty_dir.mkdir()
    assert _is_valid_checkpoint_dir(empty_dir) is False

    backup = tmp_path / ".epoch_1_checkpoint.prev"
    backup.mkdir()
    torch.save({"w": torch.tensor([1.0])}, backup / "pytorch_model.bin")
    save_training_meta({"epoch": 1, "best_val_loss": 0.5}, backup)

    assert _recover_staged_checkpoint(str(tmp_path), "epoch_1_checkpoint") is True
    assert _is_valid_checkpoint_dir(empty_dir) is True
    assert load_training_meta(empty_dir)["epoch"] == 1


def test_cross_directory_resume_filters_history_by_epoch_and_empty_csv(
    tiny_training, tmp_path
):
    """M8: History truncation must filter by epoch value and tolerate 0-byte CSV."""
    import csv

    run, _, _ = tiny_training
    # Produce epoch_1_checkpoint (epoch=1)
    run("--epochs", "1")
    (tmp_path / "training_complete.flag").unlink(missing_ok=True)

    # Write a shifted history containing epochs 1 and 2 (simulating cross-dir resume)
    csv_path = tmp_path / "training_history.csv"
    csv_path.write_text(
        "epoch,train_loss,val_loss,val_r2,val_pearson,val_mae_avg,grad_norm,lr,epoch_time,total_time,MAE_Phys_P0\n"
        "1,1.0,1.0,0.0,0.0,1.0,0.1,0.001,0.1,0.1,1.0\n"
        "2,0.9,0.9,0.1,0.1,0.9,0.1,0.001,0.1,0.2,0.9\n"
        "3,0.8,0.8,0.2,0.2,0.8,0.1,0.001,0.1,0.3,0.8\n",
        encoding="utf-8",
    )
    run("--epochs", "2", "--resume", str(tmp_path / "epoch_1_checkpoint"))
    with csv_path.open("r", encoding="utf-8") as f:
        epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
    assert epochs == [1, 2]

    # Also verify empty 0-byte CSV does not crash resume
    (tmp_path / "training_complete.flag").unlink(missing_ok=True)
    csv_path.write_text("", encoding="utf-8")
    run("--epochs", "2", "--resume", str(tmp_path / "epoch_1_checkpoint"))
    with csv_path.open("r", encoding="utf-8") as f:
        epochs2 = [int(row["epoch"]) for row in csv.DictReader(f)]
    assert epochs2 == [2]


def test_empty_train_dataloader_raises_value_error(monkeypatch, tmp_path):
    """M7: Empty sharded train_dl must raise ValueError instead of ZeroDivisionError."""
    from accelerate import Accelerator
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl import train

    scaler = StandardScaler().fit(np.array([[1.0], [2.0]]))
    empty_loader = DataLoader(
        TensorDataset(torch.empty(0, 1), torch.empty(0, 1)), batch_size=2
    )
    val_loader = DataLoader(
        TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2
    )
    monkeypatch.setattr(
        train,
        "prepare_data",
        lambda *a, **k: (empty_loader, val_loader, scaler, (1,), 1),
    )
    monkeypatch.setattr(
        train, "_build_model_for_targets", lambda *a, **k: (_TinyVectorModel(), (1,))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--output_dir",
            str(tmp_path),
            "--workers",
            "0",
            "--precision",
            "no",
            "--epochs",
            "1",
            "--batch_size",
            "2",
        ],
    )
    args, _ = train.parse_args()
    accelerator = Accelerator(cpu=True, mixed_precision="no")
    try:
        with pytest.raises(ValueError, match="0 batches per rank"):
            train._run_training(args, accelerator)
    finally:
        accelerator.free_memory()
        accelerator.state._reset_state()


def test_hpo_rejects_ambiguous_4d_singleton_and_input_channels_one(tmp_path):
    """M30: HPO must reject ambiguous 4D inputs upfront consistently with prepare_data."""
    from wavedl.hpo import _detect_input_channels

    shallow_3d = tmp_path / "shallow3d.npz"
    np.savez(
        shallow_3d,
        input_train=np.zeros((6, 8, 32, 32), dtype=np.float32),
        output_train=np.zeros((6, 1), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="--single_channel"):
        _detect_input_channels(str(shallow_3d), input_channels=1)
    assert _detect_input_channels(str(shallow_3d), single_channel=True) == 1

    singleton_4d = tmp_path / "singleton4d.npz"
    np.savez(
        singleton_4d,
        input_train=np.zeros((6, 1, 32, 32), dtype=np.float32),
        output_train=np.zeros((6, 1), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="--single_channel"):
        _detect_input_channels(str(singleton_4d))
    assert _detect_input_channels(str(singleton_4d), single_channel=True) == 1


def test_launcher_keyboard_interrupt_waits_without_duplicate_sigint(
    monkeypatch, tmp_path
):
    """M6/H10: Interactive Ctrl-C must wait on child without sending a duplicate SIGINT."""
    from wavedl import launcher

    sent_signals = []

    class _FakeProc:
        def __init__(self):
            self.wait_calls = 0
            self._done = False

        def poll(self):
            return 0 if self._done else None

        def send_signal(self, sig):
            sent_signals.append(sig)
            raise ValueError("Windows ValueError simulation")

        def terminate(self):
            sent_signals.append("terminate")
            self._done = True

        def kill(self):
            sent_signals.append("kill")
            self._done = True

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise KeyboardInterrupt
            self._done = True
            return 130

    fake_proc = _FakeProc()
    monkeypatch.setattr(
        sys, "argv", ["wavedl-train", "--num_gpus", "1", "--model", "cnn"]
    )
    monkeypatch.setattr(launcher, "setup_environment", lambda: None)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda cmd: fake_proc)

    code = launcher.main()
    assert code == 130
    assert sent_signals == []
    assert fake_proc.wait_calls == 2


def test_train_cv_forwards_fresh_compile_cache_and_interrupted_exit_75(
    tmp_path, monkeypatch
):
    """H2 & M4: train.py --cv must forward fresh, isolate compile cache, and exit 75."""
    import os

    from wavedl import train
    from wavedl.utils import cross_validation

    data_npz = tmp_path / "cv_data.npz"
    np.savez(
        data_npz,
        input_train=np.zeros((8, 16), dtype=np.float32),
        output_train=np.zeros((8, 1), dtype=np.float32),
    )

    captured = {}

    def fake_run_cv(**kwargs):
        captured.update(kwargs)
        captured["triton_cache"] = os.environ.get("TRITON_CACHE_DIR", "")
        return {"_interrupted": True}

    monkeypatch.setattr(cross_validation, "run_cross_validation", fake_run_cv)
    monkeypatch.setenv("WAVEDL_CV_FOLD", "2")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wavedl-train",
            "--model",
            "cnn",
            "--data_path",
            str(data_npz),
            "--output_dir",
            str(tmp_path / "out"),
            "--cv",
            "2",
            "--fresh",
            "--compile",
            "--epochs",
            "1",
            "--precision",
            "no",
            "--workers",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 75
    assert captured["fresh"] is True
    assert captured["compile_model"] is True
    assert "cv_fold_2_pid_" in captured["triton_cache"]


def test_save_best_checkpoint_broadcasts_rank0_error(tmp_path, monkeypatch):
    """H15: Rank-0 checkpoint write failure must broadcast error instead of deadlocking peers."""
    from unittest.mock import MagicMock

    from wavedl import train

    broadcast_payloads = []
    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)

    def fake_broadcast(obj_list, src=0):
        broadcast_payloads.append(list(obj_list))
        if not accel.is_main_process:
            obj_list[0] = "OSError: disk full"

    monkeypatch.setattr(train.dist, "broadcast_object_list", fake_broadcast)

    # Non-main rank receives broadcasted rank-0 error instead of hanging at barrier
    accel = MagicMock()
    accel.is_main_process = False
    accel.num_processes = 2
    args = MagicMock(output_dir=str(tmp_path), model="cnn", allow_pickle=False)
    with pytest.raises(RuntimeError, match="disk full"):
        train._save_best_checkpoint(
            accelerator=accel,
            model=MagicMock(),
            args=args,
            epoch=0,
            best_val_loss=0.1,
            in_shape=(4,),
            out_dim=1,
            scaler=MagicMock(target_shape_=(1,)),
            logger=MagicMock(),
        )
    assert len(broadcast_payloads) >= 1


def test_atomic_csv_file_removes_partial_on_error(tmp_path):
    """LOW: Streaming manifest predictions.csv must not leave truncated files on error."""
    from wavedl.test import _atomic_csv_file

    target = tmp_path / "predictions.csv"
    with pytest.raises(RuntimeError, match="mid-stream"), _atomic_csv_file(target) as f:
        f.write("True_P0,Pred_P0\n1.0,1.0\n")
        raise RuntimeError("mid-stream")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_fresh_archives_legacy_pickle_checkpoint_without_allow_pickle(
    tiny_training, tmp_path
):
    """--fresh must archive legacy v1.x training_meta.pkl runs without requiring --allow_pickle."""
    import pickle

    run, _, _ = tiny_training
    legacy_ckpt = tmp_path / "best_checkpoint"
    legacy_ckpt.mkdir()
    torch.save({"w": torch.tensor([1.0])}, legacy_ckpt / "pytorch_model.bin")
    with (legacy_ckpt / "training_meta.pkl").open("wb") as f:
        pickle.dump({"epoch": 3, "best_val_loss": 0.5}, f)

    run("--epochs", "1", "--fresh")
    assert (tmp_path / "training_complete.flag").is_file()
    archives = list((tmp_path / "previous_runs").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "best_checkpoint" / "training_meta.pkl").is_file()


def test_auto_resume_legacy_pickle_broadcasts_error_in_ddp(tmp_path, monkeypatch):
    """Rank-0 --allow_pickle error during auto-resume discovery must broadcast to peers."""
    import pickle
    from unittest.mock import MagicMock

    from wavedl import train

    legacy_ckpt = tmp_path / "best_checkpoint"
    legacy_ckpt.mkdir()
    torch.save({"w": torch.tensor([1.0])}, legacy_ckpt / "pytorch_model.bin")
    with (legacy_ckpt / "training_meta.pkl").open("wb") as f:
        pickle.dump({"epoch": 3, "best_val_loss": 0.5}, f)

    broadcasts = []
    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        train.dist,
        "broadcast_object_list",
        lambda obj_list, src=0: broadcasts.append(list(obj_list)),
    )
    monkeypatch.setattr(train, "wait_for_everyone", lambda _acc: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--output_dir",
            str(tmp_path),
            "--workers",
            "0",
            "--precision",
            "no",
            "--epochs",
            "1",
        ],
    )
    args, _ = train.parse_args()
    accel = MagicMock()
    accel.is_main_process = True
    accel.num_processes = 2
    accel.device = torch.device("cpu")
    accel.mixed_precision = "no"

    with pytest.raises(ValueError, match="--allow_pickle"):
        train._run_training(args, accel)
    assert any(
        entry and entry[0] and "--allow_pickle" in str(entry[0]) for entry in broadcasts
    )


def test_launcher_sigbreak_waits_gracefully_without_immediate_terminate(monkeypatch):
    """Windows SIGBREAK must wait on child for checkpoint save instead of immediate terminate()."""
    import signal

    from wavedl import launcher

    terminated = []
    registered = {}

    class _FakeProc:
        def __init__(self):
            self.wait_calls = 0
            self._done = False

        def poll(self):
            return 0 if self._done else None

        def terminate(self):
            terminated.append("terminate")
            self._done = True

        def kill(self):
            terminated.append("kill")
            self._done = True

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                registered[21](21, None)
            self._done = True
            return 0

    fake_proc = _FakeProc()
    monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    monkeypatch.setattr(
        launcher.signal,
        "signal",
        lambda sig, handler: (registered.__setitem__(sig, handler) or signal.SIG_DFL),
    )
    monkeypatch.setattr(
        sys, "argv", ["wavedl-train", "--num_gpus", "1", "--model", "cnn"]
    )
    monkeypatch.setattr(launcher, "setup_environment", lambda: None)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda cmd: fake_proc)

    code = launcher.main()
    assert code == 143
    assert terminated == []
    assert fake_proc.wait_calls == 2


@pytest.mark.parametrize("kind", ["best", "periodic"])
def test_checkpoint_save_state_oserror_syncs_ddp_without_barrier_hang(
    tmp_path, monkeypatch, kind
):
    """Rank-0 save_state() ENOSPC must sync error via all_gather before wait_for_everyone."""
    from unittest.mock import MagicMock

    from wavedl import train

    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        train.dist, "broadcast_object_list", lambda obj_list, src=0: None
    )

    # 1) Rank 0 fails inside save_state(): must sync error, clean staging, and NOT hit barrier
    rank0_events: list[str] = []
    gathered_payloads: list[str | None] = []

    def rank0_all_gather(obj_list, obj):
        rank0_events.append("all_gather")
        gathered_payloads.append(obj)
        obj_list[0] = obj
        obj_list[1] = None

    def rank0_wait(_acc):
        rank0_events.append("wait")

    monkeypatch.setattr(train.dist, "all_gather_object", rank0_all_gather)
    monkeypatch.setattr(train, "wait_for_everyone", rank0_wait)

    staging_name = (
        ".best_checkpoint.staging" if kind == "best" else ".epoch_1_checkpoint.staging"
    )
    staging_path = tmp_path / staging_name

    def failing_save_state(path, **_kwargs):
        os_path = tmp_path / staging_name
        os_path.mkdir(parents=True, exist_ok=True)
        (os_path / "partial.bin").write_bytes(b"partial")
        raise OSError("No space left on device")

    accel0 = MagicMock()
    accel0.is_main_process = True
    accel0.num_processes = 2
    accel0.save_state.side_effect = failing_save_state
    args = MagicMock(output_dir=str(tmp_path), model="cnn", allow_pickle=False)

    with pytest.raises(OSError, match="No space left on device"):
        if kind == "best":
            train._save_best_checkpoint(
                accelerator=accel0,
                model=MagicMock(),
                args=args,
                epoch=0,
                best_val_loss=0.1,
                in_shape=(4,),
                out_dim=1,
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )
        else:
            train._save_periodic_checkpoint(
                accelerator=accel0,
                args=args,
                ckpt_name="epoch_1_checkpoint",
                meta_payload={"epoch": 1},
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )

    # Exactly one wait (after prep), then all_gather; NO post-save_state barrier wait
    assert rank0_events == ["wait", "all_gather"]
    assert gathered_payloads == ["OSError: No space left on device"]
    assert not staging_path.exists()

    # 2) Peer rank 1 succeeds in save_state() -> receives rank-0 error before barrier
    rank1_events: list[str] = []

    def rank1_all_gather(obj_list, obj):
        rank1_events.append("all_gather")
        obj_list[0] = "OSError: No space left on device"
        obj_list[1] = obj

    def rank1_wait(_acc):
        rank1_events.append("wait")

    monkeypatch.setattr(train.dist, "all_gather_object", rank1_all_gather)
    monkeypatch.setattr(train, "wait_for_everyone", rank1_wait)

    accel1 = MagicMock()
    accel1.is_main_process = False
    accel1.num_processes = 2
    accel1.save_state.return_value = None

    with pytest.raises(RuntimeError, match=r"Rank 0 failed.*No space left on device"):
        if kind == "best":
            train._save_best_checkpoint(
                accelerator=accel1,
                model=MagicMock(),
                args=args,
                epoch=0,
                best_val_loss=0.1,
                in_shape=(4,),
                out_dim=1,
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )
        else:
            train._save_periodic_checkpoint(
                accelerator=accel1,
                args=args,
                ckpt_name="epoch_1_checkpoint",
                meta_payload={"epoch": 1},
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )

    assert rank1_events == ["wait", "all_gather"]

    # 3) KeyboardInterrupt inside save_state() is NOT swallowed and cleans staging
    monkeypatch.setattr(train.dist, "is_initialized", lambda: False)
    accel_kb = MagicMock()
    accel_kb.is_main_process = True
    accel_kb.num_processes = 1

    def kb_save_state(path, **_kwargs):
        staging_path.mkdir(parents=True, exist_ok=True)
        raise KeyboardInterrupt

    accel_kb.save_state.side_effect = kb_save_state
    with pytest.raises(KeyboardInterrupt):
        if kind == "best":
            train._save_best_checkpoint(
                accelerator=accel_kb,
                model=MagicMock(),
                args=args,
                epoch=0,
                best_val_loss=0.1,
                in_shape=(4,),
                out_dim=1,
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )
        else:
            train._save_periodic_checkpoint(
                accelerator=accel_kb,
                args=args,
                ckpt_name="epoch_1_checkpoint",
                meta_payload={"epoch": 1},
                scaler=MagicMock(target_shape_=(1,)),
                logger=MagicMock(),
            )
    assert not staging_path.exists()


@pytest.mark.parametrize("failure_stage", ["fingerprints", "init_trackers"])
def test_rank0_setup_io_errors_broadcast_before_ddp_collectives(
    tmp_path, monkeypatch, failure_stage
):
    """Rank-0 fingerprint/tracker failures must broadcast errors before DDP collectives."""
    from unittest.mock import MagicMock

    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl import train

    scaler = StandardScaler().fit(np.array([[0.0], [1.0]]))
    loader = DataLoader(TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2)
    monkeypatch.setattr(
        train, "prepare_data", lambda *a, **k: (loader, loader, scaler, (1,), 1)
    )
    monkeypatch.setattr(
        train, "_build_model_for_targets", lambda *a, **k: (_TinyVectorModel(), (1,))
    )
    monkeypatch.setattr(train, "wait_for_everyone", lambda _acc: None)
    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)

    broadcasts: list[list[object]] = []
    monkeypatch.setattr(
        train.dist,
        "broadcast_object_list",
        lambda obj_list, src=0: broadcasts.append(list(obj_list)),
    )

    extra_argv = ["--wandb"] if failure_stage == "init_trackers" else []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--output_dir",
            str(tmp_path),
            "--workers",
            "0",
            "--precision",
            "no",
            "--epochs",
            "1",
            "--batch_size",
            "2",
            *extra_argv,
        ],
    )
    args, _ = train.parse_args()

    accel = MagicMock()
    accel.is_main_process = True
    accel.num_processes = 2
    accel.device = torch.device("cpu")
    accel.mixed_precision = "no"

    if failure_stage == "fingerprints":
        monkeypatch.setattr(
            train,
            "_compute_run_data_fingerprints",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError("fingerprint disk error")),
        )
        expected_msg = "fingerprint disk error"
        expected_exc = OSError
    else:
        monkeypatch.setattr(train, "WANDB_AVAILABLE", True)
        accel.init_trackers.side_effect = RuntimeError("wandb auth failure")
        expected_msg = "wandb auth failure"
        expected_exc = RuntimeError

    with pytest.raises(expected_exc, match=expected_msg):
        train._run_training(args, accel)

    assert any(
        entry and entry[0] and expected_msg in str(entry[0]) for entry in broadcasts
    )
    accel.prepare.assert_not_called()


def test_post_checkpoint_csv_and_flag_oserror_warn_and_reach_barrier(
    tiny_training, tmp_path, monkeypatch, caplog
):
    """Non-fatal CSV and completion-flag OSErrors must warn without skipping wait_for_everyone."""
    import builtins

    from wavedl import train

    run, _, _ = tiny_training
    barrier_calls = []
    orig_wait = train.wait_for_everyone

    def track_wait(acc):
        barrier_calls.append(True)
        return orig_wait(acc)

    monkeypatch.setattr(train, "wait_for_everyone", track_wait)
    monkeypatch.setattr(
        train,
        "_atomic_to_csv",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full csv")),
    )
    orig_open = builtins.open

    def fail_flag_open(file, mode="r", *args, **kwargs):
        if "w" in mode and str(file).endswith("training_complete.flag"):
            raise OSError("disk full flag")
        return orig_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fail_flag_open)

    with caplog.at_level(logging.WARNING):
        run("--epochs", "1", "--save_every", "1")

    assert "Could not update training_history.csv" in caplog.text
    assert "Could not write training_complete.flag" in caplog.text
    assert len(barrier_calls) >= 1


@pytest.mark.parametrize(
    ("initial_scale", "expected_scale"),
    [(0.5, 0.25), (1e-4, 1e-4)],
)
def test_grad_scaler_partial_window_backoff_allows_below_one(
    tmp_path, monkeypatch, initial_scale, expected_scale
):
    """Partial-window FP16 overflow must back off GradScaler below 1.0 down to 1e-4 floor."""
    from accelerate import Accelerator
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from wavedl import train

    class _StubGradScaler:
        def __init__(self, scale: float, backoff_factor: float = 0.5):
            self._scale = scale
            self._backoff = backoff_factor
            self.updates: list[float] = []

        def is_enabled(self) -> bool:
            return True

        def scale(self, outputs):
            return outputs

        def unscale_(self, optimizer) -> None:
            pass

        def step(self, optimizer, *args, **kwargs):
            return optimizer.step(*args, **kwargs)

        def get_scale(self) -> float:
            return self._scale

        def get_backoff_factor(self) -> float:
            return self._backoff

        def update(self, new_scale: float | None = None) -> None:
            if new_scale is not None:
                self._scale = float(new_scale)
                self.updates.append(self._scale)

        def state_dict(self) -> dict[str, float]:
            return {"scale": self._scale}

    x = torch.ones(2, 1)
    y = torch.ones(2, 1)
    scaler = StandardScaler().fit(np.array([[0.0], [2.0]]))
    model = _TinyVectorModel()
    torch.nn.init.constant_(model.linear.weight, 1.0)

    injected = {"done": False}

    def _inject_overflow_grad(grad):
        if not injected["done"]:
            injected["done"] = True
            return torch.full_like(grad, 1e37)
        return grad

    model.linear.weight.register_hook(_inject_overflow_grad)

    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    monkeypatch.setattr(
        train, "prepare_data", lambda *a, **k: (loader, loader, scaler, (1,), 1)
    )
    monkeypatch.setattr(
        train, "_build_model_for_targets", lambda *a, **k: (model, (1,))
    )
    monkeypatch.setattr(
        train,
        "create_training_curves",
        lambda *a, **k: __import__("matplotlib").pyplot.figure(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--output_dir",
            str(tmp_path),
            "--workers",
            "0",
            "--precision",
            "no",
            "--epochs",
            "1",
            "--batch_size",
            "64",
            "--grad_accum_steps",
            "4",
            "--grad_clip",
            "1.0",
            "--save_every",
            "0",
        ],
    )
    args, _ = train.parse_args()
    accelerator = Accelerator(
        cpu=True, mixed_precision="no", gradient_accumulation_steps=4
    )
    stub_scaler = _StubGradScaler(scale=initial_scale, backoff_factor=0.5)
    accelerator.scaler = stub_scaler
    try:
        train._run_training(args, accelerator)
        assert injected["done"] is True
        assert stub_scaler.updates == [pytest.approx(expected_scale)]
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
    finally:
        accelerator.free_memory()
        accelerator.state._reset_state()
