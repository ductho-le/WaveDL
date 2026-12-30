"""Regression tests for production utility failures found in the full audit."""

import argparse
import logging
from pathlib import Path
from unittest.mock import patch

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from scipy.sparse import csc_matrix, csr_matrix

from wavedl.utils.config import load_config, merge_config_with_args, validate_config
from wavedl.utils.constraints import ExpressionConstraint, PhysicsConstrainedLoss
from wavedl.utils.data import (
    NPZSource,
    load_test_data,
    load_training_data,
    prepare_data,
)
from wavedl.utils.distributed import broadcast_value, sync_tensor
from wavedl.utils.losses import LogCoshLoss
from wavedl.utils.metrics import (
    calc_pearson,
    calc_per_target_r2,
    plot_prediction_vs_index,
    plot_scientific_scatter,
)
from wavedl.utils.targets import create_target_scaler


def _write_marker(path):
    Path(path).write_text("unpickled")
    return np.ones((2, 3), dtype=np.float32)


class _PickleProbe:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return _write_marker, (self.path,)


class _CPUAccelerator:
    num_processes = 1
    is_main_process = True
    device = torch.device("cpu")

    @staticmethod
    def wait_for_everyone():
        pass


@pytest.mark.parametrize("method", ["load", "load_mmap", "load_outputs_only"])
def test_npz_pickle_never_executes_without_explicit_trust(tmp_path, method):
    marker = tmp_path / "marker"
    data_path = tmp_path / "unsafe.npz"
    probe = np.array([_PickleProbe(marker)], dtype=object)
    np.savez(data_path, X=probe, Y=probe)
    with pytest.raises(ValueError, match="trusted file"):
        getattr(NPZSource(), method)(data_path)
    assert not marker.exists()


def test_trusted_npz_sparse_loading_remains_supported(tmp_path):
    data_path = tmp_path / "trusted.npz"
    values = np.empty(4, dtype=object)
    for index in range(4):
        values[index] = csr_matrix(np.full((2, 3), index))
    np.savez(data_path, X=values, Y=np.ones((4, 1)))
    x, y = load_training_data(data_path, allow_pickle=True)
    assert x.shape == (4, 2, 3)
    np.testing.assert_array_equal(x[3], np.full((2, 3), 3))
    assert y.shape == (4, 1)


def test_trust_opt_in_is_part_of_cache_identity(tmp_path):
    source = tmp_path / "trusted.npz"
    objects = np.empty(6, dtype=object)
    for index in range(6):
        objects[index] = csr_matrix(np.full((2, 3), index))
    np.savez(source, X=objects, Y=np.arange(6).reshape(-1, 1))
    args = argparse.Namespace(
        data_path=str(source), seed=1, batch_size=2, workers=0, allow_pickle=True
    )
    prepare_data(args, logging.getLogger(__name__), _CPUAccelerator(), str(tmp_path))
    args.allow_pickle = False
    with pytest.raises(ValueError, match="trusted file"):
        prepare_data(
            args, logging.getLogger(__name__), _CPUAccelerator(), str(tmp_path)
        )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 1e100, 1j])
@pytest.mark.parametrize("key", ["X", "Y"])
def test_inference_rejects_nonfinite_complex_and_float32_overflow(
    tmp_path, invalid, key
):
    arrays = {"X": np.ones((3, 2)), "Y": np.ones((3, 1))}
    arrays[key] = arrays[key].astype(complex if isinstance(invalid, complex) else float)
    arrays[key][0, 0] = invalid
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="finite"):
        load_test_data(path)


def test_inference_rejects_sample_mismatch(tmp_path):
    path = tmp_path / "mismatch.npz"
    np.savez(path, X=np.ones((3, 2)), Y=np.ones((2, 1)))
    with pytest.raises(ValueError, match="sample mismatch"):
        load_test_data(path)


@pytest.mark.parametrize("key", ["X", "Y"])
def test_training_rejects_nonfinite_data_before_completing_cache(tmp_path, key):
    data = {"X": np.ones((6, 2, 3)), "Y": np.ones((6, 1))}
    data[key][0] = np.nan
    path = tmp_path / "invalid.npz"
    np.savez(path, **data)
    args = argparse.Namespace(data_path=str(path), seed=1, batch_size=2, workers=0)
    with pytest.raises(ValueError, match="finite real"):
        prepare_data(
            args, logging.getLogger(__name__), _CPUAccelerator(), str(tmp_path)
        )
    assert not (tmp_path / "data_metadata.json").exists()
    assert not (tmp_path / "data_metadata.pkl").exists()


def test_matlab_sparse_inference_supports_group_inputs(tmp_path):
    source = tmp_path / "sparse.mat"
    original = np.arange(12).reshape(4, 3)
    sparse = csc_matrix(original)
    with h5py.File(source, "w") as file:
        group = file.create_group("X")
        group["data"], group["ir"], group["jc"] = (
            sparse.data,
            sparse.indices,
            sparse.indptr,
        )
        group.attrs["MATLAB_sparse"] = sparse.shape[0]
        file["Y"] = np.arange(4).reshape(1, -1)
    x, y = load_test_data(source)
    np.testing.assert_array_equal(x[:, 0], original)
    assert y.shape == (4, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_logcosh_large_negative_errors_have_finite_loss_and_gradient(dtype):
    pred = torch.tensor([-60000.0, 60000.0], dtype=dtype, requires_grad=True)
    loss = LogCoshLoss()(pred, torch.zeros_like(pred))
    assert torch.isfinite(loss)
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([-0.5, 0.5], dtype=dtype))
    assert LogCoshLoss()(torch.zeros(1, dtype=dtype), torch.zeros(1, dtype=dtype)) == 0


def test_constraint_clamp_keywords_are_applied():
    pred = torch.tensor([[-2.0], [2.0]], requires_grad=True)
    constraint = ExpressionConstraint("clamp(y0, min=0, max=1) - 1")
    assert constraint(pred).item() == pytest.approx(0.5)
    constraint(pred).backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("expression", ["sin(y0, out=y1)", "clamp(y0, invalid=0)"])
def test_constraint_unknown_keywords_fail_instead_of_silently_ignoring(expression):
    with pytest.raises(ValueError, match="keyword"):
        ExpressionConstraint(expression)


def test_single_value_input_standard_deviation_is_zero():
    constraint = ExpressionConstraint("y0 - x_std")
    assert constraint(torch.zeros(3, 1), torch.ones(3, 1)).item() == 0


def test_constraint_negative_indices_and_fractional_index_rejection():
    pred, inp = torch.ones(2, 1), torch.ones(2, 3)
    assert ExpressionConstraint("y0 - x[-1]")(pred, inp).item() == 0
    with pytest.raises(ValueError, match="integer indices"):
        ExpressionConstraint("x[0.9]")(pred, inp)


@pytest.mark.parametrize("weights", [[], [-1.0], [float("nan")], [float("inf")]])
def test_constraint_weights_must_be_finite_nonnegative(weights):
    with pytest.raises(ValueError, match="weights"):
        PhysicsConstrainedLoss(torch.nn.MSELoss(), weights=weights)


@pytest.mark.parametrize(
    "text", ["- lr: 0.01", "plain string", "1: value", "a_b: 1\na:\n  b: 2"]
)
def test_malformed_configuration_is_rejected(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_config(path)


def test_config_preserves_nargs_lists_and_bool_types(monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--constraint", nargs="+", type=str, default=[])
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args([])
    monkeypatch.setattr("sys.argv", ["test"])
    result = merge_config_with_args({"constraint": ["y0 > 0", "y1 < 1"]}, args, parser)
    assert result.constraint == ["y0 > 0", "y1 < 1"]
    assert validate_config({"fresh": "false", "batch_size": 2.5}, parser=parser)
    assert not validate_config({"fresh": False, "batch_size": 2}, parser=parser)


def test_single_process_float_broadcast_preserves_python_precision():
    value = 1.2345678901234567
    assert broadcast_value(value, _CPUAccelerator()) == value


@pytest.mark.parametrize(
    "reduction,operation",
    [("max", torch.distributed.ReduceOp.MAX), ("min", torch.distributed.ReduceOp.MIN)],
)
def test_extrema_sync_uses_correct_collective_and_does_not_mutate_input(
    reduction, operation
):
    accelerator = _CPUAccelerator()
    accelerator.num_processes = 2
    tensor = torch.tensor([2.0, 4.0])
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce") as reduce,
    ):
        reduce.side_effect = lambda value, op: value.add_(1)
        result = sync_tensor(tensor, accelerator, reduction)
    assert reduce.call_args.kwargs["op"] == operation
    torch.testing.assert_close(tensor, torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(result, torch.tensor([3.0, 5.0]))


@pytest.mark.parametrize(
    "function", [calc_pearson, calc_per_target_r2, create_target_scaler]
)
def test_invalid_values_cannot_be_reported_as_valid_metrics(function):
    values = np.array([[0.0], [np.nan], [1.0]])
    with pytest.raises(ValueError, match="finite real"):
        function(values) if function is create_target_scaler else function(
            values, values
        )


def test_pearson_is_invariant_to_physical_units():
    values = np.arange(5.0).reshape(-1, 1) * 1e-12
    assert calc_pearson(values, -values) == pytest.approx(-1.0)


def test_scatter_r2_uses_float64_like_reported_metrics():
    values = np.array([1e9, 1e9 + 64, 1e9, 1e9 + 64], dtype=np.float32).reshape(-1, 1)
    figure = plot_scientific_scatter(values, values[::-1])
    try:
        assert "-3.0000" in figure.axes[0].get_title()
    finally:
        plt.close(figure)


def test_prediction_index_plot_preserves_original_sample_order():
    values = np.arange(50.0).reshape(-1, 1)
    figure = plot_prediction_vs_index(values, values, max_samples=10)
    try:
        np.testing.assert_array_equal(
            figure.axes[0].lines[0].get_ydata(), np.arange(10)
        )
    finally:
        plt.close(figure)


def test_dense_batch_sizes_are_bounded_by_memory():
    from wavedl.utils.data import _bounded_batch_size

    assert _bounded_batch_size((1000, 2, 512, 512), np.float32, 256) == 8
    assert _bounded_batch_size((1000, 2), np.float32, 256) == 256
    assert _bounded_batch_size((10, 10, 4096, 4096), np.float32, 256) == 1


def test_short_multistep_training_does_not_decay_lr_before_first_update():
    from wavedl.utils.schedulers import get_scheduler

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    scheduler = get_scheduler("multistep", optimizer, epochs=2)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert 0 not in scheduler.milestones


@pytest.mark.parametrize("scheduler", ["plateau", "linear_warmup", "onecycle"])
def test_invalid_warmup_combinations_do_not_mutate_optimizer(scheduler):
    from wavedl.utils.schedulers import get_scheduler_with_warmup

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    with pytest.raises(ValueError, match="does not support"):
        get_scheduler_with_warmup(scheduler, optimizer)
    assert optimizer.param_groups[0]["lr"] == 0.1


def test_zero_weight_disables_constraint_evaluation():
    criterion = PhysicsConstrainedLoss(
        torch.nn.MSELoss(), [ExpressionConstraint("y0 / 0")], weights=[0.0]
    )
    assert criterion(torch.ones(1, 1), torch.ones(1, 1)).item() == 0


def test_all_registered_model_classes_are_exported_in_models_all():
    import wavedl.models as models_pkg

    exported_classes = {
        obj
        for name in models_pkg.__all__
        if isinstance(obj := getattr(models_pkg, name), type)
    }
    for reg_name, cls in models_pkg.MODEL_REGISTRY.items():
        assert cls in exported_classes, (
            f"Registered model '{reg_name}' ({cls.__name__}) is not exported in wavedl.models.__all__"
        )


def test_diagnostic_plots_validate_inputs_and_support_dense_fields():
    from wavedl.utils.metrics import (
        plot_correlation_heatmap,
        plot_error_boxplot,
        plot_error_cdf,
        plot_qq,
    )

    bad = np.array([[0.0], [np.nan], [1.0]])
    for plot_fn in (
        plot_qq,
        plot_correlation_heatmap,
        plot_error_cdf,
        plot_error_boxplot,
    ):
        with pytest.raises(ValueError, match="finite real"):
            plot_fn(bad, bad)

    rng = np.random.default_rng(7)
    y_true = rng.normal(size=(4, 2, 3, 5))
    y_pred = y_true + rng.normal(scale=0.1, size=y_true.shape)
    for plot_fn in (
        plot_qq,
        plot_correlation_heatmap,
        plot_error_cdf,
        plot_error_boxplot,
    ):
        fig = plot_fn(y_true, y_pred, param_names=["C0", "C1"])
        plt.close(fig)


@pytest.mark.parametrize("use_tex", [False, True])
def test_relative_boxplot_percent_label_matches_renderer(monkeypatch, use_tex):
    import io

    from wavedl.utils import metrics

    monkeypatch.setattr(metrics, "_style_configured", True)
    # Inspect the TeX label without requiring a system TeX installation.
    # The non-TeX branch also renders an SVG to verify the actual output.
    if use_tex:
        monkeypatch.setattr(plt, "tight_layout", lambda: None)
    with plt.rc_context({"text.usetex": use_tex, "svg.fonttype": "none"}):
        fig = metrics.plot_error_boxplot(
            np.ones((3, 1)), np.array([[1.1], [1.2], [1.3]]), use_relative=True
        )
        try:
            expected = r"Relative Error (\%)" if use_tex else "Relative Error (%)"
            assert fig.axes[0].get_ylabel() == expected
            if not use_tex:
                output = io.StringIO()
                fig.savefig(output, format="svg")
                assert "Relative Error (%)" in output.getvalue()
                assert r"Relative Error (\%)" not in output.getvalue()
        finally:
            plt.close(fig)


def test_config_bare_dot_aliases_and_flat_over_nested_precedence(tmp_path):
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        "output_dir: .\nmixed_precision: fp16\nlr: 0.01\noptimizer:\n  lr: -1\n",
        encoding="utf-8",
    )
    loaded = load_config(str(cfg_path))
    assert loaded["output_dir"] == "."
    assert validate_config(loaded) == []

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="out")
    parser.add_argument("--precision", type=str, default="bf16")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args([])
    merged = merge_config_with_args(loaded, args, parser=parser, argv=[])
    assert merged.output_dir == "."
    assert merged.precision == "fp16"
    assert merged.lr == pytest.approx(0.01)


def test_constraints_pow_exp_overflow_and_file_module_cleanup(tmp_path):
    import sys

    from wavedl.utils.constraints import FileConstraint

    # Fractional/negative base with learnable exponent stays finite with finite grads
    y = torch.tensor([[-0.5, 1.5], [2.0, 0.5]], dtype=torch.float32, requires_grad=True)
    loss_pow = ExpressionConstraint("y0 ** y1 > 0")(y)
    assert torch.isfinite(loss_pow)
    loss_pow.backward()
    assert y.grad is not None and torch.isfinite(y.grad).all()

    # Negative exponent near zero stays finite in fp32 MSE
    y_neg = torch.tensor([[0.0], [1.0]], dtype=torch.float32, requires_grad=True)
    loss_neg = ExpressionConstraint("y0 ** -2 < 10")(y_neg)
    assert torch.isfinite(loss_neg)
    loss_neg.backward()
    assert y_neg.grad is not None and torch.isfinite(y_neg.grad).all()

    # Large exp stays finite under MSE squaring
    y_exp = torch.tensor([[1000.0]], dtype=torch.float32, requires_grad=True)
    loss_exp = ExpressionConstraint("exp(y0) < 10")(y_exp)
    assert torch.isfinite(loss_exp)
    loss_exp.backward()
    assert y_exp.grad is not None and torch.isfinite(y_exp.grad).all()

    # Overflowing integer literal raises ValueError cleanly (not OverflowError)
    with pytest.raises(ValueError, match=r"finite real"):
        ExpressionConstraint(f"y0 < {'1' + '0' * 400}")

    # FileConstraint cleans up sys.modules after loading
    py_file = tmp_path / "custom_c.py"
    py_file.write_text(
        "def constraint(y_pred, inputs):\n    return (-y_pred[:, 0]).relu()\n",
        encoding="utf-8",
    )
    before_mods = {k for k in sys.modules if k.startswith("wavedl_constraint_")}
    fc = FileConstraint(str(py_file))
    after_mods = {k for k in sys.modules if k.startswith("wavedl_constraint_")}
    assert before_mods == after_mods
    assert torch.isfinite(fc(torch.tensor([[-1.0, 2.0]])))


def test_onecycle_preserves_differential_lrs_and_warmup_restores_lr():
    from wavedl.utils.schedulers import get_scheduler, get_scheduler_with_warmup

    p1 = torch.nn.Parameter(torch.randn(4))
    p2 = torch.nn.Parameter(torch.randn(4))
    opt = torch.optim.AdamW(
        [{"params": [p1], "lr": 1e-4}, {"params": [p2], "lr": 1e-3}]
    )
    sched = get_scheduler("onecycle", opt, epochs=5, steps_per_epoch=4)
    assert sched.total_steps == 20
    assert opt.param_groups[1]["max_lr"] == pytest.approx(
        10.0 * opt.param_groups[0]["max_lr"]
    )

    opt2 = torch.optim.AdamW([p1], lr=5e-4)
    with pytest.raises(ValueError, match="warmup_epochs"):
        get_scheduler_with_warmup("cosine", opt2, warmup_epochs=10, epochs=5)
    assert opt2.param_groups[0]["lr"] == pytest.approx(5e-4)


def test_optimizer_honors_submodule_no_weight_decay():
    from wavedl.utils.optimizers import get_optimizer_with_param_groups

    class _Child(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.special = torch.nn.Parameter(torch.ones(2, 2))
            self.regular = torch.nn.Parameter(torch.ones(2, 2))

        def no_weight_decay(self):
            return {"special"}

    class _Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = _Child()

    model = _Parent()
    opt = get_optimizer_with_param_groups("adamw", model, lr=1e-3, weight_decay=0.05)
    no_decay_ids = {
        id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]
    }
    decay_ids = {
        id(p) for g in opt.param_groups if g["weight_decay"] > 0.0 for p in g["params"]
    }
    assert id(model.child.special) in no_decay_ids
    assert id(model.child.regular) in decay_ids


def test_spatial_target_scaler_constant_large_offset_and_chunked_fit():
    from wavedl.utils.targets import SpatialTargetScaler

    rng = np.random.default_rng(11)
    y = np.empty((12, 2, 4, 4), dtype=np.float64)
    y[:, 0] = 1e6
    y[:, 1] = rng.normal(loc=2.0, scale=0.5, size=(12, 4, 4))

    s_full = create_target_scaler(y)
    s_batch = SpatialTargetScaler().fit_batches([y[:5], y[5:]])
    assert s_full.scale_[0] == pytest.approx(1.0)
    assert s_batch.scale_[0] == pytest.approx(1.0)
    np.testing.assert_allclose(s_full.mean_, s_batch.mean_, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(s_full.scale_, s_batch.scale_, rtol=1e-7, atol=1e-7)


def test_metrics_edge_cases_and_streaming_validation():
    from wavedl.utils.metrics import MetricTracker, StreamingFieldMetrics

    tracker = MetricTracker()
    tracker.update(999.0, n=0)
    assert tracker.count == 0
    assert tracker.avg == 0.0

    sfm = StreamingFieldMetrics(2)
    sfm.update(np.ones((2, 2, 4, 4)), np.ones((2, 2, 4, 4)))
    assert sfm.sample_count == 2
    with pytest.raises(ValueError, match="field channel"):
        sfm.update(np.ones((2, 3, 4, 4)), np.ones((2, 3, 4, 4)))
    assert sfm.sample_count == 2

    const_y = np.full((8, 1), 1e6, dtype=np.float64)
    assert calc_per_target_r2(const_y, const_y)[0] == pytest.approx(1.0)
    assert calc_per_target_r2(const_y, const_y + 1.0)[0] == pytest.approx(0.0)
    assert calc_pearson(const_y, const_y) == pytest.approx(0.0)
