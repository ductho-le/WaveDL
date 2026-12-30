"""Regression coverage for model numerics and frozen feature extractors."""

import pytest
import torch
from torch import nn

from wavedl.models import build_model
from wavedl.models._pretrained_utils import (
    DropPath,
    GRN1d,
    GRN2d,
    GRN3d,
    adapt_input_channels,
    freeze_backbone,
)
from wavedl.models.mamba import SelectiveSSM
from wavedl.models.wavenet import GatedResidualBlock, WaveNetBase


def _reference_scan(x, delta, a, b, c, d):
    transition = torch.exp(delta.unsqueeze(-1) * a)
    forcing = delta.unsqueeze(-1) * b.unsqueeze(2) * x.unsqueeze(-1)
    state = x.new_zeros(x.shape[0], x.shape[2], a.numel())
    outputs = []
    for t in range(x.shape[1]):
        state = transition[:, t] * state + forcing[:, t]
        outputs.append((c[:, t].unsqueeze(1) * state).sum(-1) + d * x[:, t])
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("length", [1, 9, 64, 257, 513])
@pytest.mark.parametrize("chunked", [False, True])
def test_selective_scan_realistic_decay_values_and_gradients(length, chunked):
    """Ordinary initialized decays must not erase later states or gradients."""
    torch.manual_seed(73)
    inputs = [
        torch.randn(2, length, 4, dtype=torch.float64),
        torch.rand(2, length, 4, dtype=torch.float64) + 0.5,
        -torch.arange(1, 4, dtype=torch.float64),
        torch.randn(2, length, 3, dtype=torch.float64),
        torch.randn(2, length, 3, dtype=torch.float64),
        torch.randn(4, dtype=torch.float64),
    ]
    inputs = [x.requires_grad_() for x in inputs]
    ssm = SelectiveSSM(2, d_state=3, chunk_size=31)
    scan = ssm._chunked_selective_scan if chunked else ssm._selective_scan_single
    actual = scan(*inputs)
    expected = _reference_scan(*inputs)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    probe = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * probe).sum(), inputs)
    expected_grads = torch.autograd.grad((expected * probe).sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-9, rtol=1e-9)


def test_selective_scan_zero_transitions_keep_current_input():
    ssm = SelectiveSSM(1, d_state=1, chunk_size=3)
    x = torch.ones(1, 8, 2)
    delta = torch.ones_like(x)
    states = torch.ones(1, 8, 1)
    for scan in [ssm._selective_scan_single, ssm._chunked_selective_scan]:
        result = scan(x, delta, torch.tensor([-1000.0]), states, states, torch.zeros(2))
        torch.testing.assert_close(result, x)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_drop_path_rejects_invalid_probability(probability):
    with pytest.raises(ValueError, match="drop_prob"):
        DropPath(probability)


def test_drop_path_probability_one_has_zero_finite_gradient():
    layer = DropPath(1.0)
    x = torch.ones(3, 4, requires_grad=True)
    actual = layer(x)
    torch.testing.assert_close(actual, torch.zeros_like(x))
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    layer.eval()
    torch.testing.assert_close(layer(x), x)


@pytest.mark.parametrize(
    "grn,shape", [(GRN1d, (1024,)), (GRN2d, (32, 32)), (GRN3d, (8, 8, 16))]
)
def test_grn_half_precision_norm_does_not_overflow(grn, shape):
    layer = grn(2).half()
    x = torch.full((1, 2, *shape), 3000.0, dtype=torch.float16, requires_grad=True)
    result = layer(x)
    torch.testing.assert_close(result, x)
    result.float().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.gamma.grad).all()


def test_input_adaptation_preserves_padding_subclass_and_tensor_properties():
    from timm.layers import Conv2dSame

    original = Conv2dSame(3, 4, kernel_size=3, stride=2, bias=True).double().eval()
    original.requires_grad_(False)
    adapted = adapt_input_channels(original, new_in_channels=1)
    assert type(adapted) is type(original)
    assert adapted.weight.dtype == original.weight.dtype
    assert adapted.weight.device == original.weight.device
    assert not adapted.training and not adapted.weight.requires_grad
    torch.testing.assert_close(adapted.bias, original.bias)
    x = torch.randn(2, 1, 6, 8, dtype=torch.float64)
    # Summing RGB weights matches feeding a replicated grayscale image through
    # the pretrained RGB stem, preserving bias and downstream BatchNorm scale.
    expected = original(x.expand(-1, 3, -1, -1))
    torch.testing.assert_close(adapted(x), expected)


def test_input_adaptation_preserves_existing_channels():
    original = nn.Conv2d(3, 4, 1)
    adapted = adapt_input_channels(original, new_in_channels=3)
    torch.testing.assert_close(adapted.weight, original.weight)
    torch.testing.assert_close(adapted.bias, original.bias)


def test_freeze_utility_does_not_match_nested_fc_names():
    backbone = nn.ModuleDict(
        {"features": nn.ModuleDict({"fc1": nn.Linear(3, 3)}), "fc": nn.Linear(3, 1)}
    )
    freeze_backbone(backbone, exclude_patterns=["fc"])
    assert all(not p.requires_grad for p in backbone["features"].parameters())
    assert all(p.requires_grad for p in backbone["fc"].parameters())


@pytest.mark.parametrize(
    "name,shape,head",
    [
        ("regnet_y_400mf", (64, 64), "fc"),
        ("resnet3d_18", (8, 32, 32), "fc"),
        ("resnet18_pretrained", (64, 64), "fc"),
        ("efficientnet_b0", (64, 64), "classifier"),
        ("mobilenet_v3_small", (64, 64), "classifier"),
        ("fastvit_t8", (64, 64), None),
    ],
)
def test_frozen_backbone_weights_modes_buffers_and_head_gradients(name, shape, head):
    model = build_model(name, shape, 2, pretrained=False, freeze_backbone=True)
    for training in [True, False, True]:
        model.train(training)
        assert model.training is training
        for path, module in model.backbone.named_modules():
            is_head = head is not None and (path == head or path.startswith(head + "."))
            assert module.training is (training and is_head), path
    for path, param in model.backbone.named_parameters():
        assert param.requires_grad is (
            head is not None and path.startswith(head + ".")
        ), path
    buffers = {name: value.clone() for name, value in model.backbone.named_buffers()}
    result = model(torch.randn(2, 1, *shape))
    result.square().mean().backward()
    for name, value in model.backbone.named_buffers():
        torch.testing.assert_close(value, buffers[name], rtol=0, atol=0)
    regression_head = model.backbone.get_submodule(head) if head else model.head
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in regression_head.parameters()
    )


@pytest.mark.parametrize("kernel_size", [1, 2, 3, 4])
@pytest.mark.parametrize("dilation", [1, 2, 3])
def test_wavenet_preserves_length_for_even_and_odd_kernels(kernel_size, dilation):
    block = GatedResidualBlock(4, 6, kernel_size, dilation, dropout=0)
    x = torch.randn(2, 4, 17, requires_grad=True)
    residual, skip = block(x)
    assert residual.shape == (2, 4, 17)
    assert skip.shape == (2, 6, 17)
    (residual.mean() + skip.mean()).backward()
    assert torch.isfinite(x.grad).all()


def test_wavenet_reports_convolutional_receptive_field():
    model = WaveNetBase(
        (32,), 1, channels=4, skip_channels=8, n_layers=3, kernel_size=3
    )
    assert model.receptive_field == 1 + (3 - 1) * (1 + 2 + 4)


@pytest.mark.parametrize(
    "name",
    ["convnext_v2_tiny", "unireplknet_tiny", "s4d_small", "wavenet_small", "tcn_small"],
)
def test_variant_default_config_round_trip(name):
    from wavedl.models import get_model

    model_class = get_model(name)
    config = model_class.get_default_config()
    model = model_class((32,), 2, **config).eval()
    with torch.no_grad():
        result = model(torch.randn(1, 1, 32))
    assert result.shape == (1, 2)
    assert torch.isfinite(result).all()
    # A returned configuration must not mutate later model defaults.
    for value in config.values():
        if isinstance(value, list):
            value.clear()
    assert all(
        value
        for value in model_class.get_default_config().values()
        if isinstance(value, list)
    )


def test_wavenet_has_no_unused_trainable_parameters():
    model = WaveNetBase((17,), 2, channels=4, skip_channels=8, n_layers=2)
    model(torch.randn(2, 1, 17)).square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert "blocks.1.residual_conv.weight" in model.state_dict()


def test_registry_and_build_model_channel_validation():
    from wavedl.models.registry import register_model

    with pytest.raises(TypeError, match=r"nn\.Module"):
        register_model("_invalid_non_module_test")(object)

    with pytest.raises(ValueError, match="in_channels=3"):
        build_model("cnn", in_shape=(16, 16), out_size=2, in_channels=3)


def test_fastvit_reparameterize_single_channel_forward():
    model = build_model("fastvit_t8", in_shape=(64, 64), out_size=2, pretrained=False)
    model.eval()
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        before = model(x)
    model.reparameterize()
    with torch.no_grad():
        after = model(x)
    assert after.shape == (1, 2)
    assert torch.isfinite(after).all()
    torch.testing.assert_close(before, after, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("norm", ["bn", "gn"])
def test_inversionnet_tiny_grid_singleton_safe_norms(norm):
    from wavedl.models.inversionnet import InversionNet

    model = InversionNet(
        in_shape=(16, 16), out_size=1, out_shape=(1, 16, 16), in_channels=1, norm=norm
    ).train()
    x = torch.randn(1, 1, 16, 16)
    y = model(x)
    assert y.shape == (1, 1, 16, 16)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_s4d_kernel_checkpointing_float64_and_guard():
    from wavedl.models.s4d import S4DKernel

    kernel = S4DKernel(d_model=8, d_state=4)
    with pytest.raises(ValueError, match="positive"):
        kernel(0)

    k_long = kernel(1100)
    assert k_long.shape == (8, 1100)
    assert torch.isfinite(k_long).all()
    k_long.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in kernel.parameters()
        if p.requires_grad
    )

    k64 = kernel(32, dtype=torch.float64)
    assert k64.dtype == torch.float64
    assert torch.isfinite(k64).all()


def test_mamba_chunk_size_forwarding_and_a_log_stability():
    from wavedl.models.mamba import Mamba1DBase

    model = Mamba1DBase((96,), 2, d_model=16, n_layers=1, chunk_size=32)
    assert model.blocks[0].ssm.chunk_size == 32
    with torch.no_grad():
        model.blocks[0].ssm.A_log.fill_(100.0)
    x = torch.randn(2, 1, 96)
    out = model(x)
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_vit_default_config_resnet_in_channels_and_maxvit_native_size():
    from wavedl.models.maxvit import MaxViTBase
    from wavedl.models.resnet import ResNet18
    from wavedl.models.vit import ViTBase

    assert ViTBase.get_default_config()["pad_if_needed"] is False
    assert ResNet18((32, 32), 2, pretrained=False).in_channels == 1
    assert MaxViTBase._get_native_size("maxvit_tiny_tf_384.in1k") == 384


def test_compute_num_groups_and_inversionnet_dynamic_tiny_grid():
    """compute_num_groups keeps >= 2 channels/group (C > 1) so InversionNet GN never collapses."""
    from wavedl.models.base import compute_num_groups

    assert compute_num_groups(1) == 1
    assert compute_num_groups(2) == 1
    assert compute_num_groups(7) == 1
    assert compute_num_groups(32) == 16
    assert compute_num_groups(48) == 16
    assert compute_num_groups(64) == 32

    model = build_model(
        "inversionnet",
        in_shape=(64, 64),
        out_size=2,
        out_shape=(2, 16, 16),
        norm="gn",
    )
    for training in (True, False):
        model.train(training)
        for batch_size in (1, 2):
            x = torch.randn(batch_size, 1, 2, 2, requires_grad=training)
            out = model(x)
            assert out.shape == (batch_size, 2, 16, 16)
            assert torch.isfinite(out).all()
            assert out.abs().max().item() > 0
            if training:
                out.square().mean().backward()
                assert x.grad is not None and torch.isfinite(x.grad).all()
                assert x.grad.abs().max().item() < 1e4
                model.zero_grad(set_to_none=True)


def test_s4d_zero_prefix_pulse_amplitude_zoh_and_legacy_v1_checkpoint():
    """S4D v2 stabilizes zero-prefix waveforms, uses ZOH B_bar & per-channel dt, and loads v1."""
    import math

    from wavedl.models.s4d import S4D, S4DKernel

    torch.manual_seed(0)
    length = 1024
    model = S4D(in_shape=(length,), out_size=3)

    # Layer-0 must preserve input amplitude rather than collapsing to sign(x)
    h_small = model.layers[0].norm(
        model.input_proj(torch.full((1, 1, 1), 0.5)).permute(0, 2, 1)
    )
    h_large = model.layers[0].norm(
        model.input_proj(torch.full((1, 1, 1), 100.0)).permute(0, 2, 1)
    )
    assert (h_small - h_large).abs().max().item() > 0.5

    # Realistic 30%-zero pre-arrival wave pulse must produce bounded gradients
    t = torch.linspace(0, 1, length)
    pulse = torch.zeros(length)
    mask = t >= 0.3
    pulse[mask] = torch.exp(-(((t[mask] - 0.5) / 0.08) ** 2)) * torch.sin(
        2 * math.pi * 20 * (t[mask] - 0.3)
    )
    x_pulse = pulse.view(1, 1, length).expand(2, 1, length).clone()
    out = model(x_pulse)
    out.square().mean().backward()
    max_grad = max(
        p.grad.abs().max().item() for p in model.parameters() if p.grad is not None
    )
    assert torch.isfinite(out).all()
    assert max_grad < 1e3

    # ZOH B_bar keeps kernel L1 norm bounded and uses per-channel log_dt
    k0 = model.layers[0].kernel
    assert int(k0.s4d_version.item()) == 2
    assert k0.log_dt.shape == (model.d_model, 1)
    assert k0(2048).abs().sum(dim=-1).max().item() < 5.0

    # Legacy v1 checkpoint (absent s4d_version, (d_model, d_state) log_dt) loads strictly
    kern = S4DKernel(d_model=8, d_state=4)
    legacy_log_dt = torch.randn(8, 4) * 0.5 - 4.0
    legacy_sd = {
        "log_dt": legacy_log_dt,
        "A_real": -0.5 * torch.ones(4),
        "A_imag": math.pi * torch.arange(4, dtype=torch.float32),
        "C_real": torch.randn(8, 4) * 0.02,
        "C_imag": torch.randn(8, 4) * 0.02,
    }
    kern.load_state_dict(legacy_sd, strict=True)
    assert kern._legacy_v1 is True
    assert int(kern.s4d_version.item()) == 1
    assert kern.log_dt.shape == (8, 4)
    k_legacy = kern(16)
    assert k_legacy.shape == (8, 16) and torch.isfinite(k_legacy).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("amp_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_s4d_cuda_amp_waveforms_no_nans(amp_dtype):
    """S4D must stay finite under FP32/BF16/FP16 AMP on pulses, sines, and noise."""
    import math

    from wavedl.models.s4d import S4D

    length = 1024
    t = torch.linspace(0, 1, length, device="cuda")
    pulse = torch.zeros(length, device="cuda")
    mask = t >= 0.3
    pulse[mask] = torch.exp(-(((t[mask] - 0.5) / 0.08) ** 2)) * torch.sin(
        2 * math.pi * 20 * (t[mask] - 0.3)
    )
    inputs = [
        pulse.view(1, 1, length).expand(2, 1, length).clone(),
        torch.sin(torch.linspace(0, 4 * math.pi, length, device="cuda"))
        .view(1, 1, length)
        .expand(2, 1, length)
        .clone(),
        torch.randn(2, 1, length, device="cuda"),
    ]
    for x in inputs:
        torch.manual_seed(0)
        model = S4D(in_shape=(length,), out_size=3).cuda()
        with torch.amp.autocast(
            "cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)
        ):
            out = model(x)
            loss = out.square().mean()
        loss.backward()
        assert torch.isfinite(out).all()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.requires_grad
        )


@pytest.mark.parametrize(
    "model_name,in_shape,extra",
    [
        ("cnn", (32, 32), {}),
        ("resnet18", (16, 16), {}),
        ("resnet18_pretrained", (32, 32), {"pretrained": False}),
        ("densenet121", (32, 32), {}),
        ("densenet121_pretrained", (32, 32), {"pretrained": False}),
        ("efficientnet_b0", (32, 32), {"pretrained": False}),
        ("efficientnet_v2_s", (32, 32), {"pretrained": False}),
        ("mobilenet_v3_small", (32, 32), {"pretrained": False}),
        ("regnet_y_400mf", (32, 32), {"pretrained": False}),
        ("resnet3d_18", (4, 16, 16), {"pretrained": False}),
        ("unet_regression", (16, 16), {"base_channels": 4, "depth": 2}),
        ("unet_field", (16, 16), {"base_channels": 4, "depth": 2}),
        ("caformer_s18", (32, 32), {"pretrained": False}),
        ("efficientvit_b1", (32, 32), {"pretrained": False}),
        ("fastvit_t8", (32, 32), {"pretrained": False}),
        ("maxvit_tiny", (64, 64), {"pretrained": False}),
    ],
)
@pytest.mark.parametrize("bad_dropout", [1.0, -0.1, float("nan"), True, False])
def test_models_reject_invalid_dropout_rate(model_name, in_shape, extra, bad_dropout):
    with pytest.raises(ValueError, match="dropout_rate"):
        build_model(
            model_name,
            in_shape=in_shape,
            out_size=2,
            dropout_rate=bad_dropout,
            **extra,
        )


@pytest.mark.parametrize(
    "model_name,in_shape,extra",
    [
        ("resnet18_pretrained", (16, 16), {"pretrained": False}),
        ("densenet121", (29, 29), {"block_config": [2, 2, 2, 2], "growth_rate": 8}),
        ("densenet121_pretrained", (29, 29), {"pretrained": False}),
        ("efficientnet_b0", (16, 16), {"pretrained": False}),
        ("efficientnet_v2_s", (16, 16), {"pretrained": False}),
        ("mobilenet_v3_small", (16, 16), {"pretrained": False}),
        ("regnet_y_400mf", (16, 16), {"pretrained": False}),
        ("resnet3d_18", (4, 8, 8), {"pretrained": False}),
        ("efficientvit_b1", (16, 16), {"pretrained": False}),
        ("fastvit_t8", (16, 16), {"pretrained": False}),
    ],
)
def test_batchnorm_models_support_batch_size_one_at_min_size(
    model_name, in_shape, extra
):
    """Singleton-safe BatchNorm prevents B=1 training crashes at declared min_size."""
    model = build_model(model_name, in_shape=in_shape, out_size=2, **extra).train()
    x = torch.randn(1, 1, *in_shape, requires_grad=True)
    out = model(x)
    assert out.shape == (1, 2)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    "grn_cls,shape,to_last,to_first",
    [
        (GRN1d, (2, 8, 16), (0, 2, 1), (0, 2, 1)),
        (GRN2d, (2, 8, 6, 7), (0, 2, 3, 1), (0, 3, 1, 2)),
        (GRN3d, (2, 8, 4, 5, 6), (0, 2, 3, 4, 1), (0, 4, 1, 2, 3)),
    ],
)
def test_grn_channels_last_matches_channels_first_and_state_dict(
    grn_cls, shape, to_last, to_first
):
    g_first = grn_cls(8, channels_last=False)
    g_last = grn_cls(8, channels_last=True)
    with torch.no_grad():
        g_first.gamma.normal_(0, 0.5)
        g_first.beta.normal_(0, 0.5)
    g_last.load_state_dict(g_first.state_dict())
    x = torch.randn(*shape)
    y_first = g_first(x)
    y_last = g_last(x.permute(*to_last)).permute(*to_first)
    torch.testing.assert_close(y_first, y_last, atol=1e-6, rtol=1e-6)


def test_unireplknet_1d_explicit_kernels_and_3d_warning():
    explicit = build_model(
        "unireplknet_tiny",
        in_shape=(64,),
        out_size=2,
        depths=[1, 1, 1, 1],
        dims=[8, 8, 8, 8],
        kernel_sizes=[3, 3, 3, 3],
    )
    assert explicit.kernel_sizes == [3, 3, 3, 3]
    default_1d = build_model(
        "unireplknet_tiny",
        in_shape=(64,),
        out_size=2,
        depths=[1, 1, 1, 1],
        dims=[8, 8, 8, 8],
    )
    assert default_1d.kernel_sizes == [61, 57, 33, 25]

    with pytest.warns(UserWarning, match="3D UniRepLKNet"):
        build_model(
            "unireplknet_tiny",
            in_shape=(32, 32, 32),
            out_size=2,
            depths=[1, 1, 1, 1],
            dims=[4, 4, 4, 4],
        )


def test_maxvit_warning_and_efficientvit_m1_target_size():
    import warnings

    with pytest.warns(UserWarning, match="quadratically"):
        mv = build_model(
            "maxvit_tiny", in_shape=(256, 256), out_size=2, pretrained=False
        )
    assert mv._target_size == (448, 448)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev_native = build_model(
            "efficientvit_m1", in_shape=(224, 224), out_size=2, pretrained=False
        )
    assert ev_native._target_size == (224, 224)
    assert not any("interpolated" in str(w.message) for w in caught)

    with pytest.warns(UserWarning, match="interpolated"):
        ev_small = build_model(
            "efficientvit_m1", in_shape=(128, 128), out_size=2, pretrained=False
        )
    assert ev_small._target_size == (224, 224)


def test_models_support_meta_device_instantiation():
    with torch.device("meta"):
        for name, shape in [
            ("convnext_tiny", (32, 32)),
            ("convnext_v2_tiny", (32, 32)),
            ("unireplknet_tiny", (32, 32)),
            ("mamba_1d", (64,)),
            ("s4d_small", (64,)),
        ]:
            model = build_model(name, in_shape=shape, out_size=2)
            assert next(model.parameters()).device.type == "meta"


def test_adapt_input_channels_multichannel_symmetry_and_moduledict():
    from wavedl.models._pretrained_utils import adapt_first_conv_for_single_channel

    conv3 = nn.Conv2d(3, 6, kernel_size=3, padding=1)
    x1 = torch.randn(2, 1, 8, 8)
    expected = conv3(x1.repeat(1, 3, 1, 1))
    for new_c in (1, 2, 4, 5):
        adapted = adapt_input_channels(conv3, new_in_channels=new_c, pretrained=True)
        torch.testing.assert_close(
            adapted(x1.repeat(1, new_c, 1, 1)), expected, atol=1e-5, rtol=1e-5
        )

    container = nn.ModuleDict({"0": nn.Conv2d(3, 4, kernel_size=3, padding=1)})
    adapt_first_conv_for_single_channel(container, "0", pretrained=True)
    assert container["0"].in_channels == 1


def test_generator_in_shape_numpy_ints_and_vit_inf_mlp_ratio():
    import numpy as np

    cnn = build_model(
        "cnn",
        in_shape=(s for s in (32, 32)),
        out_size=np.int64(2),
        base_channels=np.int64(8),
    )
    assert cnn.in_shape == (32, 32)
    tcn = build_model(
        "tcn_small",
        in_shape=(64,),
        out_size=2,
        num_channels=(c for c in (16, 32)),
    )
    assert tcn.num_channels == [16, 32]
    with pytest.raises(ValueError, match="mlp_ratio"):
        build_model("vit_tiny", in_shape=(32, 32), out_size=2, mlp_ratio=float("inf"))


def test_s4d_v2_onnx_export_opset17_and_ort_parity(tmp_path):
    """S4D v2 ZOH kernel must export cleanly to ONNX opset 17 and match PyTorch."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from wavedl.test import export_to_onnx

    torch.manual_seed(0)
    model = build_model(
        "s4d_small", in_shape=(64,), out_size=3, n_layers=2, d_model=16, d_state=8
    ).eval()
    sample = torch.randn(2, 1, 64)
    onnx_path = tmp_path / "s4d_v2.onnx"

    assert export_to_onnx(
        model=model,
        sample_input=sample[:1],
        output_path=str(onnx_path),
        model_name="s4d_small",
        opset_version=17,
        validate=True,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": sample.numpy()})[0]
    with torch.no_grad():
        torch_out = model(sample).numpy()
    torch.testing.assert_close(
        torch.from_numpy(ort_out),
        torch.from_numpy(torch_out),
        atol=1e-4,
        rtol=1e-4,
    )


def test_singleton_safe_bn_track_running_stats_false_does_not_force_eval_stats():
    from wavedl.models._pretrained_utils import SingletonSafeBatchNorm2d

    bn = SingletonSafeBatchNorm2d(4, track_running_stats=False).train()
    # Non-singleton works normally; singleton falls through to PyTorch's normal check
    # instead of raising "running_mean must be defined in evaluation mode".
    assert torch.isfinite(bn(torch.randn(1, 4, 2, 2))).all()
    with pytest.raises(ValueError, match="Expected more than 1 value per channel"):
        bn(torch.randn(1, 4, 1, 1))


def test_s4d_legacy_v1_resume_preserves_parameter_identity_and_ddp_warning(monkeypatch):
    """Legacy v1 S4D resume must resize log_dt in-place so optimizers stay bound."""
    from wavedl.models.s4d import S4DSmall

    torch.manual_seed(0)
    model = S4DSmall(in_shape=(64,), out_size=3, d_model=16, n_layers=2, d_state=8)
    optimizer = torch.optim.AdamW(model.get_optimizer_groups(1e-2))
    orig_ids = [id(layer.kernel.log_dt) for layer in model.layers]
    v2_sd = {k: v.clone() for k, v in model.state_dict().items()}

    legacy_v1_sd = {}
    for k, v in v2_sd.items():
        if k.endswith("s4d_version"):
            continue
        if k.endswith("log_dt"):
            legacy_v1_sd[k] = v.expand(model.d_model, model.d_state).clone()
        else:
            legacy_v1_sd[k] = v.clone()

    model.load_state_dict(legacy_v1_sd, strict=True)
    assert [id(layer.kernel.log_dt) for layer in model.layers] == orig_ids
    for layer in model.layers:
        assert layer.kernel._legacy_v1 is True
        assert int(layer.kernel.s4d_version.item()) == 1
        assert layer.kernel.log_dt.shape == (model.d_model, model.d_state)

    before = [layer.kernel.log_dt.detach().clone() for layer in model.layers]
    for _ in range(2):
        out = model(torch.randn(2, 1, 64))
        out.square().mean().backward()
        assert all(layer.kernel.log_dt.grad is not None for layer in model.layers)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert all(layer.kernel.log_dt.grad is None for layer in model.layers)

    for prev, layer in zip(before, model.layers):
        assert not torch.equal(layer.kernel.log_dt.detach(), prev)

    # Reloading a v2 state_dict restores (d_model, 1) while still keeping identity
    model.load_state_dict(v2_sd, strict=True)
    assert [id(layer.kernel.log_dt) for layer in model.layers] == orig_ids
    for layer in model.layers:
        assert layer.kernel._legacy_v1 is False
        assert int(layer.kernel.s4d_version.item()) == 2
        assert layer.kernel.log_dt.shape == (model.d_model, 1)

    # Under initialized distributed training, legacy v1 shape change must warn clearly
    ddp_model = S4DSmall(in_shape=(64,), out_size=3, d_model=16, n_layers=2, d_state=8)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    with pytest.warns(UserWarning, match="DDP"):
        ddp_model.load_state_dict(legacy_v1_sd, strict=True)


def test_s4d_partial_load_keeps_v2_and_does_not_mutate_state_dict():
    """strict=False partial loads must not downgrade v2 or mutate caller state_dict."""
    from types import MappingProxyType

    from wavedl.models.s4d import S4DKernel, S4DSmall

    model = S4DSmall(in_shape=(64,), out_size=3, d_model=16, n_layers=2, d_state=8)
    model.load_state_dict({"head.4.bias": torch.zeros(3)}, strict=False)
    for layer in model.layers:
        assert layer.kernel._legacy_v1 is False
        assert int(layer.kernel.s4d_version.item()) == 2
        assert layer.kernel.log_dt.shape == (model.d_model, 1)

    kern = S4DKernel(d_model=8, d_state=4)
    raw_legacy = {
        k: (v.expand(8, 4).clone() if k == "log_dt" else v.clone())
        for k, v in kern.state_dict().items()
        if k != "s4d_version"
    }
    readonly_sd = MappingProxyType(raw_legacy)
    missing: list[str] = []
    unexpected: list[str] = []
    errors: list[str] = []
    kern._load_from_state_dict(readonly_sd, "", {}, True, missing, unexpected, errors)
    assert missing == []
    assert unexpected == []
    assert errors == []
    assert "s4d_version" not in raw_legacy
    assert kern._legacy_v1 is True
    assert int(kern.s4d_version.item()) == 1
    assert kern.log_dt.shape == (8, 4)


def test_s4d_failed_load_state_dict_rolls_back_log_dt_resize():
    """Failed v2<->v1 load_state_dict() must leave log_dt shape/values and flags intact."""
    from wavedl.models.s4d import S4DKernel

    torch.manual_seed(0)
    kern = S4DKernel(d_model=8, d_state=4)
    orig_id = id(kern.log_dt)
    orig_log_dt = kern.log_dt.detach().clone()
    orig_grad = torch.ones_like(kern.log_dt)
    kern.log_dt.grad = orig_grad.clone()
    v2_sd = {k: v.clone() for k, v in kern.state_dict().items()}

    # 1. Failed v2 <- inferred legacy v1 (mismatched C_real shape) rolls back log_dt
    bad_inferred_v1 = {
        k: (v.expand(8, 4).clone() if k == "log_dt" else v.clone())
        for k, v in v2_sd.items()
        if k != "s4d_version"
    }
    bad_inferred_v1["C_real"] = torch.zeros(8, 99)
    with pytest.raises(RuntimeError, match="size mismatch"):
        kern.load_state_dict(bad_inferred_v1, strict=True)
    assert id(kern.log_dt) == orig_id
    assert kern.log_dt.shape == (8, 1)
    assert torch.equal(kern.log_dt.detach(), orig_log_dt)
    assert kern.log_dt.grad is not None and torch.equal(kern.log_dt.grad, orig_grad)
    assert kern._legacy_v1 is False
    assert int(kern.s4d_version.item()) == 2

    # 2. Failed v2 <- explicit legacy v1 (s4d_version=1, mismatched C_real) also rolls back
    bad_explicit_v1 = dict(bad_inferred_v1)
    bad_explicit_v1["s4d_version"] = torch.tensor(1, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="size mismatch"):
        kern.load_state_dict(bad_explicit_v1, strict=True)
    assert id(kern.log_dt) == orig_id
    assert kern.log_dt.shape == (8, 1)
    assert torch.equal(kern.log_dt.detach(), orig_log_dt)
    assert kern._legacy_v1 is False
    assert int(kern.s4d_version.item()) == 2

    # 3. Failed v1 <- v2 reload rolls back to legacy v1 state cleanly
    good_v1 = {
        k: (v.expand(8, 4).clone() if k == "log_dt" else v.clone())
        for k, v in v2_sd.items()
        if k != "s4d_version"
    }
    kern.load_state_dict(good_v1, strict=True)
    orig_v1_log_dt = kern.log_dt.detach().clone()
    bad_v2 = {k: v.clone() for k, v in v2_sd.items()}
    bad_v2["C_real"] = torch.zeros(8, 99)
    with pytest.raises(RuntimeError, match="size mismatch"):
        kern.load_state_dict(bad_v2, strict=True)
    assert id(kern.log_dt) == orig_id
    assert kern.log_dt.shape == (8, 4)
    assert torch.equal(kern.log_dt.detach(), orig_v1_log_dt)
    assert kern._legacy_v1 is True
    assert int(kern.s4d_version.item()) == 1


@pytest.mark.parametrize(
    "model_name", ["fastvit_t8", "fastvit_t12", "fastvit_s12", "fastvit_sa12"]
)
def test_fastvit_pickle_roundtrip_pre_and_post_reparameterize(model_name):
    """All FastViT variants must pickle cleanly before and after reparameterize()."""
    import pickle

    model = build_model(model_name, in_shape=(64, 64), out_size=2, pretrained=False)
    model.eval()
    x = torch.randn(1, 1, 64, 64)

    with torch.no_grad():
        expected_pre = model(x)
    restored_pre = pickle.loads(pickle.dumps(model)).eval()
    with torch.no_grad():
        actual_pre = restored_pre(x)
    torch.testing.assert_close(actual_pre, expected_pre, atol=0, rtol=0)

    model.reparameterize()
    with torch.no_grad():
        expected_post = model(x)
    restored_post = pickle.loads(pickle.dumps(model)).eval()
    with torch.no_grad():
        actual_post = restored_post(x)
    torch.testing.assert_close(actual_post, expected_post, atol=0, rtol=0)


def test_find_and_adapt_input_convs_scopes_adapt_all_to_stem():
    """adapt_all=True must adapt stem branches only, leaving deeper 3ch convs intact."""
    from wavedl.models._pretrained_utils import find_and_adapt_input_convs

    class ToyWithInternal3Ch(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, padding=1),
                nn.Conv2d(3, 8, kernel_size=1),
            )
            self.mid = nn.Conv2d(3, 8, kernel_size=1)
            self.stage = nn.Sequential(nn.Conv2d(3, 8, kernel_size=1))

    toy = ToyWithInternal3Ch()
    adapted = find_and_adapt_input_convs(toy, pretrained=True, adapt_all=True)
    assert adapted == 2
    assert toy.stem[0].in_channels == 1
    assert toy.stem[1].in_channels == 1
    assert toy.mid.in_channels == 3
    assert toy.stage[0].in_channels == 3

    class FlatToy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.mid = nn.Conv2d(3, 8, kernel_size=1)

    flat = FlatToy()
    assert find_and_adapt_input_convs(flat, pretrained=True, adapt_all=True) == 1
    assert flat.conv1.in_channels == 1
    assert flat.mid.in_channels == 3


@pytest.mark.parametrize(
    "model_name",
    ["efficientvit_m1", "efficientvit_b1", "efficientvit_b2", "efficientvit_l2"],
)
def test_efficientvit_meta_device_instantiation_matches_cpu_width(model_name):
    """EfficientViT variants must instantiate on meta device with exact head width."""
    cpu_model = build_model(
        model_name, in_shape=(224, 224), out_size=3, pretrained=False
    )
    with torch.device("meta"):
        meta_model = build_model(
            model_name, in_shape=(224, 224), out_size=3, pretrained=False
        )
    assert next(meta_model.parameters()).device.type == "meta"
    assert meta_model.head[1].in_features == cpu_model.head[1].in_features


def test_dropout_validators_accept_numpy_float32_and_reject_bools():
    """Dropout / drop-path validators accept numbers.Real (e.g. np.float32) but not bools."""
    import numpy as np

    from wavedl.models.base import validate_drop_path_rate, validate_dropout_rate

    for val in (np.float32(0.1), np.float64(0.1), np.int64(0)):
        out = validate_dropout_rate(val)
        assert isinstance(out, float)
        assert out == pytest.approx(float(val))
        out_dp = validate_drop_path_rate(val)
        assert isinstance(out_dp, float)
        assert out_dp == pytest.approx(float(val))

    assert validate_drop_path_rate(np.float32(1.0)) == pytest.approx(1.0)
    for bad in (True, False, np.bool_(True), np.float32("nan"), np.float32("inf")):
        with pytest.raises(ValueError):
            validate_dropout_rate(bad)
        with pytest.raises(ValueError):
            validate_drop_path_rate(bad)
