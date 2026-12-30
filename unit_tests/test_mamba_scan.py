"""
Unit Tests for the Mamba Selective Scan
=======================================

Verifies that the parallel (single-chunk) and chunked closed-form scans match a
naive sequential implementation of the SSM recurrence

    h_t = A_bar_t · h_{t-1} + BX_t,   y_t = (C_t · h_t) + D · x_t

This guards against off-by-one errors in the prefix-product reconstruction.

Author: Ductho Le (ductho.le@outlook.com)
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

mamba = pytest.importorskip("wavedl.models.mamba")
SelectiveSSM = mamba.SelectiveSSM


def _sequential_reference(x, delta, A, B, C, D):
    """Ground-truth sequential SSM scan (the operator the parallel scan emulates)."""
    A_bar = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, d_inner, d_state)
    BX = delta.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)
    bsz, length, d_inner, d_state = A_bar.shape
    h = torch.zeros(bsz, d_inner, d_state, dtype=x.dtype)
    ys = []
    for t in range(length):
        h = A_bar[:, t] * h + BX[:, t]
        y_t = (C[:, t].unsqueeze(1) * h).sum(-1) + D * x[:, t]
        ys.append(y_t)
    return torch.stack(ys, dim=1)


def _make_inputs(length, d_inner=4, d_state=3, bsz=2, seed=0):
    """Well-conditioned random inputs.

    A and delta are kept mild so the discretized A_bar = exp(delta·A) stays near
    1 and the cumulative product does not underflow. This isolates *correctness*
    of the closed-form scan from the (separate, pre-existing) numerical
    sensitivity of the parallel formulation for tiny A_bar over long sequences.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(bsz, length, d_inner, generator=g)
    delta = F.softplus(torch.randn(bsz, length, d_inner, generator=g) * 0.3)  # ~O(0.5)
    A = -(torch.rand(d_state, generator=g) * 0.25 + 0.05)  # in [-0.30, -0.05]
    B = torch.randn(bsz, length, d_state, generator=g)
    C = torch.randn(bsz, length, d_state, generator=g)
    D = torch.randn(d_inner, generator=g)
    return x, delta, A, B, C, D


class TestMambaSelectiveScan:
    """The closed-form scans must reproduce the true SSM recurrence."""

    def test_single_scan_matches_sequential(self):
        ssm = SelectiveSSM(d_model=2, d_state=3, chunk_size=4)  # d_inner = 4
        inputs = _make_inputs(length=6)
        with torch.no_grad():
            y = ssm._selective_scan_single(*inputs)
        y_ref = _sequential_reference(*inputs)
        max_diff = (y - y_ref).abs().max().item()
        assert torch.allclose(y, y_ref, atol=1e-5), f"max abs diff {max_diff:.2e}"

    def test_chunked_scan_matches_sequential(self):
        ssm = SelectiveSSM(d_model=2, d_state=3, chunk_size=4)
        inputs = _make_inputs(length=10)  # spans multiple chunks (> chunk_size)
        with torch.no_grad():
            y = ssm._chunked_selective_scan(*inputs)
        y_ref = _sequential_reference(*inputs)
        max_diff = (y - y_ref).abs().max().item()
        assert torch.allclose(y, y_ref, atol=1e-5), f"max abs diff {max_diff:.2e}"

    def test_single_and_chunked_agree(self):
        ssm = SelectiveSSM(d_model=2, d_state=3, chunk_size=4)
        inputs = _make_inputs(length=9)
        with torch.no_grad():
            y_single = ssm._selective_scan_single(*inputs)
            y_chunked = ssm._chunked_selective_scan(*inputs)
        assert torch.allclose(y_single, y_chunked, atol=1e-5)

    def test_mamba_chunked_vs_single_consistency(self):
        """Mamba1D forward and backward must agree between single and chunked scan paths."""
        from wavedl.models import build_model, validate_model_kwargs

        # chunk_size must be exposed via get_default_config / validate_model_kwargs
        for model_name in ("mamba_1d", "vim_tiny", "vim_small", "vim_base"):
            assert validate_model_kwargs(model_name, {"chunk_size": 64}) == {
                "chunk_size": 64
            }

        seq_len = 96
        m_single = build_model(
            "mamba_1d",
            in_shape=(seq_len,),
            out_size=3,
            d_model=16,
            n_layers=2,
            chunk_size=128,  # L <= chunk_size -> direct single scan
            dropout_rate=0.0,
        )
        m_chunked = build_model(
            "mamba_1d",
            in_shape=(seq_len,),
            out_size=3,
            d_model=16,
            n_layers=2,
            chunk_size=32,  # L > chunk_size -> chunked scan
            dropout_rate=0.0,
        )
        m_chunked.load_state_dict(m_single.state_dict())

        torch.manual_seed(42)
        x1 = torch.randn(2, 1, seq_len, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y_single = m_single(x1)
        y_chunked = m_chunked(x2)
        torch.testing.assert_close(y_single, y_chunked, atol=1e-5, rtol=1e-5)

        y_single.sum().backward()
        y_chunked.sum().backward()
        torch.testing.assert_close(x1.grad, x2.grad, atol=1e-4, rtol=1e-4)

    def test_dt_proj_init_preserves_long_range_and_vim_border_gradients(self):
        """Log-uniform dt_proj init must avoid exponential gradient collapse."""
        torch.manual_seed(0)
        ssm = SelectiveSSM(d_model=64, d_state=16)
        dt_bias = F.softplus(ssm.dt_proj.bias.detach())
        assert dt_bias.min().item() >= 9e-4
        assert dt_bias.max().item() <= 0.11

        x_seq = torch.randn(1, 200, 64, requires_grad=True)
        y_seq = ssm(x_seq)
        y_seq[:, -1].sum().backward()
        g_start = x_seq.grad[0, 0].abs().mean().item()
        g_end = x_seq.grad[0, 199].abs().mean().item()
        assert g_start / (g_end + 1e-30) > 1e-10

        torch.manual_seed(0)
        vim = mamba.VimTiny(in_shape=(224, 224), out_size=3, n_layers=4, d_model=64)
        x_img = torch.randn(1, 1, 224, 224, requires_grad=True)
        vim(x_img).sum().backward()
        g_corner = x_img.grad[0, 0, :16, :16].abs().mean().item()
        g_center = x_img.grad[0, 0, 104:120, 104:120].abs().mean().item()
        assert g_corner / (g_center + 1e-30) > 1e-4

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    @pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
    def test_mamba_cuda_amp_chunked_forward_backward(self, amp_dtype):
        """Chunked Mamba scan with gradient checkpointing must stay finite under CUDA AMP."""
        torch.manual_seed(0)
        model = mamba.Mamba1D(
            in_shape=(320,),
            out_size=3,
            d_model=32,
            n_layers=2,
            chunk_size=64,
        ).cuda()
        x = torch.randn(2, 1, 320, device="cuda")
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(x)
            loss = out.square().mean()
        loss.backward()
        assert torch.isfinite(out).all()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.requires_grad
        )

    def test_vim_partial_load_and_readonly_state_dict(self):
        """ViM strict=False partial loads must keep v2 and not mutate state_dict."""
        from types import MappingProxyType

        assert not hasattr(mamba, "MAX_SAFE_SEQUENCE_LENGTH")

        vim = mamba.VimTiny(in_shape=(32, 32), out_size=3, d_model=16, n_layers=1)

        # Failed partial load (missing scan_version) must not downgrade ViM v2 -> v1
        with pytest.raises(RuntimeError, match="original WaveDL version"):
            vim.load_state_dict({"head.4.bias": torch.zeros(3)}, strict=False)
        assert vim._cls_at_midpoint is True
        assert int(vim.vim_version.item()) == 2

        # Succeeding partial load without vim_version/cls_token/pos_embed must keep v2
        partial_sd = {
            k: v.clone()
            for k, v in vim.state_dict().items()
            if k.endswith("scan_version")
        }
        partial_sd["head.4.bias"] = torch.zeros(3)
        vim.load_state_dict(partial_sd, strict=False)
        assert vim._cls_at_midpoint is True
        assert int(vim.vim_version.item()) == 2

        legacy_raw = {
            k: v.clone() for k, v in vim.state_dict().items() if k != "vim_version"
        }
        readonly_sd = MappingProxyType(legacy_raw)
        missing: list[str] = []
        unexpected: list[str] = []
        errors: list[str] = []
        vim._load_from_state_dict(
            readonly_sd, "", {}, True, missing, unexpected, errors
        )
        assert missing == []
        assert unexpected == []
        assert errors == []
        assert "vim_version" not in legacy_raw
        assert vim._cls_at_midpoint is False
        assert int(vim.vim_version.item()) == 1
