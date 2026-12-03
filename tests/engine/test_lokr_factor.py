"""Decomposed LoKr (network.lokr_factor): LyCORIS-style low-rank W2 with stock ComfyUI parity."""

import sys
from pathlib import Path

import pytest
import torch

from zentrainer.harness.kernels import int8_backward as ib
from zentrainer.harness.network import _create_lokr
from zentrainer.spec import TrainSpec

COMFY = Path(__file__).resolve().parents[2] / "comfyui"
if COMFY.is_dir() and str(COMFY) not in sys.path:
    sys.path.insert(0, str(COMFY))


def _need_comfy():
    pytest.importorskip("comfy.weight_adapter.lokr")


def test_decomposed_lokr_shapes_zero_init_and_grad_flow():
    _need_comfy()
    w = torch.randn(512, 512)
    mod = _create_lokr(w, rank=16, alpha=16.0, factor=8)

    assert mod.w1_rebuild is False and mod.w2_rebuild is True
    assert tuple(mod.lokr_w1.shape) == (8, 8)
    assert tuple(mod.lokr_w2_a.shape) == (64, 16)
    assert tuple(mod.lokr_w2_b.shape) == (16, 64)
    assert float(mod.alpha) == 16.0 and mod.rankb == 16

    # Step 0: exact zero delta (preserves base model output)
    torch.testing.assert_close(mod(w), w)

    # Step 1: non-zero gradient reaches w2_a immediately; after updating w2_a, all 3 tensors get grads
    x = torch.randn(2, 512)
    target = torch.randn(2, 512)
    y = mod.h(x, torch.zeros_like(x))
    (y - target).pow(2).sum().backward()
    assert mod.lokr_w2_a.grad is not None and mod.lokr_w2_a.grad.abs().max() > 0

    with torch.no_grad():
        mod.lokr_w2_a.add_(0.05 * torch.randn_like(mod.lokr_w2_a))
    mod.zero_grad()
    (mod.h(x, torch.zeros_like(x)) - target).pow(2).sum().backward()
    assert mod.lokr_w1.grad.abs().max() > 0
    assert mod.lokr_w2_a.grad.abs().max() > 0
    assert mod.lokr_w2_b.grad.abs().max() > 0


def test_decomposed_lokr_roundtrips_through_comfy_loraloader():
    _need_comfy()
    from comfy.weight_adapter.lokr import LoKrAdapter

    torch.manual_seed(0)
    w = torch.randn(256, 512)
    mod = _create_lokr(w, rank=8, alpha=12.0, factor=8)
    with torch.no_grad():
        mod.lokr_w2_a.normal_(std=0.1)

    sd = {f"layer.{k}": v.detach().clone() for k, v in mod.state_dict().items()}
    assert {"layer.lokr_w1", "layer.lokr_w2_a", "layer.lokr_w2_b", "layer.alpha"} == set(sd)

    loaded = LoKrAdapter.load("layer", sd, float(sd["layer.alpha"]), None)
    assert loaded is not None
    w_comfy = loaded.calculate_weight(w.clone(), "layer.weight", 1.0, 1.0, None, lambda t: t)
    w_train = mod(w.clone())
    torch.testing.assert_close(w_comfy, w_train, atol=1e-5, rtol=1e-5)

    # Verify bypass h(x) matches weight-wrapped (mod(w) - w) @ x.T
    x = torch.randn(3, 512)
    h_out = mod.h(x, torch.zeros(3, 256))
    ref = torch.nn.functional.linear(x, w_train - w)
    torch.testing.assert_close(h_out, ref, atol=1e-5, rtol=1e-5)


def test_lokr_factor_zero_keeps_full_matrix_and_small_layers_fallback():
    _need_comfy()
    w = torch.randn(256, 256)
    legacy = _create_lokr(w, rank=8, alpha=8.0, factor=0)
    assert legacy.w2_rebuild is False
    assert tuple(legacy.lokr_w1.shape) == (8, 8)
    assert tuple(legacy.lokr_w2.shape) == (32, 32)

    # When rank >= min(out_k, in_n), falls back cleanly to full-matrix W2 at factor
    small = _create_lokr(torch.randn(128, 128), rank=32, alpha=32.0, factor=8)
    assert small.w2_rebuild is False
    assert tuple(small.lokr_w1.shape) == (8, 8)
    assert tuple(small.lokr_w2.shape) == (16, 16)

    # Conv weights fall back cleanly to full-matrix W2 at factor
    conv_w = torch.randn(64, 64, 3, 3)
    conv = _create_lokr(conv_w, rank=4, alpha=4.0, factor=4)
    assert conv.w2_rebuild is False


def test_lokr_beside_accepts_decomposed_lokr_and_matches_unfused_grads():
    _need_comfy()
    import comfy.ops

    w = torch.randn(256, 256)
    mod = _create_lokr(w, rank=8, alpha=12.0, factor=8)
    with torch.no_grad():
        mod.lokr_w2_a.normal_(std=0.1)
    assert ib._is_plain_lokr(mod) is True

    # Test _LoKrInt8 forward+backward parity with unfused LokrDiff.h on a ComfyUI Linear layer
    layer = comfy.ops.disable_weight_init.Linear(256, 256, bias=False)
    layer.weight = torch.nn.Parameter(torch.randn(256, 256), requires_grad=False)
    x1 = torch.randn(4, 256, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    # Reference unfused
    ref_mod = _create_lokr(w, rank=8, alpha=12.0, factor=8)
    ref_mod.load_state_dict(mod.state_dict())
    y_ref = layer(x1) + ref_mod.h(x1, torch.zeros(4, 256))
    y_ref.pow(2).sum().backward()

    # _LoKrInt8 path with rebuilt w2
    w2 = (mod.lokr_w2_a @ mod.lokr_w2_b) * (float(mod.alpha) / mod.rankb)
    y_fused = ib._LoKrInt8.apply(x2, mod.lokr_w1, w2, 1.0, layer, layer.forward, ())
    y_fused.pow(2).sum().backward()

    torch.testing.assert_close(y_fused, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mod.lokr_w1.grad, ref_mod.lokr_w1.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mod.lokr_w2_a.grad, ref_mod.lokr_w2_a.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mod.lokr_w2_b.grad, ref_mod.lokr_w2_b.grad, atol=1e-4, rtol=1e-4)


def test_spec_lokr_factor_default_and_validation():
    s = TrainSpec()
    assert s.network.lokr_factor == 0
    s2 = TrainSpec.from_dict({
        "model": {"kind": "checkpoint", "ckpt_name": "sdxl.safetensors"},
        "dataset": {"folder": "cats"},
        "network": {"algorithm": "LoKr", "lokr_factor": 8, "rank": 16, "alpha": 16},
    })
    assert s2.network.lokr_factor == 8 and s2.network.rank == 16
