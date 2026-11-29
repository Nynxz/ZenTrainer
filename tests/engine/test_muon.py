"""Tests for the adapter-native Muon optimizer and cosine/linear lr_floor."""

from __future__ import annotations

import math

import pytest
import torch

from zentrainer.harness import optim as optim_mod
from zentrainer.harness.optim.muon import Muon, _ns5_2d
from zentrainer.spec import OptimSpec, TrainSpec


def test_muon_2d_polar_rms_and_zero_grad():
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.zeros(8, 8))
    w2 = torch.nn.Parameter(torch.randn(64, 16) * 0.05)
    bias = torch.nn.Parameter(torch.zeros(16))
    opt = Muon([w1, w2, bias], lr=1e-3, momentum=0.9, weight_decay=0.0)

    # Zero grad on w2 (like step 0 of LoKr when w1 == 0) must stay finite and leave w2 untouched
    w1.grad = torch.randn_like(w1)
    w2.grad = torch.zeros_like(w2)
    bias.grad = torch.randn_like(bias)
    w2_before = w2.detach().clone()
    opt.step()
    assert torch.equal(w2, w2_before)
    assert torch.isfinite(w1).all() and torch.isfinite(bias).all()

    # After a real step on w2, update delta / lr should have near-unit RMS and compressed NS-5 spectrum
    w2.grad = torch.randn_like(w2)
    opt.step()
    delta = (w2_before - w2.detach()) / 1e-3
    rms = float(delta.pow(2).mean().sqrt())
    assert 0.80 <= rms <= 1.20
    svals = torch.linalg.svdvals(delta / math.sqrt(max(w2.shape)))
    assert float(svals.min()) >= 0.55 and float(svals.max()) <= 1.35

    # Zero-norm rectangular input to _ns5_2d preserves original (tall) shape
    tall_zero = torch.zeros(32, 8)
    assert _ns5_2d(tall_zero).shape == (32, 8)

    # State dict round-trip
    sd = opt.state_dict()
    opt2 = Muon([torch.nn.Parameter(torch.zeros_like(w1)),
                 torch.nn.Parameter(torch.zeros_like(w2)),
                 torch.nn.Parameter(torch.zeros_like(bias))], lr=1e-3)
    opt2.load_state_dict(sd)


def test_muon_oft_blocks_stay_skew_symmetric():
    torch.manual_seed(1)
    blocks = torch.nn.Parameter(torch.zeros(4, 16, 16))
    opt = Muon([blocks], lr=1e-3, momentum=0.9, weight_decay=0.01)
    for _ in range(3):
        blocks.grad = torch.randn_like(blocks)
        opt.step()
        assert torch.allclose(blocks, -blocks.transpose(1, 2), atol=1e-6)
        assert blocks.norm() > 0


def _reference_muon_step(params, state, lr: float, beta: float, wd: float) -> None:
    """Independent scalar pre-PR Muon reference step (preserving exact dtype rounding boundaries)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    with torch.no_grad():
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            g = p.grad.data.float()
            if float(g.norm()) < 1e-12:
                continue
            is_oft = p.ndim == 3 and p.shape[1] == p.shape[2] and p.shape[1] >= 2
            if is_oft:
                g = 0.5 * (g - g.transpose(1, 2))
            buf = state.get(i)
            if buf is None:
                buf = torch.zeros_like(g)
                state[i] = buf
            buf.mul_(beta).add_(g)
            nesterov = g.add(buf, alpha=beta)
            if is_oft:
                x = 0.5 * (nesterov - nesterov.transpose(1, 2))
                nrm = x.flatten(1).norm(dim=1).view(-1, 1, 1)
                x = torch.where(nrm > 1e-12, x / (nrm + 1e-7), torch.zeros_like(x))
                for _ in range(5):
                    aa = x @ x.transpose(1, 2)
                    x = a * x + (b * aa + c * (aa @ aa)) @ x
                u = 0.5 * (x - x.transpose(1, 2)) * math.sqrt(p.shape[1])
            elif nesterov.ndim == 2 and min(nesterov.shape) >= 2:
                x = nesterov.T if nesterov.shape[0] > nesterov.shape[1] else nesterov
                nrm = float(x.norm())
                if nrm < 1e-12:
                    u = torch.zeros_like(nesterov)
                else:
                    x = x / (nrm + 1e-7)
                    for _ in range(5):
                        aa = x @ x.T
                        x = a * x + (b * aa + c * (aa @ aa)) @ x
                    u = (x.T if nesterov.shape[0] > nesterov.shape[1] else x) * math.sqrt(max(nesterov.shape))
            else:
                u = nesterov / nesterov.pow(2).mean().sqrt().clamp_min(1e-8)
            if wd > 0.0:
                p.data.mul_(1.0 - lr * wd)
            p.data.add_(u.to(p.dtype), alpha=-lr)
            if is_oft:
                p.data.copy_(0.5 * (p.data - p.data.transpose(1, 2)))


def test_muon_batched_matches_reference_serial_step():
    """Shape-batched sync-free step must reproduce exact serial Newton-Schulz math (params + buf)
    across mixed 2D (tall, wide, square), 3D OFT, 1D, bf16 rounding boundaries, and zero-grad params."""
    torch.manual_seed(42)
    specs = [
        ((16, 64), torch.float32),
        ((16, 64), torch.float32),
        ((64, 16), torch.bfloat16),
        ((64, 16), torch.bfloat16),
        ((8, 8), torch.float32),
        ((8, 8), torch.float32),
        ((4, 8, 8), torch.float32),
        ((4, 8, 8), torch.bfloat16),
        ((16,), torch.float32),
        ((1,), torch.bfloat16),
    ]
    params_batch = [torch.nn.Parameter((torch.randn(s) * 0.05).to(dt)) for s, dt in specs]
    with torch.no_grad():
        for p in params_batch:
            if p.ndim == 3:
                p.copy_(0.5 * (p - p.transpose(1, 2)))
        params_batch[-1].fill_(1.0)  # exact bf16 rounding boundary case ([1.0], grad [1.0], lr=0.00195)
    params_ref = [torch.nn.Parameter(p.detach().clone()) for p in params_batch]

    lr, beta, wd = 0.00195, 0.92, 0.01
    opt_batch = Muon(params_batch, lr=lr, momentum=beta, weight_decay=wd)
    ref_state: dict[int, torch.Tensor] = {}

    for step in range(4):
        for i, (pb, pr) in enumerate(zip(params_batch, params_ref)):
            if step == 1 and i in (0, 6, 8):
                g = torch.zeros_like(pb)
            elif i == len(params_batch) - 1:
                g = torch.ones_like(pb)
            else:
                g = torch.randn_like(pb)
            pb.grad = g.clone()
            pr.grad = g.clone()
        opt_batch.step()
        _reference_muon_step(params_ref, ref_state, lr, beta, wd)

        for i, (pb, pr) in enumerate(zip(params_batch, params_ref)):
            atol = 1e-6 if pb.dtype == torch.float32 else 0.0
            rtol = 1e-5 if pb.dtype == torch.float32 else 0.0
            torch.testing.assert_close(pb.detach(), pr.detach(), atol=atol, rtol=rtol)
            if i in ref_state:
                torch.testing.assert_close(opt_batch.state[pb]["buf"], ref_state[i], atol=1e-6, rtol=1e-5)


def test_optim_build_muon_and_schedule_lr_floor():
    p = torch.nn.Parameter(torch.randn(16, 8))
    spec = OptimSpec(optimizer="Muon", learning_rate=3e-4, lr_scheduler="cosine", warmup_steps=10, steps=100, lr_floor=0.2)
    opt, _sched = optim_mod.build([p], spec)
    assert isinstance(opt, Muon)
    fn = optim_mod._schedule(spec)
    assert math.isclose(fn(0), 0.1, rel_tol=1e-6)
    assert math.isclose(fn(9), 1.0, rel_tol=1e-6)
    assert math.isclose(fn(100), 0.2, rel_tol=1e-6)
    # Default lr_floor=0 reproduces exact decay to 0
    fn0 = optim_mod._schedule(OptimSpec(lr_scheduler="cosine", warmup_steps=0, steps=100, lr_floor=0.0))
    assert math.isclose(fn0(100), 0.0, abs_tol=1e-7)
    fn_lin = optim_mod._schedule(OptimSpec(lr_scheduler="linear", warmup_steps=0, steps=100, lr_floor=0.15))
    assert math.isclose(fn_lin(100), 0.15, rel_tol=1e-6)
    # Constant schedule ignores lr_floor
    fn_const = optim_mod._schedule(OptimSpec(lr_scheduler="constant", warmup_steps=0, steps=100, lr_floor=0.2))
    assert math.isclose(fn_const(100), 1.0, rel_tol=1e-6)


def test_spec_accepts_muon_and_lr_floor():
    base = {"model": {"kind": "checkpoint", "ckpt_name": "m.safetensors"}, "dataset": {"folder": "cats"}}
    spec = TrainSpec.from_dict({**base, "optim": {"optimizer": "Muon", "lr_scheduler": "cosine", "lr_floor": 0.15}})
    assert spec.optim.optimizer == "Muon"
    assert spec.optim.lr_floor == 0.15
    with pytest.raises(ValueError):
        TrainSpec.from_dict({**base, "optim": {"optimizer": "Muon", "lr_floor": 1.5}})
