"""Ideogram 4's rope frequencies under autocast (harness/compat/ideogram4.py): during a run they're
computed as without autocast, where bf16 would round image positions (from 65536) together."""

import sys
import types

import torch

from zentrainer.harness import compat


def _freqs(positions, device=None):  # what ComfyUI's precompute_freqs_cis does: a matmul autocast runs in bf16
    inv_freq = 1.0 / (10000 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    return inv_freq[:, None] @ positions.float()[None, :]


def test_rope_frequencies_skip_autocast_during_runs(monkeypatch):
    model = types.ModuleType("comfy.ldm.ideogram4.model")
    model.precompute_freqs_cis = _freqs
    for name in ("comfy", "comfy.ldm", "comfy.ldm.ideogram4"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "comfy.ldm.ideogram4.model", model)
    monkeypatch.setattr(compat, "_applied", set())
    from zentrainer.harness.compat import ideogram4

    ideogram4.apply()
    positions = 65536 + torch.arange(64)
    exact = _freqs(positions)

    def under_autocast():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return model.precompute_freqs_cis(positions, device="cpu").float()

    monkeypatch.setattr(compat, "in_run", True)
    assert torch.equal(under_autocast(), exact)
    monkeypatch.setattr(compat, "in_run", False)  # outside a run: ComfyUI's computation, autocast and all
    assert not torch.allclose(under_autocast(), exact)
