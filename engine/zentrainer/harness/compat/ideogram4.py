"""Ideogram 4 and 4.6 (comfy/ldm/ideogram4/model.py):
- Rope frequencies: `precompute_freqs_cis` multiplies the inverse frequencies by the token
  positions in a matmul, and autocast runs that matmul in bf16. Image positions start at 65536
  (IMAGE_POSITION_OFFSET), where bf16 numbers are 256 apart, so every image token gets nearly the
  same rotation: under ZenTrainer's training autocast the prediction at σ 0.9 kept a cosine of
  0.33 to ComfyUI's own. Ideogram's trainer turns autocast off for this model for the same reason.
  The frequencies are computed with autocast off, for a whole ZenTrainer run (compat.in_run), as
  samples render under autocast too; without autocast it's ComfyUI's computation unchanged.
"""

from __future__ import annotations

import logging

import torch

from .. import compat


def apply() -> None:
    if "ideogram4" in compat._applied:
        return
    try:
        import comfy.ldm.ideogram4.model as ideogram4
    except ModuleNotFoundError as e:  # an older ComfyUI without Ideogram 4; anything else is raised
        if e.name not in ("comfy.ldm.ideogram4", "comfy.ldm.ideogram4.model"):
            raise
        return

    sampling_freqs = getattr(ideogram4, "precompute_freqs_cis", None)
    if sampling_freqs is None:
        return

    def precompute_freqs_cis(*args, device=None, **kwargs):
        if not compat.in_run:
            return sampling_freqs(*args, device=device, **kwargs)
        with torch.autocast(torch.device(device or "cpu").type, enabled=False):
            return sampling_freqs(*args, device=device, **kwargs)

    ideogram4.precompute_freqs_cis = precompute_freqs_cis
    compat._applied.add("ideogram4")
    logging.info("[ZenTrainer] Ideogram 4: rope frequencies computed outside autocast")
