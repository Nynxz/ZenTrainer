"""Fixes for ComfyUI model code that runs fine for sampling but can't train, applied at runtime
from here so the pinned ComfyUI checkout stays untouched: one module per model, after ComfyUI's
comfy/ldm/<model>/. Each patch only changes what runs while `comfy.model_management.in_training`
is set: sampling keeps ComfyUI's fused kernels. (MiniMax H3's attention dtype cast is the one that
sample renders need as well: it casts q/k to v's dtype only when they disagree, which sampling's
own attention can't survive either. It acts while `in_run` is set, a ZenTrainer run and its
samples, never on the user's own workflows in that ComfyUI before or after one.) Each is the
change worth sending upstream; drop its module here once ComfyUI has it.

tests/comfy trains each patched model through a real ComfyUI and checks the patched model
computes what ComfyUI's code does.
"""

from __future__ import annotations

import logging

import torch

_applied: set[str] = set()
fused_qk_rope = False  # memory.fused_qk_rope, set by the trainer before each run (read at call time)
in_run = False  # a ZenTrainer run is going, its samples included (Trainer.run sets and clears it)


def apply(qk_rope: bool = False) -> None:
    global fused_qk_rope
    fused_qk_rope = qk_rope
    from . import cosmos, flux, flux3, ideogram4, krea2, minimax_h3, moss, qwen_image21

    for model in (minimax_h3, flux3, krea2, moss, qwen_image21, cosmos, flux, ideogram4):
        model.apply()
    if qk_rope:
        logging.info("[ZenTrainer] fused q/k norm + rope while training, for Krea 2, MOSS and MiniMax H3 (memory.fused_qk_rope)")


def prune_unused(patcher) -> int:
    """Drop weights the training forward never touches, so they don't take VRAM a run could
    keep the model in. MiniMax H3 int8 builds carry the sparse-attention (VSA) gate in every
    block, ~1.9 GB the dense forward never calls; None is ComfyUI's own "no gate" state.
    Returns the bytes freed."""
    import comfy.model_management as mm

    freed = 0
    for m in patcher.model.modules():
        gate = getattr(m, "to_gate_compress", None)
        if isinstance(gate, torch.nn.Module):
            freed += mm.module_size(gate)
            m.to_gate_compress = None
    if freed:
        patcher.size = 0  # recount
        logging.info("[ZenTrainer] dropped %.1f GB of weights training never uses (VSA gates)", freed / 1024 ** 3)
    return freed
