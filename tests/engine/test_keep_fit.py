"""memory.grad_checkpoint_skip "auto" across a resolution stage change (harness/trainer.py): the kept
blocks' fit counts only steps at the highest resolution so far, so a blend's lower-resolution steps
can't grow it past what the higher one holds; and an out-of-VRAM step that the margin's worth didn't
fix halves the kept blocks rather than dropping one at a time."""

import types

from zentrainer.harness import trainer as T


def _trainer(kept=0):
    t = T.Trainer.__new__(T.Trainer)
    t._keep_auto, t._keep_warm, t._res_seen, t._keep_cost = True, 0, 0, {0: 1024 ** 3 // 2}
    t._ckpt = types.SimpleNamespace(kept=kept)
    t.fits = []
    t._fit_kept = lambda: t.fits.append(t._keep_warm)

    def kept_n(n):
        t._ckpt.kept = n
        return n

    t._kept = kept_n
    return t


def test_a_blends_lower_resolution_steps_dont_count():
    t = _trainer()
    t._res_seen = 1024  # a 1024 step has come: the blend has begun
    for res in [768, 1024, 768, 768, 1024, 768, 1024]:
        t._keep_step(res)
    assert t._keep_warm == 3 and t.fits == [1, 3]  # KEEP_AT's 1 and 3: the three 1024 steps only
    t2 = _trainer()
    t2._res_seen = 768
    for _ in range(3):
        t2._keep_step(768)  # one resolution: every step counts, as before
    assert t2._keep_warm == 3


def test_an_out_of_vram_step_halves_the_kept_blocks_once_the_margin_wasnt_enough():
    t = _trainer(kept=10)
    t._backoffs = 0
    assert t._back_off_kept() and t._ckpt.kept == 8  # first: the margin's worth (1 GB / 0.575 GB a block, 2)
    t._backoffs = 1
    assert t._back_off_kept() and t._ckpt.kept == 4  # again: half
    assert t._keep_ceiling == 4  # and never more again
    t._backoffs = T.TIGHTEN_RETRIES - 1
    assert t._back_off_kept() and t._ckpt.kept == 0  # the last retry tries none kept


def test_a_new_resolution_measures_its_peak_afresh():
    # weights all on the card (no auto VRAM fit): the kept blocks reset, and the peak with them, or
    # the lower stage's peak leaves the higher one no room (Krea 2: none kept at 1024)
    t = _trainer(kept=13)
    t._peak, t._keep_warm, t._keep_cost = 24 * 1024 ** 3, 20, {0: 1}
    t._auto_vram = lambda: False
    t._new_resolution(1024)
    assert (t._ckpt.kept, t._peak, t._keep_warm, t._keep_cost) == (0, 0, 0, {})


def test_free_vram_unlocks_save_attention_and_keep_auto_and_backs_off_in_priority_order(monkeypatch):
    import sys

    t = _trainer(kept=0)
    t._want_keep_auto, t._keep_auto = True, False
    t.spec = types.SimpleNamespace(memory=types.SimpleNamespace(checkpoint_save="attention"))
    t._ckpt.all = [object(), object()]
    t._ckpt.allow_keep = False
    t._ckpt.saving_attention = False

    def set_save(on):
        if on == t._ckpt.saving_attention:
            return False
        t._ckpt.saving_attention = on
        return True

    t._ckpt.set_save_attention = set_save
    model = types.SimpleNamespace(model_lowvram=True)
    patcher = types.SimpleNamespace(model=model, loaded_size=lambda: 8 << 30, model_size=lambda: 10 << 30)
    t.models = types.SimpleNamespace(patcher=patcher)
    monkeypatch.setattr(T.torch.cuda, "is_available", lambda: True)

    # still partially offloaded: both stay off
    t._maybe_use_free_vram(spare=4 << 30)
    assert not t._keep_auto and not t._ckpt.allow_keep and not t._ckpt.saving_attention

    # 100% resident, but less than 1 GB spare: keep_auto unlocks, saving_attention waits
    model.model_lowvram = False
    patcher.loaded_size = lambda: 10 << 30
    t._maybe_use_free_vram(spare=256 << 20)
    assert t._keep_auto and t._ckpt.allow_keep and not t._ckpt.saving_attention

    # >= 1 GB spare: saving_attention turns on too
    t._maybe_use_free_vram(spare=2 << 30)
    assert t._ckpt.saving_attention

    # OOM priority 1: drop kept blocks first (saving_attention and weights stay untouched)
    t._ckpt.kept = 6
    t._keep_cost = {0: 1024 ** 3 // 2}
    t._backoffs = 0
    t._auto_vram = lambda: True
    fit_calls = []
    t._fit_weights = lambda: fit_calls.append(1)
    t.optimizer = types.SimpleNamespace(zero_grad=lambda set_to_none=True: None)
    mm = types.ModuleType("comfy.model_management")
    mm.soft_empty_cache = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setattr(T.torch.cuda, "reset_peak_memory_stats", lambda: None)

    assert t._back_off(RuntimeError("oom"))
    assert t._ckpt.kept == 4 and t._ckpt.saving_attention and not fit_calls

    # OOM priority 2: once kept == 0, turn off saving_attention before offloading any weights
    t._ckpt.kept = 0
    assert t._back_off(RuntimeError("oom"))
    assert not t._ckpt.saving_attention and getattr(t, "_save_attn_off", False) and not fit_calls

    # OOM priority 3: once saving_attention is off, offload model weights
    t._recompile_if_moved = lambda why="": None
    assert t._back_off(RuntimeError("oom"))
    assert len(fit_calls) == 1 and not t._keep_auto and not t._ckpt.allow_keep


def test_gradient_checkpointing_toggles_save_attention_and_respects_sharp_qk(monkeypatch):
    import sys

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from zentrainer.harness.memory import gradient_checkpointing

    # Minimal stub for comfy_extras.nodes_train patch/unpatch
    nodes_train = types.ModuleType("comfy_extras.nodes_train")

    def fake_patch(m, offloading=False):
        org = m.forward
        m.org_forward = org
        m.forward = lambda *a, **kw: torch.utils.checkpoint.checkpoint(org, *a, use_reentrant=False, **kw)

    def fake_unpatch(m):
        if hasattr(m, "org_forward"):
            m.forward = m.org_forward
            delattr(m, "org_forward")

    nodes_train.patch = fake_patch
    nodes_train.unpatch = fake_unpatch
    pkg = types.ModuleType("comfy_extras")
    pkg.nodes_train = nodes_train
    monkeypatch.setitem(sys.modules, "comfy_extras", pkg)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_train", nodes_train)

    class Block(nn.Module):
        def __init__(self, sharp=False):
            super().__init__()
            self.q_norm = nn.LayerNorm(16)
            self.k_norm = nn.LayerNorm(16)
            if sharp:
                with torch.no_grad():
                    self.q_norm.weight.fill_(30.0)
                    self.k_norm.weight.fill_(30.0)
            self.proj = nn.Linear(16, 16)

        def forward(self, x):
            q = self.q_norm(x).unsqueeze(1)
            k = self.k_norm(x).unsqueeze(1)
            v = x.unsqueeze(1)
            return self.proj(F.scaled_dot_product_attention(q, k, v).squeeze(1))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block(sharp=True), Block(sharp=False), Block(sharp=False)])

        def forward(self, x):
            for b in self.blocks:
                x = x + b(x)
            return x

    model = Model()
    x0 = torch.randn(2, 8, 16, requires_grad=True)
    ref = model(x0).sum()
    ref.backward()
    ref_grad = x0.grad.clone()
    model.zero_grad()

    with gradient_checkpointing(model, enabled=True, depth=1, offloading=True, skip=0, save="attention") as ck:
        assert not ck.saving_attention and ck.blocks == 3
        # Dynamically enable selective attention saving (as _tighten does once weights fit)
        assert ck.set_save_attention(True) and ck.saving_attention
        assert not ck.set_save_attention(True)  # idempotent
        x1 = x0.detach().clone().requires_grad_(True)
        model(x1).sum().backward()
        assert torch.allclose(x1.grad, ref_grad, atol=1e-5, rtol=1e-4)

        # Dynamically disable selective attention saving (as _back_off does on OOM)
        assert ck.set_save_attention(False) and not ck.saving_attention
        x2 = x0.detach().clone().requires_grad_(True)
        model(x2).sum().backward()
        assert torch.allclose(x2.grad, ref_grad, atol=1e-5, rtol=1e-4)

    # All org_forward hooks cleanly restored on exit
    assert all(not hasattr(b, "org_forward") for b in model.blocks)


def test_patch_offload_block_works_with_torch_compile():
    import torch
    import torch.nn as nn

    from zentrainer.harness.memory import _patch_offload_block

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(16, 16)
            self.l2 = nn.Linear(16, 16)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x)))

    b = Block()
    x = torch.randn(2, 4, 16, requires_grad=True)
    ref = b(x).sum()
    ref.backward()
    ref_x = x.grad.clone()
    ref_w = b.l1.weight.grad.clone()
    b.zero_grad()

    b.forward = torch.compile(b.forward, backend="aot_eager", dynamic=True)
    _patch_offload_block(b)
    x2 = x.detach().clone().requires_grad_(True)
    b(x2).sum().backward()
    assert torch.allclose(x2.grad, ref_x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b.l1.weight.grad, ref_w, atol=1e-5, rtol=1e-5)


def test_sparseid_gpu_takes_vram_priority_over_uncheckpointed_blocks(monkeypatch):
    from pathlib import Path
    import torch

    from zentrainer.harness import face_id as fid_mod

    gb = 1024 ** 3
    real_cuda = torch.cuda.is_available()
    t = T.Trainer.__new__(T.Trainer)
    t._keep_auto = True
    t._keep_warm = 3
    t._keep_settle = 0
    t._keep_cost = {0: int(0.5 * gb)}
    t._peak = int(16 * gb)
    t._peak_has_face_id = False
    t._keep_backoffs = 0
    t._backoffs = 0
    t._ckpt = types.SimpleNamespace(
        kept=1,
        all=[object()] * 20,
        saving_attention=False,
        allow_keep=True,
        set_save_attention=lambda on: setattr(t._ckpt, "saving_attention", on) or True,
        keep=lambda n: setattr(t._ckpt, "kept", n) or n,
    )
    t._kept = t._ckpt.keep
    t._card = lambda: (int(24 * gb), 0)
    t._bucket_scale = lambda: 1.0
    monkeypatch.setattr(T.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(T.torch.cuda, "reset_peak_memory_stats", lambda: None)

    # 24 GB card, 16 GB peak, 1 GB TIGHTEN_MARGIN -> 7 GB raw spare.
    # With GPU SparseID reserving 2 GB (not yet seen in this peak window), _fit_kept leaves 2 GB free
    # instead of filling all 7 GB with un-checkpointed blocks.
    t.face_id = types.SimpleNamespace(gpu_reserve_bytes=lambda: int(2 * gb))
    t._fit_kept()
    # spare = 7 - 2 = 5 GB; cost = 0.5 * 1.15 = 0.575 GB -> cap = min(20, 2*1) = 2; test larger cap via settle=1
    t._ckpt.kept = 1
    t._keep_settle = 1
    t._peak = int(16 * gb)
    t._peak_has_face_id = False
    t._fit_kept()
    kept_with_reserve = t._ckpt.kept  # 1 + int(5 / 0.575) = 9

    t._ckpt.kept = 1
    t._keep_settle = 1
    t._peak = int(16 * gb)
    t._peak_has_face_id = True  # SparseID seen once -> keeps 50% reserve floor (1 GB), still more blocks than full 2 GB reserve
    t._fit_kept()
    kept_with_floor = t._ckpt.kept  # 1 + int(6 / 0.575) = 11

    t.face_id = None
    t._ckpt.kept = 1
    t._keep_settle = 1
    t._peak = int(16 * gb)
    t._fit_kept()
    kept_without_face_id = t._ckpt.kept  # 1 + int(7 / 0.575) = 13
    assert kept_with_reserve < kept_with_floor < kept_without_face_id
    t.face_id = types.SimpleNamespace(gpu_reserve_bytes=lambda: int(2 * gb))

    # _maybe_use_free_vram also holds back saving_attention until spare exceeds 1 GB + SparseID reserve
    t._want_keep_auto = False
    t._keep_auto = False
    t._peak_has_face_id = False
    t.spec = types.SimpleNamespace(memory=types.SimpleNamespace(checkpoint_save="attention"))
    t.models = types.SimpleNamespace(
        patcher=types.SimpleNamespace(
            model=types.SimpleNamespace(model_lowvram=False),
            loaded_size=lambda: int(10 * gb),
            model_size=lambda: int(10 * gb),
        )
    )
    monkeypatch.setattr(T.torch.cuda, "is_available", lambda: True)
    t._maybe_use_free_vram(spare=int(2.5 * gb))  # 2.5 - 2.0 = 0.5 GB < 1 GB -> waits
    assert not t._ckpt.saving_attention
    t._maybe_use_free_vram(spare=int(3.5 * gb))  # 3.5 - 2.0 = 1.5 GB >= 1 GB -> turns on
    assert t._ckpt.saving_attention

    # _can_free_vram_for_sparseid: requires active OOM retry handler (profiled steps return False!)
    t._keep_auto = True
    t._ckpt.kept = 4
    t._ckpt.saving_attention = True
    t._save_attn_off = False
    t._keep_ceiling = 12
    t._in_oom_retry = False
    assert not t._can_free_vram_for_sparseid()  # profiled step outside OOM retry -> local CPU fallback
    t._in_oom_retry = True
    assert t._can_free_vram_for_sparseid()
    # Snapshot before SparseID-triggered backoffs, then simulate stripping both kept + saving_attention
    t._snapshot_for_sparseid_backoff()
    t._ckpt.kept = 0
    t._keep_ceiling = 0
    assert t._can_free_vram_for_sparseid()
    t._snapshot_for_sparseid_backoff()  # second call keeps the original pre-backoff snapshot
    t._ckpt.saving_attention = False
    t._save_attn_off = True
    assert not t._can_free_vram_for_sparseid()
    # If SparseID then falls back to CPU, all pre-backoff checkpointing savings are restored cleanly!
    t._restore_after_sparseid_cpu_fallback()
    assert t._ckpt.kept == 4
    assert t._keep_ceiling == 12
    assert t._ckpt.saving_attention is True
    assert t._save_attn_off is False
    assert t._sparseid_pre_backoff is None

    # Unrelated DiT OOM invalidates _sparseid_pre_backoff so SparseID CPU fallback never rolls back DiT backoffs
    import sys
    t._snapshot_for_sparseid_backoff()
    assert t._sparseid_pre_backoff is not None
    t._oom_from_sparseid = False
    t._auto_vram = lambda: False
    t.optimizer = types.SimpleNamespace(zero_grad=lambda set_to_none=True: None)
    mm = types.ModuleType("comfy.model_management")
    mm.soft_empty_cache = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    assert t._back_off(RuntimeError("unrelated DiT OOM"))
    assert t._sparseid_pre_backoff is None
    t._restore_after_sparseid_cpu_fallback()  # no-op: DiT backoff stays intact!
    assert t._ckpt.kept < 4

    # gpu_reserve_bytes accounts for fp16 -> fp32 decoder cast when gpu_decode_dtype is fp32
    fid_dt = fid_mod.FaceIdentity.__new__(fid_mod.FaceIdentity)
    fid_dt.device_pref = "gpu"
    fid_dt._gpu_reserve = None
    fid_dt.gpu_decode_dtype = torch.float32
    fid_dt.decode_dtype = torch.float32
    fid_dt.decoder = torch.nn.Linear(1024, 1024, bias=False).half()  # 2 MiB in fp16 -> 4 MiB in fp32
    fid_dt.rec = torch.nn.Linear(16, 16, bias=False).float()
    expected_bytes = 1024 * 1024 * 4 + 16 * 16 * 4 + 1280 * 1024 * 1024
    assert fid_dt.gpu_reserve_bytes() == expected_bytes

    # FaceIdentity.loss on GPU OOM: re-raises (staying on GPU) when checkpointing can back off,
    # and falls back to CPU only once nothing is left to re-checkpoint.
    fid = fid_mod.FaceIdentity.__new__(fid_mod.FaceIdentity)
    fid.start_step = 0
    fid.every = 1
    fid.weight = 0.1
    fid.device_pref = "gpu"
    fid.stride = 8
    fid._logged_first_crop = True
    fid._crop_cache = {}
    p = Path("img0.png")
    ft = fid_mod.FaceTarget(orig_size=(64, 64), points=None, target=torch.zeros(512))
    fid.targets = {p: ft}
    fid._plan = lambda path, target, hw: (0, 0, 2, 2, torch.zeros(1, 2, 2, 2))
    moved = []
    fid._move_to_cpu = lambda: moved.append(1)

    def fake_crop_grad(z_crop, grid, target, dev):
        if dev.type == "cuda":
            raise torch.OutOfMemoryError("simulated GPU SparseID OOM")
        return torch.ones_like(z_crop), 0.25, 0.25

    fid._crop_grad = fake_crop_grad
    monkeypatch.setattr(fid_mod, "_effective_noise", lambda ms, sig: [0.35])

    tr_stub = types.SimpleNamespace(
        step=0,
        dataset=types.SimpleNamespace(items=[types.SimpleNamespace(path=p)], owners=[0]),
        denoiser=types.SimpleNamespace(model_sampling=object()),
        models=types.SimpleNamespace(patcher=types.SimpleNamespace(model=types.SimpleNamespace(process_latent_out=lambda x: x))),
        _can_free_vram_for_sparseid=lambda: True,
    )

    import pytest
    if real_cuda:
        pred_gpu = torch.zeros(1, 4, 8, 8, device="cuda")
        # 1. When checkpointing can back off, OOM re-raises and keeps device_pref == "gpu"
        with pytest.raises(torch.OutOfMemoryError):
            fid.loss(tr_stub, pred_gpu, torch.tensor([0.35]), [0])
        assert fid.device_pref == "gpu"
        assert len(moved) >= 1

        # 2. When checkpointing is exhausted, a single large-crop OOM (4x4 = area 16) runs that crop
        # on CPU and records _gpu_oom_area=16, while keeping device_pref == "gpu" so smaller crops
        # (2x2 = area 4) still run on GPU!
        tr_stub._can_free_vram_for_sparseid = lambda: False
        fid._plan = lambda path, target, hw: (0, 0, 4, 4, torch.zeros(1, 2, 2, 2))
        surrogate, raw = fid.loss(tr_stub, pred_gpu, torch.tensor([0.35]), [0])
        assert surrogate is not None and raw == pytest.approx(0.25)
        assert fid.device_pref == "gpu"
        assert fid._gpu_oom_area == 16 and fid._gpu_oom_streak == 1

        # A subsequent 4x4 crop routes straight to CPU without hitting GPU OOM again
        gpu_calls = []

        def tracked_crop_grad(z_crop, grid, target, dev):
            if dev.type == "cuda":
                gpu_calls.append(z_crop.shape[-2:])
                return torch.ones_like(z_crop), 0.20, 0.20
            return torch.ones_like(z_crop), 0.25, 0.25

        fid._crop_grad = tracked_crop_grad
        surrogate_big, raw_big = fid.loss(tr_stub, pred_gpu, torch.tensor([0.35]), [0])
        assert raw_big == pytest.approx(0.25) and not gpu_calls

        # A smaller 2x2 crop stays on GPU and resets _gpu_oom_streak to 0!
        fid._plan = lambda path, target, hw: (0, 0, 2, 2, torch.zeros(1, 2, 2, 2))
        surrogate_sm, raw_sm = fid.loss(tr_stub, pred_gpu, torch.tensor([0.35]), [0])
        assert raw_sm == pytest.approx(0.20) and gpu_calls == [torch.Size([2, 2])]
        assert fid._gpu_oom_streak == 0 and fid.device_pref == "gpu"

        # 3 consecutive GPU OOMs on strictly shrinking crops (3x3, 2x2, 1x1 under area-16 cutoff)
        # follow production routing without resetting _gpu_oom_area and latch device_pref = "cpu".
        fid._crop_grad = fake_crop_grad
        for sz in (3, 2, 1):
            fid._plan = lambda path, target, hw, s=sz: (0, 0, s, s, torch.zeros(1, 2, 2, 2))
            fid.loss(tr_stub, pred_gpu, torch.tensor([0.35]), [0])
        assert fid.device_pref == "cpu"
        assert fid._gpu_oom_area == 1
    else:
        class _CudaStubTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

            @property
            def device(self):
                return torch.device("cuda")

        pred_stub = torch.Tensor._make_subclass(_CudaStubTensor, torch.zeros(1, 4, 8, 8))
        with pytest.raises(torch.OutOfMemoryError):
            fid.loss(tr_stub, pred_stub, torch.tensor([0.35]), [0])
        assert fid.device_pref == "gpu"
        assert len(moved) >= 1
