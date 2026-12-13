"""The training loop. Owns the run from model load to final save.

ComfyUI is used as a library: its loaders, ModelPatcher and memory management, weight
adapters, attention backends, model_sampling and samplers. Nothing here goes through
the node graph. The only graph involvement is the ZenTrainSession node that hosts
the session, so a run holds ComfyUI's execution lane (and its GPU) while it trains.
"""

from __future__ import annotations

import pickle
import re

import contextlib
import dataclasses
import logging
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from .. import events, paths, safeio, vram
from ..spec import TrainSpec, slugify
from . import control as control_mod
from . import data, models, optim
from .callbacks import Callback, Checkpoints, Keep, Metrics, Samples, Validation, write_metadata
from .quiet import quiet_reloads
from . import compat
from .data.streams import Streams
from .denoiser import Denoiser
from .memory import attention_override, gradient_checkpointing
from . import network as network_mod
from .network import Network
from .objective import Objective, is_flow, node_sigmas, sample_percents, scheduler_sigmas, sigmas_for

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _has_soundtracks(root, look: int = 6) -> bool:
    """Whether the dataset's clips carry audio (the first few looked at)."""
    from .data import video

    clips = [it.path for it in data.scan(root, warn=False) if video.is_video(it.path)][:look]
    for p in clips:
        try:
            if video.read_audio(p, 0.0, 0.5) is not None:
                return True
        except Exception:
            continue
    return False


def _release_frames(e: BaseException) -> None:
    """Drop the locals held by a failed run's traceback (and what it was raised from). ComfyUI
    keeps the exception as the job's error, and its frames hold the failed step's activations
    and gradients: after an out-of-VRAM error that's GBs the next run then can't load into
    (measured: a resumed H3 run got 4.9 of its 20 GB onto the GPU). The message and line
    numbers stay."""
    import traceback

    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if e.__traceback__ is not None:
            traceback.clear_frames(e.__traceback__)
        e = e.__cause__ or e.__context__


def _ours_outside_torch(device=None) -> int:
    """VRAM this process holds that torch's allocator does not count: ComfyUI stages model weights
    ("Model storage policy: fast_disk", comfy-aimdo) into its own VBAR/buffer pool, outside
    `torch.cuda.memory_reserved()`. A measurement that only subtracts torch's share reads our own
    staged text encoder (9.3 GB here) as "the desktop and other programs", and caps the process below
    what the model needs — the load then dies a few hundred MB short with the card nearly idle.
    ComfyUI itself adds these back when it asks for free memory (`model_patcher.py`)."""
    index = getattr(device, "index", None)
    ours = 0
    try:
        import comfy_aimdo.model_vbar as vbar

        ours = max(ours, int(vbar.vbars_analyze(index)))
    except (ImportError, AttributeError, RuntimeError):  # no aimdo in this build, or not initialised yet
        pass
    try:
        import comfy_aimdo.control as aimdo

        if aimdo.lib is None:
            raise RuntimeError("comfy-aimdo is not initialised")
        device_id = torch.cuda.current_device() if index is None else index
        # this device only: control.get_total_vram_usage() sums every initialised device, so on a
        # multi-GPU box another card's aimdo usage would count as ours and loosen this cap.
        # Its counter can also include what torch allocated through aimdo's hooks, which
        # memory_reserved() already reports: that would take those bytes off free VRAM twice.
        counted_twice = torch.cuda.memory_reserved(device)
        staged = int(aimdo.lib.get_total_vram_usage(aimdo.get_devctx(device_id))) - counted_twice
        ours = max(ours, staged)
    except (ImportError, AttributeError, RuntimeError):
        pass
    return max(0, ours)


def _oom_advice(spec: TrainSpec, step: int) -> str:
    m, d, o = spec.memory, spec.dataset, spec.optim
    tips = []
    if not m.gradient_checkpointing:
        tips.append("turn on gradient checkpointing")
    elif isinstance(m.grad_checkpoint_skip, int) and m.grad_checkpoint_skip:
        tips.append(f"keep fewer blocks un-checkpointed ({m.grad_checkpoint_skip} -> 0)")
    if m.gradient_checkpointing and not m.offloading and m.checkpoint_save == "attention":
        tips.append("let checkpoints keep nothing (Memory -> Checkpoints keep: Nothing)")
    if not m.offloading:
        tips.append("turn on weight offloading")
    if d.resolution > 768:
        tips.append(f"lower resolution ({d.resolution} -> {d.resolution * 3 // 4 // 64 * 64})")
    if d.video_frames > 22:
        tips.append(f"shorter video clips ({d.video_frames} frames) or a lower video resolution ({d.video_resolution})")
    if m.offloading:
        tips.append("more VRAM headroom (Memory -> VRAM headroom, in GB)")
    if o.batch_size > 1:
        tips.append(f"batch size {o.batch_size} -> 1 (use grad accumulation instead)")
    if m.training_dtype == "fp32":
        tips.append("train in bf16")
    where = f"at step {step}" if step else "on the first step"
    return f"Out of VRAM {where}. Try: " + ("; ".join(tips) or "a smaller rank or fewer target layers") + "."


def state_dir(run_id: str) -> Path:
    import folder_paths

    return Path(folder_paths.get_user_directory()) / "zentrainer" / "states" / run_id


def lora_root(lora_dir: str | None) -> tuple[Path, Path]:
    """(the ComfyUI loras folder LoRA names are relative to, the folder runs save under).
    A chosen folder must be one ComfyUI lists for loras: names stay loadable, and a spec
    can't point writes anywhere else."""
    import folder_paths

    default = paths.lora_dir()
    if not lora_dir:
        return default, default
    want = Path(lora_dir).resolve()
    for p in folder_paths.get_folder_paths("loras"):
        if Path(p).resolve() == want:
            return want, want / "zentrainer"
    raise ValueError(f"output.lora_dir {lora_dir!r} isn't one of ComfyUI's loras folders")


def state_for(checkpoint: dict, run_id: str) -> str | None:
    """The training-state file of a checkpoint row, if it exists. Older checkpoints kept
    it beside the LoRA as <name>.state.pt."""
    for cand in (checkpoint.get("state"), str(Path(checkpoint["path"]).with_suffix(".state.pt"))):
        if cand and Path(cand).is_file():
            return cand
    return None


def _saved_step(lora: str) -> int | None:
    """The step one of our LoRA files was saved at: its metadata (every save writes it), else the
    tag our checkpoint names end in (_step000100, -step000123). Never a number from the run's name:
    a final LoRA has no tag, and "portrait-step100" says nothing about where it stopped."""
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(lora, "pt") as f:
            step = (f.metadata() or {}).get("zentrainer.step", "")
        if step.isdigit():
            return int(step)
    except (OSError, SafetensorError):  # missing or unreadable, or not a safetensors file: the name's tag
        pass
    m = re.search(r"[_-]step(\d{6})\.safetensors$", Path(lora).name)
    return int(m.group(1)) if m else None


def _comfy_waiting() -> bool:
    """Another ComfyUI prompt is queued behind the one running (this run's): someone wants the GPU."""
    try:
        import server

        return server.PromptServer.instance.prompt_queue.get_tasks_remaining() > 1
    except Exception:  # outside ComfyUI, or its queue changed shape: never park on a guess
        return False


class Stop(Exception):
    def __init__(self, status: str):
        self.status = status


_compiler_default: bool | None = None


def _comfy_compiler(on: bool) -> None:
    """ComfyUI's memory compiler (comfy_aimdo malloc graphs) records one forward's allocations
    and replays them on the next. That suits repeated inference, not training: autograd keeps
    tensors past each block and bucket shapes change, and the replay fails with "aimdo memory
    compile error". ComfyUI only resets it between nodes, and a whole run is one node, so it's
    off for the whole run (samples included) and back to the launch setting at the end."""
    global _compiler_default
    import comfy.model_prefetch
    from comfy.cli_args import args

    if _compiler_default is None:
        _compiler_default = args.disable_comfy_compiler
    comfy.model_prefetch.cleanup_malloc_graph()
    args.disable_comfy_compiler = _compiler_default if on else True


# VRAM left for the LoRA, optimizer state, activations and ComfyUI itself when the base model
# loads whole; below this the run offloads weights instead (see Trainer._auto_offload)
AUTO_OFFLOAD_HEADROOM = 8 * 1024 ** 3
# video clips are many tokens per step (73 frames at 512 px: ~5k; a 1024 px image on H3: ~1k):
# activations grow with them, so the headroom does too, beyond this many tokens
HEADROOM_TOKENS = 2048
HEADROOM_PER_TOKEN = int(1.0 * 1024 ** 2)  # measured: 73 frames at 512 (~5.3k tokens) peaked ~7 GB of activations
# that estimate is safe, not tight (Krea 2 at 1024 px needs ~5-6 GB beside its weights, and was
# given 9.9): after these steps the measured peak decides, and every spare byte but the margin
# holds model weights. Later passes correct the first; an out-of-VRAM step backs off by the margin
TIGHTEN_AT = (4, 12, 40)
TIGHTEN_MARGIN = 1024 ** 3
TIGHTEN_RETRIES = 3
# Each fit is a trial over these steps after it. It stays only if steps didn't get slower
# than this and the allocator never had to retry.
# A card run nearly full can be slower than one streaming more weights. Steps are compared with
# steps of the same shape before the fit: H3 clips of different lengths took 1.4 to 3 s a step,
# and raw times "measured" every fit as slower. No same-shaped pair by TRIAL_LONGEST: kept.
TRIAL_STEPS = (4, 7)
TRIAL_LONGEST = 16
TRIAL_SLOWER = 1.08

# memory.grad_checkpoint_skip "auto" (weights all on the card): after the first step one block runs
# un-checkpointed (the biggest, the last first), and what it holds for backward is measured; at the later of these steps
# (counted from the first, or from a resolution change) every block the spare VRAM holds, bar the
# margin, is kept too, at most twice as many as before each time. Measured on an RTX 5090 at 1024
# px: MOSS 0.69 -> 0.50 s a step keeping 40 of 44, Krea 2 1.12 -> 1.08 keeping 7 of 32. A kept
# block is costed as the most any has held (x KEEP_SAFETY), and a bigger bucket later holds more:
# MOSS's first measured 0.18 GB, its biggest 0.49. The doubling bounds that; an out-of-VRAM step
# backs off blocks
KEEP_AT = (1, 3, 6, 10, 15, 20, 30, 40)
KEEP_SAFETY = 1.15

# the run page's phase timings (data, forward, backward, optimizer) come from every this-many-th
# step: timing them stalls the GPU at each phase's end
PHASES_EVERY = 10


def trial_ratio(before: list, after: list) -> float | None:
    """How much slower steps got after a fit: the median of after/before over step shapes seen in
    both (each a median of its steps), or None when no shape is in both. Entries are
    (warm step, seconds, shape)."""
    def by_shape(rows):
        out: dict = {}
        for _, sec, key in rows:
            if key is not None:
                out.setdefault(key, []).append(sec)
        return {k: sorted(v)[len(v) // 2] for k, v in out.items()}

    b, a = by_shape(before), by_shape(after)
    ratios = sorted(a[k] / b[k] for k in a.keys() & b.keys() if b[k] > 0)
    return ratios[len(ratios) // 2] if ratios else None


class _Lazy:
    """Stands in for an object until it's actually used (the text encoder, for a cache hit)."""

    def __init__(self, get):
        self._get = get

    def __getattr__(self, name):
        return getattr(self._get(), name)


class Trainer:
    _rewarm_from: int | None = None  # the step a weights-only resume's LR ramp started at

    def __init__(self, spec: TrainSpec, run_id: str, *, store=None, emit: Callable = events.emit,
                 control: control_mod.Control | None = None, callbacks: list[Callback] | None = None,
                 resume_from: str | None = None, resume_state: str | None = None, sample_job: dict | None = None):
        self.spec = spec
        # a finished run's checkpoint to sample instead of training (routes: POST .../sample):
        # {"path", "step", "run_prompts", "tries", "prev_status", "prev_message"}
        self.sample_job = sample_job
        self.resume_from = resume_from  # a checkpoint .safetensors
        self.resume_state = resume_state  # its training state (see state_for)
        self.run_id = run_id
        self.store = store
        self.emit = emit
        self.control = control or control_mod.Control()
        self.callbacks = callbacks if callbacks is not None else [
            Metrics(), Checkpoints(spec.output.save_every), Samples(spec.samples.every), Validation(), Keep()]
        self.step = 0
        self.train_seconds = 0.0  # time spent in optimizer steps only (no sampling/validation/saves/pauses)
        self.last_step_seconds: float | None = None
        self.last_loss: float | None = None
        self.last_grad_norm: float | None = None
        self._samples = next((c for c in self.callbacks if isinstance(c, Samples)), None)

    # ---- lifecycle -------------------------------------------------------------

    def run(self) -> str:
        """Train to completion (or stop), or sample a finished run (sample_job). Returns the final
        status. compat.in_run is set for all of it: the ComfyUI patches that change sampling too act
        on this run's renders only, never on the user's own workflows after it."""
        compat.in_run = True
        try:
            return self._run()
        finally:
            compat.in_run = False

    def _run(self) -> str:
        import comfy.model_management as mm

        if self.sample_job:
            return self._sample_only()

        status = "error"
        with torch.inference_mode(False):  # ComfyUI executes nodes under inference_mode
            try:
                self._status("loading")
                self.setup()
                self._status("training")
                from .kernels.compile import compiled_blocks, wanted

                dm = self.models.patcher.model.diffusion_model
                from .kernels import int8_backward

                packed = int8_backward.has_packed(dm)
                dequantized = packed and (not self.spec.memory.int8_forward or int8_backward.packed_dequantized(
                    dm, _DTYPES[self.spec.memory.training_dtype]))
                compile_on, why = wanted(self.spec.memory.compile_blocks, self.spec.optim.steps, dequantized=dequantized)
                if why:
                    logging.info("[ZenTrainer] %s", why)
                if compile_on and compat.fused_qk_rope:
                    # compile fuses the norms and rope itself, and the custom op would keep it from
                    # fusing what's around them: Krea 2 at 1024, 1.38 s a step compiled, 1.42 with it
                    compat.fused_qk_rope = False
                    logging.info("[ZenTrainer] fused q/k norm + rope off while the blocks run compiled: they fuse them already")
                # compiled first, so checkpointing wraps the compiled forward
                m = self.spec.memory
                skip = m.grad_checkpoint_skip
                first_trainable = None
                if compile_on:
                    from .kernels.compile import main_blocks

                    mod_names = {id(sub): f"diffusion_model.{n}." for n, sub in dm.named_modules()}
                    param_keys = tuple(self.network.params)
                    first_trainable = next(
                        (b for b in main_blocks(dm)
                         if (pfx := mod_names.get(id(b))) and any(k.startswith(pfx) for k in param_keys)),
                        None,
                    )
                with int8_backward.opaque_packed(compile_on and packed), \
                        compiled_blocks(dm, compile_on, first_trainable=first_trainable) as self._compiled, \
                        gradient_checkpointing(dm, m.gradient_checkpointing, m.grad_checkpoint_depth, m.offloading,
                                               0 if skip == "auto" else skip, m.checkpoint_save) as ckpt:
                    self._input_grad = ckpt.input_grad
                    self._ckpt = ckpt
                    self._keep_auto = (getattr(self, "_want_keep_auto", skip == "auto")
                                       and not m.offloading and bool(ckpt.all) and torch.cuda.is_available())
                    try:
                        self._arm_eager_keep_probe()
                        self.enter_training()
                        for cb in self.callbacks:
                            cb.on_start(self)
                        self._drop_text_encoder()
                        # on_start may have loaded the text encoder (sample prompts) and the VAE
                        # (baseline samples), pushing the model out: back in before step one
                        self.enter_training()
                        status = self.loop()
                    except Stop as s:
                        status = s.status
                    except torch.OutOfMemoryError as e:
                        status = "error"
                        _release_frames(e)
                        raise RuntimeError(_oom_advice(self.spec, self.step)) from None
                    except BaseException as e:
                        status = "interrupted" if type(e).__name__ == "InterruptProcessingException" else "error"
                        raise
                    finally:
                        mm.in_training = False
                        for cb in self.callbacks:
                            try:
                                cb.on_end(self, status)
                            except Exception:
                                logging.exception("[ZenTrainer] callback on_end failed")
                        self._unhook_kept()
                        self.network.eject(self.models.patcher)
                        self.models.patcher.cleanup()
                        _comfy_compiler(True)  # after on_end: its final samples run without it too
                        from .memory.offload import guard_backward, overlap, watch_pins

                        overlap(False)
                        guard_backward(False)
                        watch_pins(False)
                        if getattr(self, "_compiled", 0):
                            torch.compiler.set_stance("default")  # the final samples left it eager
            except BaseException as e:
                interrupted = type(e).__name__ == "InterruptProcessingException"
                # out of VRAM before the loop (the model's load, under Windows' cap): the advice, not the
                # allocator's text about a "user-supplied memory fraction"
                message = _oom_advice(self.spec, self.step) if isinstance(e, torch.OutOfMemoryError) else str(e) or type(e).__name__
                self._status("interrupted" if interrupted else "error", message=message)
                _release_frames(e)
                raise
            finally:
                mm.training_fp8_bwd = False
                from .kernels import int8_backward

                int8_backward.uninstall()  # the model is cached: leave its layers as they were
                self._release()
                mm.soft_empty_cache()
        self._status(status, final_step=self.step)
        return status

    def _sample_only(self) -> str:
        """Sample a finished run's checkpoint: its LoRA loaded, the run's prompts (and any tries)
        rendered at the checkpoint's step as if training had sampled there, so they join the
        samples, the likeness line and the progression; then everything is given back. Nothing
        trains, and the run keeps the status it had."""
        import comfy.model_management as mm

        job = self.sample_job
        from .kernels import int8_backward

        samples = self._samples
        out = "error"
        with torch.inference_mode(False):
            try:
                self._status("sampling", message=f"sampling step {job['step']}")
                self.setup()
                self.step = int(job["step"])
                self.enter_training()  # loads the model and attaches the LoRA; sampling switches from there
                samples.on_start(self)  # encodes the prompts (no baseline: the step isn't 0)
                self._drop_text_encoder()
                if job.get("run_prompts", True):
                    samples.render(self)
                if job.get("tries"):
                    samples.render_manual(self, list(job["tries"]))
                out = "done"
            except BaseException as e:
                logging.exception("[ZenTrainer] sampling %s at step %s failed", self.run_id, job.get("step"))
                out = f"sampling failed: {e or type(e).__name__}"
                raise
            finally:
                mm.in_training = False
                try:
                    samples.on_end(self, "done")  # the likeness worker finishes what's queued
                except Exception:
                    logging.exception("[ZenTrainer] samples on_end failed")
                if getattr(self, "network", None) is not None and hasattr(self, "models"):
                    self.network.eject(self.models.patcher)
                    self.models.patcher.cleanup()
                _comfy_compiler(True)
                mm.training_fp8_bwd = False
                int8_backward.uninstall()
                self._release()
                mm.soft_empty_cache()
                prev = job.get("prev_status") or "done"
                msg = job.get("prev_message") if out == "done" else out
                self.emit(events.STATUS, {"run_id": self.run_id, "status": prev, "message": msg, "step": self.step})
                self.emit(events.ZENKIT_JOB, {"id": f"zentrainer:{self.run_id}", "name": f"Sample {self.spec.name}",
                                              "status": "done" if out == "done" else "error", "current": 1, "total": 1,
                                              "message": "sampled" if out == "done" else out, "source": "ZenTrainer"})
                if self.store:
                    self.store.update(self.run_id, status=prev, message=msg, sample_job=None)
        return prev

    def _release(self) -> None:
        """Give back what a run holds on the GPU (finished or failed): the optimizer state, the
        adapter, cached conds; the next run starts on a clean card."""
        import gc

        if getattr(self, "face_id", None) is not None:
            self.face_id.close()
        for name in ("optimizer", "scheduler", "ema", "network", "denoiser", "_previewer", "face_id"):
            if hasattr(self, name):
                setattr(self, name, None)
        for name in ("_conds", "_prior_conds", "_prior_latents"):
            d = getattr(self, name, None)
            if isinstance(d, dict):
                d.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(self, "_capped", False):
            torch.cuda.set_per_process_memory_fraction(1.0, self.device)  # the cap _card set: the card itself

    def setup(self) -> None:
        import comfy.model_management as mm
        import comfy.utils
        import folder_paths

        s = self.spec
        compat.apply(qk_rope=s.memory.fused_qk_rope is not False)  # ComfyUI model fixes for training (see compat/)
        from .kernels import int8_backward

        int8_backward.enable("" if s.memory.int8_backward == "bf16" else s.memory.int8_backward)
        lora_root(s.output.lora_dir)  # a bad save folder fails now, not at the first save
        torch.manual_seed(s.seed)
        random.seed(s.seed)
        self.generator = torch.Generator().manual_seed(s.seed)

        encoder_id = repr((s.model.kind, s.model.ckpt_name, s.model.clip_name, s.model.clip_type, s.model.vae_name))
        root = paths.find_dataset(s.dataset.folder)  # where it is now, or where an earlier setting kept it
        cache = Path(folder_paths.get_user_directory()) / "zentrainer" / "cache"
        self.encoder_id, self.cache_dir = encoder_id, cache
        self._text_first(root)

        self.models = models.load(s.model)
        patcher = self.models.patcher
        compat.prune_unused(patcher)
        self._auto_offload(patcher)
        self._offload_skip()
        from .kernels import int8_backward

        # int8 layers that train: the int8 forward (activations quantized), or with int8_forward off
        # a dequantized bf16 one
        if s.memory.int8_forward:
            n8 = int8_backward.install(patcher.model)
            if n8:
                logging.info("[ZenTrainer] quantized training path on %d layers", n8)
        elif n8 := int8_backward.weight_only(patcher.model):
            logging.info("[ZenTrainer] quantized weights dequantized to bf16 for every matmul on %d layers", n8)
        self.device = patcher.load_device
        if torch.cuda.is_available():
            self._card()  # Windows: the allocator's cap, before anything loads or encodes
        self.train_dtype = _DTYPES[s.memory.training_dtype]

        if s.dataset.video_audio and self.models.audio_vae is None:
            raise ValueError("training on video sound needs the model's audio VAE: set Model -> Audio VAE")
        from .data.edit import is_h3

        self.h3 = is_h3(patcher.model)
        if s.dataset.video_keyframes and not self.h3:
            raise ValueError("keyframes (image-to-video training) are for MiniMax H3's fl2va model")
        with quiet_reloads():
            self.dataset = data.build(self._data_spec(s.dataset), _Lazy(lambda: self.models.clip), self.models.vae, root,
                                      cache, encoder_id, progress=lambda i, n, msg: self._status("loading", message=f"{msg} ({i}/{n})"),
                                      audio_vae=self.models.audio_vae, h3=self.h3, preserve=self._classes())
        if s.slider.kind == "pairs":
            self._keep_pairs(self.dataset)
        if self._classes() and any(sm.has_cond if isinstance(sm, data.DiskSample) else sm.cond is not None
                                   for sm in self.dataset.samples):
            # an H3 reference or keyframe clip's caption is encoded with its pictures: no class word to put in
            raise ValueError("objective.preserve can't swap the captions of pictures encoded with their references "
                             "(MiniMax H3 edits or keyframes): turn Preserve classes off for this dataset")
        self.val_dataset = None  # validation.dataset, prepared as the training set is
        if s.validation.every and s.validation.dataset:
            from dataclasses import replace

            with quiet_reloads():
                self.val_dataset = data.build(
                    self._data_spec(replace(s.dataset, folder=s.validation.dataset, stages=[])), _Lazy(lambda: self.models.clip),
                    self.models.vae, paths.find_dataset(s.validation.dataset), cache, encoder_id, audio_vae=self.models.audio_vae,
                    h3=self.h3, progress=lambda i, n, msg: self._status("loading", message=f"validation set: {msg} ({i}/{n})"))
            if not self.val_dataset.samples:
                raise ValueError(f"the validation dataset {s.validation.dataset} has no pictures")
            logging.info("[ZenTrainer] validation on %s: %d pictures held out", s.validation.dataset,
                         len(set(map(id, self.val_dataset.samples))))
        if s.slider.kind == "text":  # its prompts, encoded while the text encoder is here (and cached like captions)
            self._slider_text = self._encode_texts(self._slider_prompts())
            self._slider_conds: dict = {}
        self.edit_method = None
        self.concat_inputs = 0  # channel inputs: how many input latents ride beside the noisy one
        if s.dataset.edit and s.dataset.edit_method == "concat":
            from .wide_input import input_layer

            if input_layer(patcher.model) is None:
                raise ValueError(f"channel inputs widen the model's input layer, and {type(patcher.model).__name__}'s "
                                 "can't be (MOSS Image's can): use references for this model")
            if self.h3:
                raise ValueError("channel inputs aren't for MiniMax H3: use references")
            pairs = sum(sm.has_refs if isinstance(sm, data.DiskSample) else any(r is not None for r in sm.refs or [])
                        for sm in self.dataset.samples)
            if not pairs:
                raise ValueError(f"edit training, but no picture has an input in the control set(s) "
                                 f"{', '.join(s.dataset.control_sets)}")
            self.concat_inputs = len(s.dataset.control_sets)
            logging.info("[ZenTrainer] channel inputs: %d of %d pictures have one; %d input slot(s) (%s)",
                         pairs, len(self.dataset.samples), self.concat_inputs, ", ".join(s.dataset.control_sets))
        elif s.dataset.edit:
            from .data.edit import method, takes_references

            if not takes_references(patcher.model):
                from .wide_input import input_layer

                if input_layer(patcher.model) is not None:
                    raise ValueError(f"{type(patcher.model).__name__} takes its inputs as channels, not references: "
                                     "set Inputs join as to Channels (dataset.edit_method \"concat\")")
                raise ValueError(f"{type(patcher.model).__name__} doesn't take reference images, so it can't train "
                                 "edits: pick an edit-capable model (Flux 3 Klein, Flux 2, Kontext, Qwen Image Edit)")
            pairs = sum(data.has_inputs(sm) for sm in self.dataset.samples)
            if not pairs:
                raise ValueError(f"edit training, but no picture has an input in the control set(s) "
                                 f"{', '.join(s.dataset.control_sets)}")
            self.edit_method = None if self.h3 else method(patcher.model, s.dataset.edit_method)
            from .moss_refs import supports

            if supports(patcher.model):  # ComfyUI's MOSS reads no references: ZenTrainer's patch adds them
                from . import moss_refs

                moss_refs.apply(patcher)
            logging.info("[ZenTrainer] edit training: %d of %d images have an input picture (references: %s)",
                         pairs, len(self.dataset.samples), self.edit_method or "the model's own")
        if self.h3 and not s.dataset.video_audio and _has_soundtracks(root):
            msg = ("these clips have sound, but 'Train on sound' is off: the model sees silence beside every clip, "
                   "and the LoRA drifts the audio with nothing holding it (measured: the beat about halves). "
                   "Turn on Train on sound")
            logging.warning("[ZenTrainer] %s", msg)
            self._status("loading", message=msg)
        masked = sum(data.has_mask(sm) for sm in self.dataset.samples)
        if masked and not s.dataset.masked_loss:
            msg = (f"{masked} picture{'s have masks' if masked != 1 else ' has a mask'}, but 'Masked training' is "
                   "off: the masks are ignored and every part of those pictures trains, the parts they "
                   "leave out included. To honour them, stop and turn on Masked training (Dataset)")
            logging.warning("[ZenTrainer] %s", msg)
            self._status("loading", message=msg)
        if s.memory.tread > 0 and s.memory.tread_steps >= 1.0 and self.dataset.samples and all(
                sm.latent.ndim == 4 and sm.latent.shape[1] > 1 for sm in self.dataset.samples):
            msg = ("TREAD routes every step: this dataset is all clips, with no stills run whole to anchor the "
                   "LoRA, so it can learn to make up for the routing (over-sharpened samples). Consider "
                   "'Share of steps routed' around 0.5, or adding stills")
            logging.warning("[ZenTrainer] %s", msg)
            self._status("loading", message=msg)
        self.batches = data.Batches(self.dataset, s.optim.batch_size, s.seed)
        # lower-resolution stages, each cached now: (until, resolution, dataset, batches)
        from dataclasses import replace

        self._stages = []
        for st in s.dataset.stages:
            res = int(st["resolution"])
            with quiet_reloads():
                ds = data.build(self._data_spec(replace(s.dataset, resolution=res, stages=[])), _Lazy(lambda: self.models.clip),
                                self.models.vae, root, cache, encoder_id, audio_vae=self.models.audio_vae, h3=self.h3,
                                preserve=self._classes(),
                                progress=lambda i, n, msg, r=res: self._status("loading", message=f"{msg} at {r} px ({i}/{n})"))
            if s.slider.kind == "pairs":
                self._keep_pairs(ds)
            self._stages.append((float(st["until"]), res, ds, data.Batches(ds, st.get("batch_size") or s.optim.batch_size, s.seed + res)))
        self._final_stage = (s.dataset.resolution, self.dataset, self.batches)
        self._res_seen = 0
        if self._stages:
            plan = ", ".join(f"{r} px until {u:.0%}" for u, r, _, _ in self._stages)
            logging.info("[ZenTrainer] resolution: %s, then %d px; each change blends over %.0f%% of the run",
                         plan, s.dataset.resolution, s.dataset.stage_blend * 100)

        if s.memory.training_dtype != "fp32":
            if any(getattr(m, "layout_type", None) is not None for m in patcher.model.modules()):
                # a quantized base: only the cast dtype. ComfyUI's set_model_compute_dtype also
                # forces every layer to cast its weights, which turns the int8/fp8 matmuls off
                # (each layer dequantized to bf16 every pass): measured on H3 int8, every
                # forward matmul ran in bf16. Also clears the flag a previous run left on the
                # cached model.
                import uuid

                patcher.add_object_patch("manual_cast_dtype", self.train_dtype)
                patcher.force_cast_weights = False
                patcher.patches_uuid = uuid.uuid4()  # the next load re-applies the per-layer flags
            else:
                patcher.set_model_compute_dtype(self.train_dtype)
        mm.training_fp8_bwd = s.memory.fp8_backward

        init = None
        if self.resume_from:
            init = comfy.utils.load_torch_file(self.resume_from)
        elif self.sample_job:
            init = comfy.utils.load_torch_file(self.sample_job["path"])
        elif s.network.init_from:
            init = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", s.network.init_from))
        # A weight wrapper on a quantized layer turns off its quantized matmul (every forward
        # would dequantize the full weight), so quantized bases train in bypass mode.
        quantized = any(getattr(m, "layout_type", None) is not None for m in patcher.model.modules())
        bypass = s.memory.bypass_mode or quantized
        if quantized and not s.memory.bypass_mode:
            self._status("loading", message="quantized base model: training in bypass mode")
        assist = None
        if s.network.training_adapter:
            left_out: list = []
            assist = network_mod.load_training_adapter(
                patcher, folder_paths.get_full_path_or_raise("loras", s.network.training_adapter), self.device,
                torch.bfloat16, left_out)
            self._partial(s.network.training_adapter, "the training adapter", len(assist), left_out)
            logging.info("[ZenTrainer] training adapter %s on %d layers (off for samples and the saved LoRA)",
                         s.network.training_adapter, len(assist))
        preview = None
        if s.samples.turbo_lora:
            left_out = []
            preview = network_mod.load_training_adapter(
                patcher, folder_paths.get_full_path_or_raise("loras", s.samples.turbo_lora), self.device, torch.bfloat16,
                left_out)
            self._partial(s.samples.turbo_lora, "the turbo LoRA", len(preview), left_out)
            logging.info("[ZenTrainer] samples ride on %s at %.2f", s.samples.turbo_lora, s.samples.turbo_strength)
        base = None
        if s.network.base_lora:
            left_out = []
            base = network_mod.load_training_adapter(
                patcher, folder_paths.get_full_path_or_raise("loras", s.network.base_lora), self.device, torch.bfloat16,
                left_out)
            self._partial(s.network.base_lora, "the base LoRA", len(base), left_out)
            logging.info("[ZenTrainer] base LoRA %s at %.2f on %d layers (training and samples; saved beside, not in)",
                         s.network.base_lora, s.network.base_strength, len(base))
        train_name = s.model.unet_name if s.model.kind == "split" else s.model.ckpt_name
        same_sample_model = (bool(s.samples.model_name) and s.samples.model_name == train_name
                             and (s.model.kind != "split" or s.samples.model_weight_dtype == s.model.unet_weight_dtype))
        self.network = Network(patcher, s.network, self.device, bypass=bypass, init_weights=init, assist=assist,
                               preview=preview, preview_strength=s.samples.turbo_strength,
                               base=base, base_strength=s.network.base_strength, wide_inputs=self.concat_inputs,
                               scalable=bool(s.slider.kind or same_sample_model))
        self.optimizer, self.scheduler = optim.build(
            self.network.param_groups(s.optim.learning_rate, s.optim.lora_plus),
            s.optim,
            adapter_pairs=self.network.adapter_pairs(),
        )
        from .ema import EMA

        self.ema = EMA(self.network.params, s.optim.ema) if s.optim.ema > 0 else None
        self.objective = Objective(s.objective)
        self.denoiser = Denoiser(patcher, attention_override(s.memory.attention))
        self.streams = Streams(patcher.model)
        biggest = max([s.optim.batch_size] + [int(st.get("batch_size") or 1) for st in s.dataset.stages])
        self._spread_stride = biggest  # noise levels a step may draw, at most: spread positions never overlap
        if self.streams.multi and biggest > 1:
            raise ValueError(f"{type(patcher.model).__name__} trains one image per step: set batch size 1 "
                             f"and use gradient accumulation {biggest} instead")
        self._shift = s.objective.shift
        if self._shift and not is_flow(self.denoiser.model_sampling):
            raise ValueError(f"objective.shift is for flow-matching models; {type(self.denoiser.model_sampling).__name__} isn't one. Set it to 0.")
        self._schedule = (scheduler_sigmas(self.denoiser.model_sampling, s.objective.timestep_scheduler, s.objective.timestep_scheduler_steps)
                          if s.objective.timesteps == "scheduler" else None)
        if s.objective.weighting == "flex" and not is_flow(self.denoiser.model_sampling):
            raise ValueError(f"objective.weighting is for flow-matching models; {type(self.denoiser.model_sampling).__name__} isn't one. Turn it off.")
        self.scaler = torch.amp.GradScaler() if self.train_dtype == torch.float16 else None
        self.face_id = None
        if s.objective.face_id > 0 and not self.sample_job:
            if s.slider.kind:
                raise ValueError("objective.face_id isn't supported with slider runs; turn one of them off")
            from .face_id import FaceIdentity

            self._status("loading", message="scanning dataset faces for identity loss…")
            self.face_id = FaceIdentity(self)

        self._conds: dict[tuple[int, tuple], dict] = {}  # (caption, shape) -> prepared cond
        self._val_conds: dict[tuple[int, tuple], dict] = {}  # the same for the validation dataset (held_out)
        self._prior_latents: dict[str, list[torch.Tensor]] = {}
        self._prior_conds: dict[tuple[str, tuple], dict] = {}
        if self._classes() and s.objective.preserve_prior > 0 and not self.sample_job:
            self._build_prior_latents()
        self.progress = comfy.utils.ProgressBar(s.optim.steps)
        if self.resume_from:
            self._restore(Path(self.resume_state or state_for({"path": self.resume_from}, self.run_id) or ""))

    def _saved_optimizer_state(self, saved: dict) -> dict:
        """States saved before LoRA alphas stopped training numbered every adapter tensor; now
        alphas are frozen and left out. Renumber those by name (LoRA+ splits the up matrices into
        a second group, as it did then)."""
        groups = self.optimizer.param_groups
        if [len(g["params"]) for g in saved["param_groups"]] == [len(g["params"]) for g in groups]:
            return saved
        names = {id(p): k for k, p in self.network.params.items()}
        new = [[names[id(p)] for p in g["params"]] for g in groups]
        everything = list(self.network.params)
        if len(new) == 2:  # LoRA+: (rest, up)
            old = [[k for k in everything if ".lora_up." not in f"{k}."], [k for k in everything if ".lora_up." in f"{k}."]]
        else:
            old = [everything]
        if [len(g) for g in old] != [len(g["params"]) for g in saved["param_groups"]]:
            return saved  # not that layout: let load_state_dict say what doesn't match
        logging.info("[ZenTrainer] optimizer state from before alphas were frozen: renumbered")
        return optim.remap_state(saved, old, new)

    def _restore(self, state_path: Path) -> None:
        """Continue from a checkpoint: adapters were loaded from its LoRA file above;
        this brings back optimizer moments, the LR schedule position, step and RNG."""
        # weights only: tensors, numbers and plain containers, which is all a state holds; a file
        # that needs more (code to run on loading) isn't one of ours and isn't loaded
        try:
            state = torch.load(str(state_path), map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as e:
            raise RuntimeError(f"{state_path.name} holds more than a training state (tensors, numbers, lists): "
                               f"not loaded. Resume from another checkpoint, or Duplicate to start over ({e})") from None
        except PermissionError:  # held open for a moment (Windows): not damaged, so not a reason to drop it
            raise
        except (RuntimeError, EOFError, OSError) as e:
            # a truncated file (power cut while it was written): the LoRA file beside it is whole, so
            # go on from its weights and step with a fresh optimizer, scheduler, EMA and RNG
            # (a missing file isn't damaged: that still fails)
            step = _saved_step(self.resume_from)
            if step is None or not state_path.is_file():
                raise
            logging.warning("[ZenTrainer] %s is unreadable (%s): resuming from the LoRA's weights with a fresh "
                            "optimizer state%s", state_path.name, str(e).splitlines()[0],
                            " (with EMA on, the file holds the average: training goes on from that)" if self.ema is not None else "")
            self.step = step
            # the LR schedule carries on from there (not from the top), after a short warmup for the cold optimizer
            self._rewarm_from = self.step if optim.resume_cold(self.optimizer, self.scheduler, self.spec.optim, self.step) else None
            self._reseed_batches()
            self.progress.update_absolute(self.step)
            self._status("loading", message=f"resumed from step {self.step} (weights only: its training state was damaged)")
            return
        self.optimizer.load_state_dict(self._saved_optimizer_state(state["optimizer"]))
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("rewarm_from") is not None:  # saved during that ramp: it goes on (lambdas aren't saved)
            self._rewarm_from = int(state["rewarm_from"])
            optim.rewarm(self.scheduler, self._rewarm_from)
        self.step = int(state["step"])
        if self.objective.balance is not None and state.get("balance"):  # its loss averages carry on
            self.objective.balance.load_state_dict(state["balance"])
        if state.get("live"):  # the checkpoint's LoRA file holds the average; training goes on from these
            with torch.no_grad():
                for k, v in state["live"].items():
                    if k in self.network.params:
                        self.network.params[k].copy_(v.to(self.network.params[k]))
        if self.ema is not None and state.get("ema"):
            self.ema.load_state_dict(state["ema"])
        self.generator.set_state(state["rng"])
        self.train_seconds = float(state.get("train_seconds", 0.0))
        self._reseed_batches()
        self.progress.update_absolute(self.step)
        self._status("loading", message=f"resumed from step {self.step}")

    def _text_first(self, root: Path) -> None:
        """Encode the run's captions and sample prompts into their caches before the diffusion model
        loads, then free the text encoder: the two are never in RAM together (MiniMax H3's 27 GB
        encoder beside its 21 GB model ran a 128 GB machine out of memory, and an encoder short of
        memory returns NaN). What's cached already needs nothing. Text encoded with pictures (edits,
        keyframes, an image slider's pairs) waits for the model, as before."""
        import comfy.model_management as mm

        s = self.spec
        d = self._data_spec(s.dataset)
        if d.edit or d.video_keyframes or self.sample_job:
            return
        text = models.load_text(s.model)
        if text is None:
            return
        texts = data.TextCache(self.cache_dir, self.encoder_id)
        captions = data.caption_texts(d, root, self._classes())
        if s.validation.every and s.validation.dataset:
            captions += data.caption_texts(dataclasses.replace(d, folder=s.validation.dataset, stages=[]),
                                           paths.find_dataset(s.validation.dataset))
        if s.slider.kind == "text":
            captions += list(self._slider_prompts().values())
        captions = list(dict.fromkeys(captions))
        todo = [c for c in captions if not texts.has(c)]
        if todo:
            reused = f" ({len(captions) - len(todo)} reused from the cache)" if len(todo) < len(captions) else ""
            logging.info("[ZenTrainer] encoding %d captions%s…", len(todo), reused)
        started, prompts = time.monotonic(), False
        self.models = text
        try:
            with torch.no_grad(), quiet_reloads():
                for n, c in enumerate(todo):
                    clip = self.models.clip
                    texts.put(c, data._to_cpu(clip.encode_from_tokens_scheduled(clip.tokenize(c))))
                    self._status("loading", message=f"encoding captions ({n + 1}/{len(todo)})")
                if self._samples is not None:  # on_start encodes them even unscheduled: cached for it
                    prompts = self._samples.encode_prompts(self)
        finally:
            loaded = self.models._clip is not None
            if loaded:
                self.models.release_clip()
                mm.cleanup_models_gc()
                mm.soft_empty_cache()
            self.models = None
        prompts = prompts and bool(s.samples.prompts)  # with none, only the negative: not worth a mention
        done = " and ".join(x for x in (f"{len(todo)} captions" if todo else "", "the sample prompts" if prompts else "") if x)
        if done:
            logging.info("[ZenTrainer] encoded %s in %.0f s%s", done, time.monotonic() - started,
                         "; text encoder released" if loaded else "")
        else:
            logging.info("[ZenTrainer] reusing cached encodings: %d captions%s", len(captions),
                         " and the sample prompts" if self._samples is not None and s.samples.prompts else "")

    def _drop_text_encoder(self) -> None:
        """Captions are encoded into the dataset cache and the sample prompts at on_start: past
        that the text encoder is never used, so don't hold it in RAM for the whole run (a few
        GB for most models, tens for the big VLM encoders)."""
        import comfy.model_management as mm

        if self.models._clip is None:  # never loaded (everything was cached)
            return
        self.models.release_clip()
        mm.cleanup_models_gc()
        mm.soft_empty_cache()
        logging.info("[ZenTrainer] text encoder released: captions and sample prompts are encoded")

    @property
    def headroom(self) -> int:
        """Bytes of VRAM kept free beside the (partly) loaded model: the spec's, or 8 GB plus
        room for the dataset's longest clip. Only the first load uses it: then _tighten measures."""
        if self.spec.memory.vram_headroom > 0:
            return int(self.spec.memory.vram_headroom * 1024 ** 3)
        tokens = 0
        for smp in getattr(getattr(self, "dataset", None), "samples", [])[:2000]:
            lat = smp.latent
            if lat.ndim == 4:  # (C, T, h, w): a video clip; images keep the flat default
                tokens = max(tokens, lat.shape[1] * lat.shape[2] * lat.shape[3] // 4)
        return AUTO_OFFLOAD_HEADROOM + max(0, tokens - HEADROOM_TOKENS) * HEADROOM_PER_TOKEN

    def _auto_offload(self, patcher) -> None:
        """Offloading off means the whole base model sits in VRAM. When it can't (its weights
        alone leave too little room for the LoRA, optimizer and activations), turn offloading
        on rather than fail at step one: the run is slower, not broken."""
        m = self.spec.memory
        if m.offloading or not torch.cuda.is_available():
            return
        weights = patcher.model_size()
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        if weights > total - self.headroom:
            m.offloading = True
            gb = 1024 ** 3
            logging.info("[ZenTrainer] weight offloading on: the model is %.1f GB on a %.1f GB card", weights / gb, total / gb)
            self._status("loading", message=f"Offloading weights: the model ({weights / gb:.0f} GB) doesn't fit beside training in {total / gb:.0f} GB")

    def _offload_skip(self) -> None:
        """Kept (un-checkpointed) last blocks trade VRAM for speed, but with weights offloaded
        that VRAM holds weights instead, and is worth as much: measured on Krea 2 int8 at 1024 px,
        16 GB card, keeping 6 blocks cost 2 GB of weights on the card for no faster steps.
        Remember when the spec asked for "auto" so if _tighten() later fits 100% of weights on the
        GPU, remaining free VRAM can un-checkpoint last blocks automatically."""
        m = self.spec.memory
        self._want_keep_auto = m.grad_checkpoint_skip == "auto"
        if m.offloading and m.gradient_checkpointing and m.grad_checkpoint_skip != 0:
            if m.grad_checkpoint_skip != "auto":
                logging.info("[ZenTrainer] keep last blocks %d -> 0: with weights offloaded, that VRAM holds weights instead", m.grad_checkpoint_skip)
            m.grad_checkpoint_skip = 0

    def enter_training(self) -> None:
        """Load for training: everything else out of VRAM, model in train mode."""
        import comfy.model_management as mm

        patcher = self.models.patcher
        ours = [lm for lm in mm.current_loaded_models if lm.model is patcher]
        if self.spec.memory.offloading:
            from .memory.offload import watch_pins

            watch_pins(True)  # before loading: ComfyUI pins the offloaded weights as it loads them
            if not getattr(self, "_own_ram", False) and torch.cuda.is_available():
                from .memory.offload import own_ram

                self._own_ram = True  # once: what loads later is already in RAM
                n, size = own_ram(patcher.model.diffusion_model)
                if n:
                    logging.info("[ZenTrainer] the model was in a file mapping CUDA can't pin: %d weights (%.1f GB) "
                                 "copied to RAM, so ComfyUI pins the offloaded ones", n, size / 1024 ** 3)
            # everything else out, then as much of the model as fits beside training stays in
            # VRAM; only the rest streams. (Asking for "all the memory" here, as before, left a
            # weight budget of nothing: every layer crossed PCIe twice a step.)
            mm.free_memory(1e30, self.device, keep_loaded=ours)
            # back from samples, the cache is in the sampler's fragments: weights loaded between
            # them left too little room for the step that fit before (Krea 2 int8: out of VRAM on
            # the first step after every sample pass, until the retries ran out)
            torch.cuda.empty_cache()
            logging.info("[ZenTrainer] keeping %.1f GB of VRAM free for training beside the model", self.headroom / 1024 ** 3)
            if torch.cuda.is_available():
                # measured after the others left: setup() measured the card as it found it, and what
                # free_memory gave back is above that cap, so the load runs out a few MB short with
                # the card nearly empty (4.4 GB allowed of 16 GB, 10.8 GB free)
                self._card()
            mm.load_models_gpu([patcher], memory_required=self.headroom, force_full_load=False)
            self._fit_weights()
            self._keep_small_resident()
            self._pin_offloaded()
            if not getattr(self, "_first_resident", None):
                self._first_resident = patcher.loaded_size()  # the safe estimate's load, to return to
        else:
            mm.free_memory(1e30, self.device, keep_loaded=ours)  # out first: the cap below is measured after
            torch.cuda.empty_cache()
            if torch.cuda.is_available():
                self._card()  # the same, on the card as this load finds it
            mm.load_models_gpu([patcher], memory_required=1e20, force_full_load=True)
        patcher.model.requires_grad_(False)
        patcher.model.train()
        patcher.pre_run()
        self.network.inject(patcher)
        if hasattr(self, "optimizer"):
            optim.set_mode(self.optimizer, training=True)
        mm.in_training = True
        _comfy_compiler(False)
        if self.spec.memory.offloading:
            from .memory.offload import guard_backward, overlap

            overlap(True)
            guard_backward(True)
        if getattr(self, "_compiled", 0):
            torch.compiler.set_stance("force_eager" if getattr(self, "_keep_settle", 0) else "default")
        self._recompile_if_moved("reloaded for training, e.g. after samples")

    def enter_inference(self) -> None:
        import comfy.model_management as mm

        mm.in_training = False
        from .memory.offload import guard_backward, overlap, watch_pins

        overlap(False)
        guard_backward(False)
        watch_pins(False)  # samples load models of their own: ComfyUI's streams as they are
        # the compiler stays off for samples too: models that drive it from their own forward
        # (MiniMax H3's malloc graphs) abort the process on a partly offloaded, LoRA-wrapped
        # model. It's back to the launch setting when the run ends.
        optim.set_mode(self.optimizer, training=False)
        self.models.patcher.model.eval()
        if getattr(self, "face_id", None) is not None:
            self.face_id.restore_vae()
        if getattr(self, "_compiled", 0):
            # samples run the compiled blocks eager: no grads and other shapes would only add
            # graphs, and inference may take kernels dynamo can't trace (MOSS int8's Sage
            # attention: "RuntimeError when making fake tensor call", the run's first sample)
            torch.compiler.set_stance("force_eager")

    def exit_inference(self) -> None:
        # sampling may have loaded the VAE/text encoder and pushed the model out
        self.enter_training()

    # ---- the loop --------------------------------------------------------------

    def loop(self) -> str:
        from .kernels.compile import compiled_frame_count

        total = self.spec.optim.steps
        auto_vram = self._auto_vram()
        self._peak = 0  # the most VRAM PyTorch held during training steps (callbacks reset its own counter)
        self._peak_has_face_id = False
        self._warm = 0
        self._times = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        while self.step < total:
            self._handle_commands()
            t0 = time.perf_counter()
            res = getattr(self, "_res_seen", 0)  # a profiled step: counted as the resolution it's at
            if getattr(self, "_profile_next", False):
                self._profile_next = False
                self._profiled_step()
            else:
                final = getattr(self, "_final_stage", None) or (self.spec.dataset.resolution, self.dataset, self.batches)
                res, ds, batches = self._stage() if getattr(self, "_stages", None) else final
                if res > getattr(self, "_res_seen", 0):
                    if getattr(self, "_res_seen", 0):
                        self._new_resolution(res)
                    self._res_seen = res
                self.dataset, self.batches = ds, batches
                self._step_had_face_id = False
                self._in_oom_retry = True
                try:
                    # A new graph can take minutes even late in a trial. Counting it as a slow
                    # step can undo a good fit, move the weights back and force another compile.
                    measure = (auto_vram and self._warm < TIGHTEN_AT[-1] + TRIAL_LONGEST
                               and not getattr(self, "_keep_settle", 0))
                    if measure:
                        frames = compiled_frame_count() if self._compiled else None
                        ts = time.perf_counter()
                    self._train_step()
                    if measure and (frames is None or compiled_frame_count() == frames):
                        timing = (self._warm, time.perf_counter() - ts, getattr(self, "_step_key", None))
                        self._times = (self._times + [timing])[-24:]
                    self._backoffs = 0  # the retries count in a row: a long run's sample passes don't use them up
                    self._keep_backoffs = 0
                except torch.OutOfMemoryError as e:
                    self._in_oom_retry = False
                    if not self._back_off(e):
                        raise
                    continue  # that step again, with fewer weights on the card
                finally:
                    self._in_oom_retry = False
                    self.dataset = final[1]  # validation and samples use the run's own resolution
            if torch.cuda.is_available():
                step_peak = torch.cuda.max_memory_reserved()
                had_fid = bool(getattr(self, "_step_had_face_id", False))
                if step_peak > self._peak:
                    self._peak = step_peak
                    self._peak_has_face_id = had_fid
                elif had_fid and step_peak >= self._peak:
                    self._peak_has_face_id = True
                self._step_had_face_id = False
                self._warm += 1
                trial = getattr(self, "_trial", None)
                if trial and self._warm >= trial["at"] + TRIAL_STEPS[1]:
                    self._judge()
                if self._warm in TIGHTEN_AT:
                    self._tighten()
                if getattr(self, "_keep_auto", False):
                    self._keep_step(res)
            self.last_step_seconds = time.perf_counter() - t0
            self.train_seconds += self.last_step_seconds
            self.step += 1
            self.progress.update_absolute(self.step)  # also raises on ComfyUI interrupt
            for cb in self.callbacks:
                cb.on_step(self)
        return "done"

    def _reseed_batches(self) -> None:
        """A resume's shuffle: every resolution's batches from this step on (each stage kept its own
        order: reseeding only the run's own left a lower stage replaying its start)."""
        self.batches.reseed(self.spec.seed + self.step)
        for _, res, _, b in getattr(self, "_stages", []):
            b.reseed(self.spec.seed + res + self.step)

    def epoch_at(self, step: int) -> int:
        """The pass through the dataset step `step` (1 = the first) is in, in the run's own resolution's
        batches: from the step, so it only goes up. Each resolution stage keeps its own batches, and
        while a change blends a step takes either: their own counts would jump between the two."""
        final = getattr(self, "_final_stage", None)
        per = (final[2] if final else self.batches).per_epoch
        return (step - 1) // max(1, per) + 1 if step > 0 else 0

    def _stage(self):
        """(resolution, dataset, batches) for this step: the stage the run is in, or while a change
        blends, the next one with a probability that rises across the blend (seeded by the step,
        so a resume picks the same)."""
        if not self._stages:
            return self._final_stage
        f = self.step / max(1, self.spec.optim.steps)
        bounds = [u for u, _, _, _ in self._stages]
        levels = [(r, ds, b) for _, r, ds, b in self._stages] + [self._final_stage]
        k = sum(1 for u in bounds if f >= u)
        blend = self.spec.dataset.stage_blend
        if k and blend > 0 and f < bounds[k - 1] + blend:
            if random.Random(self.spec.seed * 1000003 + self.step).random() >= (f - bounds[k - 1]) / blend:
                k -= 1
        return levels[k]

    def _new_resolution(self, res: int) -> None:
        """A higher resolution needs more room for activations: the weights go back to where the
        first load put them, and the VRAM fit measures again from there."""
        logging.info("[ZenTrainer] now training at %d px", res)
        if getattr(self, "_keep_auto", False):
            self._unhook_kept()
            if getattr(self, "_compiled", 0):
                self._ckpt.keep(0)
            else:
                self._kept(0)  # more tokens a block: measured again
            self._keep_warm, self._keep_cost = 0, {}
            self.__dict__.pop("_keep_ceiling", None)
            self._sparseid_pre_backoff = None
            self._arm_eager_keep_probe()
            # and from a new peak: the lower stage's (its kept blocks with it) left the higher one
            # no room at all (Krea 2: 24.8 GB of 25.8 at 1024, none kept)
            self._peak = 0
            self._peak_has_face_id = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # the lower stage's cached reservations, or the peak keeps them
                torch.cuda.reset_peak_memory_stats()
        if not self._auto_vram() or not getattr(self, "_first_resident", None):
            return
        self._trial = None
        self.__dict__.pop("_ceiling", None)
        self.__dict__.pop("_save_attn_off", None)
        self._disable_free_vram()
        self._resident = self._first_resident
        self._fit_weights()
        self._recompile_if_moved("a new resolution")
        self._resident = None
        self._warm = self._peak = 0
        self._peak_has_face_id = False
        self._times = []  # step times are by warm step, which starts again
        torch.cuda.reset_peak_memory_stats()

    def _recompile_if_moved(self, why: str = "") -> None:
        if getattr(self, "_compiled", 0):
            from .kernels.compile import reset_if_moved

            dm = self.models.patcher.model.diffusion_model
            self._residency = reset_if_moved(dm, getattr(self, "_residency", None), why, getattr(self, "step", 0))

    def _auto_vram(self) -> bool:
        m = self.spec.memory
        return m.offloading and m.vram_headroom <= 0 and torch.cuda.is_available()

    def _fit_weights(self) -> None:
        """Bring the weights on the card to the measured target (after a reload: ComfyUI sizes
        it by its own reserves, which _tighten has replaced)."""
        target = getattr(self, "_resident", None)
        if not target or not self._auto_vram():
            return
        patcher = self.models.patcher
        have = patcher.loaded_size()
        if have < target - 64 * 1024 ** 2:
            torch.cuda.empty_cache()  # into clean space, as _tighten
            patcher.partially_load(self.device, target - have)
            self._keep_small_resident()
        elif have > target + 64 * 1024 ** 2:
            patcher.partially_unload(patcher.offload_device, have - target)
            self._keep_small_resident()
            self._pin_offloaded()  # what came off the card is plain RAM again

    def _keep_small_resident(self) -> None:
        """Keep tiny offloaded modules (norms, q/k norms, biases <= 256 KB) on the GPU so they
        never stall async weight streaming (see offload.py)."""
        if not self.spec.memory.offloading or not torch.cuda.is_available():
            return
        from .memory.offload import keep_small_resident

        n, size = keep_small_resident(self.models.patcher)
        if n:
            logging.info("[ZenTrainer] kept %d small modules (%.1f MB) on the GPU so they don't stall streaming",
                         n, size / 1024 ** 2)

    def _pin_offloaded(self) -> None:
        """Pinned copies of offloaded weights ComfyUI couldn't pin in place (see offload.py)."""
        if not self.spec.memory.offloading or not torch.cuda.is_available():
            return
        from .memory.offload import pin_offloaded

        from .memory.offload import pin_state

        dm = self.models.patcher.model.diffusion_model
        n, size = pin_offloaded(dm)
        if n:
            logging.info("[ZenTrainer] pinned copies of %d offloaded weights (%.1f GB): they copy to the GPU without "
                         "blocking, under the previous layer's compute", n, size / 1024 ** 3)
        # checked after every load, samples included: ComfyUI takes pins back for other models or
        # under RAM pressure, and what isn't pinned is slow to copy and can be swapped out
        offloaded, loose = pin_state(dm)
        gb = 1024 ** 3
        if loose and loose != getattr(self, "_loose", 0):
            logging.warning("[ZenTrainer] %.1f of the %.1f GB of offloaded weights aren't pinned: they copy to the GPU "
                            "slower and the system can swap them out. Free some RAM, or train a smaller build of the "
                            "model (an int8 one) so less is offloaded", loose / gb, offloaded / gb)
        elif offloaded and not loose and getattr(self, "_loose", None) != 0:
            logging.info("[ZenTrainer] all %.1f GB of offloaded weights are pinned", offloaded / gb)
        self._loose = loose

    def _card(self) -> tuple[int, int]:
        """(the card's VRAM, what the CUDA context, the desktop and other processes hold of it): the
        rest is this process's. On Windows the NVIDIA driver doesn't run out past the card, it spills
        into system RAM ("shared GPU memory"), many times slower, and the out-of-VRAM back-off would
        never fire: so there PyTorch's allocator is capped at the rest, and a step that would spill
        runs out instead, before the driver is asked. The run's end lifts it to the card itself
        (PyTorch keeps a cap once set). Linux drivers have no such fallback: a step there runs out
        by itself."""
        free, total = vram.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        our_own = _ours_outside_torch(self.device)  # staged weights: VRAM on the card, not in torch's allocator
        others = max(0, total - free - reserved - our_own)
        if os.name == "nt" and self.device.type == "cuda":
            allowed = total - others
            gb = 1024 ** 3
            model = self.models.patcher.model_size()
            # with weights offloaded the model isn't meant to fit: the cap is what makes a step run out
            if not self.spec.memory.offloading and allowed < model + 256 * 1024 ** 2:
                # The measurement says we may not even hold the weights. Either something else really
                # owns the card, or what looks foreign is our own staging that this API can't report:
                # capping then fails the load for the wrong reason, so let the allocator decide and say
                # so (an actual shortage still raises OutOfMemoryError, a few lines later).
                allowed = total
                logging.warning("[ZenTrainer] the VRAM measurement allows %.2f GB but the model alone is %.2f GB "
                                "(%.2f free right now, %.2f ours in torch, %.2f ours elsewhere): not capping this "
                                "load — if the card really is short it will run out of VRAM instead",
                                (total - others) / gb, model / gb, free / gb, reserved / gb, our_own / gb)
            torch.cuda.set_per_process_memory_fraction(allowed / total, self.device)
            self._capped = True
            logging.info("[ZenTrainer] VRAM cap: %.2f GB of %.2f free right now, %.2f ours in torch, %.2f ours "
                         "staged elsewhere, %.2f held by others -> this process may use %.2f GB",
                         free / gb, total / gb, reserved / gb, our_own / gb, others / gb, allowed / gb)
        return total, others

    def _tighten(self) -> None:
        """With weights offloaded, everything training wasn't seen to use (bar a margin) holds
        model weights: fewer of them cross PCIe each step. The peak counts PyTorch's whole
        reservation (weights on the card, LoRA, optimizer, activations, and its cache): fitting on
        what tensors alone took left too little for the cache when shapes change step to step
        (Krea 2 int8, 16 GB card: two out-of-VRAM steps, settling barely higher). The rest of the
        card is the CUDA context, the desktop and other processes."""
        if not self._auto_vram():
            return
        torch.cuda.empty_cache()  # the weights go into clean space, not between cached fragments
        total, others = self._card()
        spare = total - others - self._peak - TIGHTEN_MARGIN
        patcher = self.models.patcher
        have = patcher.loaded_size()
        target = min(patcher.model_size(), have + spare, getattr(self, "_ceiling", 1 << 62))
        if target - have < 256 * 1024 ** 2:
            self._maybe_use_free_vram(spare)
            return
        gb = 1024 ** 3
        self._trial = {"at": self._warm, "prev": have, "before": list(getattr(self, "_times", [])),
                       "retries": torch.cuda.memory_stats().get("num_alloc_retries", 0)}
        self._resident = target
        self._fit_weights()
        self._recompile_if_moved("the VRAM fit loading more")
        now = patcher.loaded_size()
        logging.info("[ZenTrainer] training peaked at %.1f GB of %.1f: model on the card %.1f -> %.1f of %.1f GB",
                     self._peak / gb, (total - others) / gb, have / gb, now / gb, patcher.model_size() / gb)
        self._peak = 0  # the next pass measures with these weights in
        self._peak_has_face_id = False
        torch.cuda.reset_peak_memory_stats()
        self._maybe_use_free_vram(spare - max(0, now - have))

    def _face_id_gpu_reserve(self) -> int:
        """Extra VRAM to keep free for GPU SparseID: full reserve before a crop has run in the
        current peak window, and a 50% floor afterward so a small face crop on a smaller bucket
        never lets auto un-checkpointing eat the headroom needed by a larger close-up crop."""
        fid = getattr(self, "face_id", None)
        reserve = fid.gpu_reserve_bytes() if fid is not None and hasattr(fid, "gpu_reserve_bytes") else 0
        if reserve <= 0:
            return 0
        return reserve // 2 if getattr(self, "_peak_has_face_id", False) else reserve

    def _can_free_vram_for_sparseid(self) -> bool:
        """True when inside the loop's OOM retry handler and _back_off() can reclaim VRAM from
        auto un-checkpointed blocks or attention-saving checkpoints (without offloading weights)."""
        if not getattr(self, "_in_oom_retry", False):
            return False
        ck = getattr(self, "_ckpt", None)
        if ck is None:
            return False
        if getattr(self, "_keep_auto", False) and ck.kept > 0 and getattr(self, "_keep_backoffs", 0) < TIGHTEN_RETRIES:
            return True
        if (getattr(ck, "saving_attention", False)
                and getattr(ck, "set_save_attention", None) is not None
                and getattr(self, "_backoffs", 0) < TIGHTEN_RETRIES):
            return True
        return False

    def _snapshot_for_sparseid_backoff(self) -> None:
        """Remember pre-backoff checkpointing savings on the first SparseID OOM so they can be
        restored intact if GPU SparseID still fails and ends up falling back to CPU."""
        if getattr(self, "_sparseid_pre_backoff", None) is not None:
            return
        ck = getattr(self, "_ckpt", None)
        if ck is None:
            return
        self._sparseid_pre_backoff = (
            int(getattr(ck, "kept", 0)),
            getattr(self, "_keep_ceiling", None),
            bool(getattr(ck, "saving_attention", False)),
            bool(getattr(self, "_save_attn_off", False)),
        )

    def _restore_after_sparseid_cpu_fallback(self) -> None:
        """Undo checkpointing backoffs that were only tried for GPU SparseID once SparseID falls
        back to CPU, so the run doesn't lose both GPU SparseID and its checkpointing savings."""
        snap = getattr(self, "_sparseid_pre_backoff", None)
        self._sparseid_pre_backoff = None
        if snap is None:
            return
        ck = getattr(self, "_ckpt", None)
        if ck is None:
            return
        kept, ceiling, save_attn, save_attn_off = snap
        if ceiling is None:
            self.__dict__.pop("_keep_ceiling", None)
        else:
            self._keep_ceiling = ceiling
        self._save_attn_off = save_attn_off
        if getattr(self, "_keep_auto", False) and kept != getattr(ck, "kept", 0):
            if getattr(self, "_compiled", 0):
                ck.keep(kept)
            else:
                self._kept(kept)
        if (save_attn != getattr(ck, "saving_attention", False)
                and getattr(ck, "set_save_attention", None) is not None):
            if ck.set_save_attention(save_attn) and getattr(self, "_compiled", 0):
                torch._dynamo.reset()
        logging.info(
            "[ZenTrainer] SparseID fell back to CPU; restored checkpointing savings "
            "(blocks un-checkpointed=%d, save_attention=%s)",
            getattr(ck, "kept", 0),
            bool(getattr(ck, "saving_attention", False)),
        )

    def _maybe_use_free_vram(self, spare: int | None = None) -> None:
        """Once _tighten() has loaded 100% of weights onto the GPU, use remaining free VRAM for
        selective attention checkpointing (checkpoint_save="attention") and auto un-checkpointing
        (grad_checkpoint_skip="auto"): saving attention buys ~6-15% for 1-2 GB before un-checkpointing
        whole blocks."""
        ck = getattr(self, "_ckpt", None)
        if ck is None or not ck.all or not torch.cuda.is_available():
            return
        patcher = self.models.patcher
        if getattr(patcher.model, "model_lowvram", False) or patcher.loaded_size() < patcher.model_size() - 1024:
            return
        spec = getattr(self, "spec", None)
        want_attn = spec is not None and spec.memory.checkpoint_save == "attention"
        eff_spare = None if spare is None else spare - self._face_id_gpu_reserve()
        if (want_attn and not getattr(ck, "saving_attention", False)
                and not getattr(self, "_save_attn_off", False)
                and (eff_spare is None or eff_spare >= 1024 ** 3)
                and getattr(ck, "set_save_attention", None) is not None):
            if ck.set_save_attention(True):
                if getattr(self, "_compiled", 0):
                    torch._dynamo.reset()
                logging.info("[ZenTrainer] all model weights fit on the GPU: keeping attention outputs in checkpoints")
        if getattr(self, "_want_keep_auto", False) and not getattr(self, "_keep_auto", False):
            ck.allow_keep = True
            self._keep_auto = True
            self._keep_warm = 0
            self._keep_cost = {}
            self.__dict__.pop("_keep_ceiling", None)
            self._arm_eager_keep_probe(defer=True)  # _keep_step runs in this same iteration before any forward under it
            logging.info("[ZenTrainer] all model weights fit on the GPU: free VRAM will keep last blocks un-checkpointed")

    def _disable_free_vram(self) -> None:
        """Undo dynamic free-VRAM checkpointing before weights move back off the GPU."""
        self._sparseid_pre_backoff = None
        ck = getattr(self, "_ckpt", None)
        if getattr(self, "_keep_settle", 0):
            self._finish_eager_settle()
        if getattr(self, "_keep_auto", False):
            self._unhook_kept()
            if ck is not None:
                ck.keep(0)
                ck.allow_keep = False
            self._keep_auto = False
        if ck is not None and getattr(ck, "saving_attention", False) and getattr(ck, "set_save_attention", None) is not None:
            if ck.set_save_attention(False) and getattr(self, "_compiled", 0):
                torch._dynamo.reset()

    def _judge(self) -> None:
        """Keep the last fit only if it didn't slow the steps (see TRIAL_STEPS)."""
        trial = self._trial
        after = [t for t in getattr(self, "_times", []) if t[0] >= trial["at"] + TRIAL_STEPS[0]]
        ratio = trial_ratio(trial["before"], after)
        retries = torch.cuda.memory_stats().get("num_alloc_retries", 0) - trial["retries"]
        if ratio is None and not retries and self._warm < trial["at"] + TRIAL_LONGEST:
            return  # no step shaped like one before the fit yet: judge on a later step
        self._trial = None
        slower = ratio is not None and ratio > TRIAL_SLOWER
        gb = 1024 ** 3
        if not slower and not retries:
            if ratio is not None:
                logging.info("[ZenTrainer] with more of the model on the card: steps %+.0f%% (same-shaped steps)", (ratio - 1) * 100)
            return
        patcher = self.models.patcher
        have = patcher.loaded_size()
        self._disable_free_vram()
        self._resident = self._ceiling = trial["prev"]
        self._fit_weights()
        self._recompile_if_moved("the VRAM fit going back")
        why = f"{retries} allocator retries (the card ran too full)" if retries else f"same-shaped steps {(ratio - 1) * 100:+.0f}%"
        logging.info("[ZenTrainer] more of the model on the card was slower (%s): back to %.1f GB from %.1f, and no higher",
                     why, trial["prev"] / gb, have / gb)

    def _keep_step(self, res: int) -> None:
        """A step done, for the kept blocks' fit (memory.grad_checkpoint_skip "auto"): only steps at
        the highest resolution so far count. While a stage change blends, the lower one's steps peak
        lower, and fitting on them kept more blocks than the higher one holds (Krea 2, 768 -> 1024:
        out of VRAM at 10 kept, 1.6 GB each)."""
        if hasattr(self, "_keep_step_cost"):
            self._keep_step_cost.clear()
        if getattr(self, "_keep_defer", False):
            self._keep_defer = False
            return
        if res < getattr(self, "_res_seen", 0):
            return
        # The compiled layout is settled for this resolution. Its measurement hooks are gone,
        # so fitting again would change graphs on stale costs. OOM recovery can still drop blocks.
        if getattr(self, "_compiled", 0) and not getattr(self, "_keep_settle", 0):
            return
        self._keep_warm = getattr(self, "_keep_warm", 0) + 1
        if self._keep_warm in KEEP_AT or getattr(self, "_keep_settle", 0):
            self._fit_kept()

    def _kept(self, n: int) -> int:
        """The last n blocks un-checkpointed (memory.grad_checkpoint_skip "auto"), each measured
        while it runs that way: what it still holds after its forward is what it keeps for backward.
        Sums across multiple forwards within one step (e.g. batch_size > 1 with split caption
        lengths or objective.preserve, where all forwards' activations stay alive until backward)."""
        ck = self._ckpt
        hooks = getattr(self, "_keep_hooks", None)
        if hooks is None:
            self._keep_cost: dict[int, int] = {}
            self._keep_step_cost: dict[int, int] = {}
            hooks = self._keep_hooks = []
            for i, b in enumerate(ck.all):
                def pre(mod, args, i=i):
                    if torch.is_grad_enabled() and not hasattr(mod, "org_forward"):
                        mod._zt_mem = torch.cuda.memory_allocated()

                def post(mod, args, out, i=i):
                    m0 = mod.__dict__.pop("_zt_mem", None)
                    if m0 is not None:
                        delta = max(0, torch.cuda.memory_allocated() - m0)
                        step_cost = getattr(self, "_keep_step_cost", None)
                        if step_cost is not None:
                            step_cost[i] = step_cost.get(i, 0) + delta
                            self._keep_cost[i] = max(self._keep_cost.get(i, 0), step_cost[i])
                        else:
                            self._keep_cost[i] = max(self._keep_cost.get(i, 0), delta)

                hooks += [b.register_forward_pre_hook(pre), b.register_forward_hook(post)]
        return ck.keep(n)

    def _unhook_kept(self) -> None:
        for h in getattr(self, "_keep_hooks", None) or []:
            h.remove()
        self._keep_hooks = None
        self._keep_step_cost = {}

    def _arm_eager_keep_probe(self, defer: bool = False) -> None:
        """When compile_blocks and grad_checkpoint_skip='auto' are both on, speed-run the kept
        block count while eager before torch.compile builds any graphs:
          - stage 1 (step 1): 1 main block un-checkpointed -> measure per-step cost and jump to `want`
          - stage 2+ (up to 3 eager steps): verify `want` fits without OOM (binary-searching
            eagerly if it does instead of locking a low ceiling), top up from the real measured
            peak if room remains, unhook, and turn compile on once settled."""
        if not (getattr(self, "_keep_auto", False) and getattr(self, "_compiled", 0)):
            return
        self._kept(1)
        self._keep_settle = 1
        self._keep_defer = defer
        torch.compiler.set_stance("force_eager")

    def _finish_eager_settle(self) -> None:
        self._unhook_kept()
        self._keep_settle = 0
        self._keep_defer = False
        torch.compiler.set_stance("default")

    def _bucket_scale(self) -> float:
        """Ratio of the active stage's largest bucket (batch * spatial * temporal volume) to the
        current step's, at least 1.0, so a one-shot un-checkpoint jump leaves room for larger or
        fuller buckets (e.g. step 1 landing on a 1-image bucket when batch_size=2)."""
        import math

        buckets = getattr(self, "_step_buckets", None) or getattr(getattr(self, "dataset", None), "buckets", None)
        cur_shape = getattr(self, "_step_sample_shape", None)
        if cur_shape is None:
            key = getattr(self, "_step_key", None)
            cur_shape = key[0][0] if key else None
        if not buckets or not cur_shape:
            return 1.0
        cur_vol = cur_shape[0] * math.prod(cur_shape[2:]) if len(cur_shape) >= 4 else 0
        bs = max(1, getattr(getattr(self, "batches", None), "batch_size", cur_shape[0] if cur_shape else 1))
        max_vol = max((min(bs, len(idxs)) * math.prod(s[1:]) for s, idxs in buckets.items()
                       if isinstance(s, tuple) and len(s) >= 3 and all(isinstance(d, int) for d in s[1:]) and idxs),
                      default=0)
        if cur_vol <= 0 or max_vol <= cur_vol:
            return 1.0
        return max_vol / cur_vol

    def _fit_kept(self) -> None:
        """Keep as many last blocks un-checkpointed as the measured spare VRAM holds (see KEEP_AT)."""
        ck = self._ckpt
        settle = getattr(self, "_keep_settle", 0)
        if self._keep_warm == KEEP_AT[0] and not settle and getattr(self, "_keep_ceiling", len(ck.all)) > 0:
            self._kept(1)  # the probe: next steps measure what a kept block holds
        else:
            raw_cost = max(getattr(self, "_keep_cost", {}).values(), default=0)
            if raw_cost <= 0:
                if settle:
                    # Probe block had no measurable activation cost (e.g. excluded by network.blocks):
                    # leave eager stance so compile proceeds cleanly.
                    self._finish_eager_settle()
                return
            scale = self._bucket_scale()
            cost = raw_cost * scale * KEEP_SAFETY
            torch.cuda.empty_cache()
            total, others = self._card()
            # already-kept blocks grow with the largest bucket too, not just newly added ones;
            # keep room for GPU SparseID whenever this peak window hasn't included a SparseID crop.
            spare = (total - others - self._peak - TIGHTEN_MARGIN - self._face_id_gpu_reserve()
                     - ck.kept * raw_cost * (scale - 1.0) * KEEP_SAFETY)
            ceiling = getattr(self, "_keep_ceiling", len(ck.all))
            # During the pre-compile eager settle, jump straight to `want` instead of doubling
            # 1->2->4->8->16->32 across 6 recompile waves.
            cap = ceiling if settle else min(ceiling, 2 * ck.kept)
            want = max(0, min(cap, ck.kept + int(spare // cost)))
            moved = want != ck.kept
            if moved:
                was = ck.kept
                if settle:
                    ck.keep(want)  # the probe already registered its hooks
                else:
                    self._kept(want)
                gb = 1024 ** 3
                tag = ", pre-compile probe" if settle == 1 else ", pre-compile settle" if settle else ""
                logging.info("[ZenTrainer] training peaked at %.1f GB of %.1f: blocks un-checkpointed %d -> %d "
                             "of %d (%.2f GB each%s)", self._peak / gb, (total - others) / gb, was, want, len(ck.all),
                             cost / gb, tag)
            if settle:
                # Verify any upward move eagerly (at most 3 settle steps) before compiling once;
                # once settled (didn't move, reached full/ceiling, or hit 0), finish and compile.
                if ck.kept > 0 and (settle == 1 or (moved and settle < 3 and ck.kept < ceiling)):
                    self._keep_settle = settle + 1
                else:
                    self._finish_eager_settle()
        self._peak = 0
        self._peak_has_face_id = False
        torch.cuda.reset_peak_memory_stats()

    def _back_off_kept(self) -> bool:
        """An out-of-VRAM step with blocks kept: the margin's worth of them checkpointed again, and
        never more kept than that."""
        ck = getattr(self, "_ckpt", None)
        if not getattr(self, "_keep_auto", False) or not ck or not ck.kept:
            return False
        if hasattr(self, "_keep_step_cost"):
            self._keep_step_cost.clear()
        cost = max(getattr(self, "_keep_cost", {}).values(), default=0) * KEEP_SAFETY
        drop = max(1, -(-TIGHTEN_MARGIN // int(cost))) if cost > 0 else ck.kept
        was = ck.kept
        attempt = max(getattr(self, "_keep_backoffs", 0), getattr(self, "_backoffs", 0))
        if attempt >= TIGHTEN_RETRIES - 1:  # the last retry: none kept, all checkpointed
            drop = was
        elif attempt:  # the margin's worth wasn't enough: half of them, not one more
            drop = max(drop, (was + 1) // 2)
        target = max(0, was - drop)
        settle = getattr(self, "_keep_settle", 0)
        new_kept = ck.keep(target) if (settle or getattr(self, "_compiled", 0)) else self._kept(target)
        # During eager settle, `was` is what OOMed so cap just below `was` (was - 1) rather than
        # locking at the halved `target`: if `target` succeeds with GBs to spare, the next eager
        # step steps cleanly into (target, was - 1] instead of leaving VRAM unused.
        self._keep_ceiling = min(getattr(self, "_keep_ceiling", len(ck.all)), was - 1) if settle else new_kept
        if settle and target == 0:
            # Nothing left to keep: stop eager settling and compile fully checkpointed.
            self._finish_eager_settle()
        logging.warning("[ZenTrainer] out of VRAM: blocks un-checkpointed %d -> %d, retrying the step", was, ck.kept)
        return True

    def _back_off(self, e: BaseException) -> bool:
        """A step ran out of VRAM (a bigger bucket than the first steps saw, say): drop kept
        blocks first, then selective attention saving, then take the margin's worth of weights off
        the card, never go above that again, and retry the step."""
        from .memory.offload import clear_recompute_weights

        clear_recompute_weights()
        from_sparseid = bool(getattr(self, "_oom_from_sparseid", False))
        self._oom_from_sparseid = False
        if not from_sparseid:
            # An unrelated DiT OOM requires these lower settings — never roll them back if SparseID later uses CPU.
            self._sparseid_pre_backoff = None
        if getattr(self, "_keep_backoffs", 0) < TIGHTEN_RETRIES and self._back_off_kept():
            import comfy.model_management as mm

            _release_frames(e)
            del e
            self.optimizer.zero_grad(set_to_none=True)
            self._keep_backoffs = getattr(self, "_keep_backoffs", 0) + 1
            mm.soft_empty_cache()
            self._peak = 0
            self._peak_has_face_id = False
            torch.cuda.reset_peak_memory_stats()
            return True
        if getattr(self, "_backoffs", 0) >= TIGHTEN_RETRIES:
            return False
        ck = getattr(self, "_ckpt", None)
        if (ck is not None and getattr(ck, "saving_attention", False)
                and getattr(ck, "set_save_attention", None) is not None and ck.set_save_attention(False)):
            import comfy.model_management as mm

            self._save_attn_off = True
            _release_frames(e)
            del e
            self.optimizer.zero_grad(set_to_none=True)
            self._backoffs = getattr(self, "_backoffs", 0) + 1
            if getattr(self, "_compiled", 0):
                torch._dynamo.reset()
            mm.soft_empty_cache()
            self._peak = 0
            self._peak_has_face_id = False
            torch.cuda.reset_peak_memory_stats()
            logging.warning("[ZenTrainer] out of VRAM: checkpoints keeping nothing instead of attention, retrying the step")
            return True
        if not self._auto_vram():
            return False
        import comfy.model_management as mm

        _release_frames(e)
        del e
        self.optimizer.zero_grad(set_to_none=True)
        self._backoffs = getattr(self, "_backoffs", 0) + 1
        if getattr(self, "_keep_auto", False):
            self._keep_auto = False
            if ck is not None:
                ck.allow_keep = False
        patcher = self.models.patcher
        have = patcher.loaded_size()
        if have <= 0:
            return False  # nothing left on the card to move off
        self._resident = self._ceiling = max(0, have - TIGHTEN_MARGIN)
        self._fit_weights()
        self._recompile_if_moved("out of VRAM: fewer weights on the card")
        mm.soft_empty_cache()
        self._peak = 0
        self._peak_has_face_id = False
        torch.cuda.reset_peak_memory_stats()
        logging.warning("[ZenTrainer] out of VRAM: model on the card %.1f -> %.1f GB, retrying the step",
                        have / 1024 ** 3, patcher.loaded_size() / 1024 ** 3)
        return True

    def _profiled_step(self) -> None:
        """One training step under torch.profiler ("profile" command): a table of where the GPU
        time went (by op, and by op + input shapes) and a Chrome trace, in the run's folder."""
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            self._train_step()
            torch.cuda.synchronize()
        out = self.store.dir(self.run_id) if self.store else Path(".")
        ka = prof.key_averages()
        table = ka.table(sort_by="cuda_time_total", row_limit=60)
        shapes = prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=40)
        (out / f"profile-step{self.step:06d}.txt").write_text(f"{table}\n\nby input shape\n{shapes}\n")
        prof.export_chrome_trace(str(out / f"profile-step{self.step:06d}.json"))
        logging.info("[ZenTrainer] profiled step %d: %s", self.step, out / f"profile-step{self.step:06d}.txt")
        from .kernels import int8_backward

        logging.info("[ZenTrainer] int8 backward paths so far: %s", dict(int8_backward.stats))

    def _train_step(self) -> None:
        s = self.spec
        ms = self.denoiser.model_sampling
        acc = s.optim.grad_accumulation_steps
        total_loss = torch.zeros((), device=self.device)
        held_sum, held_n = torch.zeros((), device=self.device), 0  # objective.preserve's losses, per micro-batch
        # where the step's time goes: data, forward, backward, optimizer, shown on the run page.
        # Timing a phase means waiting for the GPU at its end, which leaves the GPU idle while the
        # next phase's work is queued (about 5% of a step), so only every PHASES_EVERY-th step does
        timed = self.step % PHASES_EVERY == 0
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
        ph = {"data": 0.0, "forward": 0.0, "backward": 0.0, "optimizer": 0.0}
        mark = time.perf_counter()

        def lap(name):
            nonlocal mark
            if not timed:
                return
            sync()
            now = time.perf_counter()
            ph[name] += now - mark
            mark = now

        self.objective.start_step()
        from .memory.offload import clear_recompute_weights

        keys = []
        face_done = False
        face_loss_val: float | None = None
        # With grad_accumulation_steps > 1 and Prior-Latent DOP, accumulate class gradients
        # separately from subject gradients and run PCGrad projection once per optimizer step.
        priors_on = bool(getattr(self, "_prior_latents", None))
        class_grads: list[torch.Tensor | None] | None = None
        if acc > 1 and priors_on and callable(getattr(self.network, "trainable", None)):
            class_grads = [None] * len(self.network.trainable())
        try:
            for a in range(acc):
                idx = next(self.batches)
                x0, weight, shapes = self.batch(idx)
                keys.append((tuple(x0.shape), repr(shapes)))
                self._step_key = tuple(keys)  # what this step's time depends on (the auto VRAM fit's trials)
                self._step_buckets = getattr(self.dataset, "buckets", None)
                samples = getattr(self.dataset, "samples", None)
                if samples and idx and hasattr(samples[idx[0]], "latent"):
                    self._step_sample_shape = (len(idx),) + tuple(samples[idx[0]].latent.shape)
                else:
                    self._step_sample_shape = tuple(x0.shape)
                conds = [self._cond(i, x0, shapes) for i in idx]

                noise = torch.randn(x0.shape, generator=self.generator).to(self.device)
                drawn = (self.step * acc + a) * self._spread_stride  # noise levels before these (spread)
                percents = sample_percents(s.objective, len(idx), self.generator, drawn, s.seed)
                sigma = sigmas_for(ms, percents, self._shift, self._schedule).to(self.device)
                x_t = self.objective.noisy(ms, sigma, noise, x0)
                lap("data")
                if s.slider.kind == "pairs":  # each picture at its own end, from the same noise
                    total_loss += self._pair_loss(idx, x0, conds, weight, noise, sigma, x_t, percents, acc)
                    if hasattr(self, "_keep_step_cost"):
                        self._keep_step_cost.clear()
                    lap("backward")
                    continue
                if s.slider.kind:  # its own losses and backward passes (one per direction)
                    total_loss += self._slider_loss(x0, shapes, x_t, sigma, acc)
                    if hasattr(self, "_keep_step_cost"):
                        self._keep_step_cost.clear()
                    lap("backward")
                    continue

                # Base-Residual Self-Focusing: run the grad-free base pass BEFORE adapted forward
                # so autograd version counters stay untouched and spatial weights target base errors
                step_weight = weight
                if s.objective.residual_focus > 0 and self.step % 2 == 0 and x0.ndim >= 4:
                    step_weight = self._residual_focus_weight(x0, x_t, sigma, conds, weight, s.objective.residual_focus)

                # the input needs grad only for ComfyUI's per-layer offload checkpoint (see memory.py);
                # otherwise it stays grad-free so the backward ends at the first trained layer
                with self._autocast():
                    x0_pred = self.denoiser(x_t.requires_grad_(getattr(self, "_input_grad", True)), sigma, conds,
                                            self._tread(idx))
                loss = self.objective.train_loss(x_t.detach(), x0, x0_pred, sigma, step_weight, percents).mean()
                scaled = loss / acc
                if self.face_id is not None and not face_done:
                    fl, fl_val = self.face_id.loss(self, x0_pred, sigma, idx)
                    if fl is not None:
                        scaled = scaled + fl
                        face_loss_val = fl_val
                        face_done = True
                lap("forward")
                (self.scaler.scale(scaled) if self.scaler else scaled).backward()
                clear_recompute_weights()
                if hasattr(self, "_keep_step_cost"):
                    self._keep_step_cost.clear()  # backward freed this micro-batch's graph before the next one
                total_loss += loss.detach().float()
                del x0_pred, loss, scaled  # the preservation pass's graph needs the room
                held = self._preserve_loss(idx, x0, shapes, x_t, sigma, noise, acc, class_grads=class_grads)
                if hasattr(self, "_keep_step_cost"):
                    self._keep_step_cost.clear()
                if held is not None:
                    held_sum, held_n = held_sum + held, held_n + 1
                lap("backward")
        finally:
            clear_recompute_weights()

        if class_grads is not None and any(g is not None for g in class_grads):
            self._apply_pcgrad(self.network.trainable(), class_grads)
        if held_n:
            self.last_preserve_loss = held_sum / held_n  # the step's mean over its micro-batches
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
        params = self.network.trainable()
        for p in params:  # adapters may run in a lower precision than their grads
            if p.grad is not None and p.grad.dtype != p.dtype:
                p.grad = p.grad.to(p.dtype)
        clip = s.optim.max_grad_norm
        norm = torch.nn.utils.clip_grad_norm_(params, clip if clip > 0 else float("inf"))
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.step)
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        lap("optimizer")
        if timed:
            self.last_phases = {k: round(v, 4) for k, v in ph.items()}
        # the step's one wait for the GPU: its loss, grad norm and noise chart, read together
        loss_sum, grad_norm = self.objective.settle(total_loss, torch.as_tensor(norm))
        self.last_loss, self.last_grad_norm = loss_sum / acc, grad_norm
        self.last_face_id_loss = face_loss_val

    # ---- sliders (harness/slider.py) ----------------------------------------------------------------

    def _data_spec(self, ds):
        """The dataset as data.build should make it: for an image slider, each picture's partner
        (slider.pair_set) encoded beside it at its own size, as channel inputs are (pixel for pixel),
        though the run itself isn't an edit run."""
        sl = self.spec.slider
        if sl.kind != "pairs":
            return ds
        from dataclasses import replace

        return replace(ds, edit=True, edit_method="concat", control_sets=[sl.pair_set], edit_grounded=False)

    def _keep_pairs(self, ds) -> None:
        """An image slider trains on pairs only: pictures without a partner leave the batches."""
        paired = [sm.has_refs if isinstance(sm, data.DiskSample) else bool(sm.refs and sm.refs[0] is not None)
                  for sm in ds.samples]
        if not any(paired):
            raise ValueError(f"no picture in {self.spec.dataset.folder} has a partner in _controls/{self.spec.slider.pair_set}/ "
                             "(same file names): an image slider trains on pairs")
        alone = len(paired) - sum(paired)
        if alone:
            logging.warning("[ZenTrainer] image slider: %d of %d pictures have no partner in _controls/%s/ and are left out",
                            alone, len(paired), self.spec.slider.pair_set)
        ds.buckets = {k: kept for k, v in ds.buckets.items() if (kept := [i for i in v if paired[i]])}

    def _residual_focus_weight(self, x0, x_t, sigma, conds, weight, alpha: float, max_boost: float = 3.0):
        """Detector-free spatial loss weight from where the frozen base model disagrees with x0."""
        with torch.no_grad(), self.network.disabled(), self._autocast():
            x0_base = self.denoiser(x_t.detach(), sigma, conds, None).detach()
        if x0_base.shape != x0.shape:
            return weight
        diff = (x0_base.float() - x0.float()).pow(2).mean(dim=1, keepdim=True).sqrt()
        if diff.ndim == 5:
            diff = diff.mean(dim=2)
        if weight is None:
            diff = torch.nn.functional.avg_pool2d(diff, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            d_mean = diff.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            w_map = (1.0 + alpha * (diff / d_mean - 1.0).clamp_min(0.0)).clamp(1.0, max_boost)
            return (w_map / w_map.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)).squeeze(1)

        w_in = weight.float()
        spatial_3d = w_in.ndim == 3 and w_in.shape == (diff.shape[0], diff.shape[2], diff.shape[3])
        spatial_4d = w_in.ndim == 4 and w_in.shape == diff.shape
        if not (spatial_3d or spatial_4d):
            diff = torch.nn.functional.avg_pool2d(diff, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            d_mean = diff.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            w_map = (1.0 + alpha * (diff / d_mean - 1.0).clamp_min(0.0)).clamp(1.0, max_boost)
            w_map = (w_map / w_map.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)).squeeze(1)
            eff = w_in * w_map
            return eff / eff.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

        # Recover the [0, 1] foreground mask above unmasked_weight so masked-out regions (such as
        # watermarks) never bleed residual into border cells via the 3x3 pool, never skew d_mean,
        # and never get boosted when unmasked_weight > 0.
        m = w_in.unsqueeze(1) if spatial_3d else w_in
        spec = getattr(self, "spec", None)
        floor = float(spec.dataset.unmasked_weight) if spec is not None else 0.0
        if 0.0 < floor < 1.0:
            fg = ((m - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        else:
            fg = m.clamp(0.0, 1.0)
        fg_sum = fg.sum(dim=(2, 3), keepdim=True)
        has_fg = fg_sum > 1e-6
        pooled_fg = torch.nn.functional.avg_pool2d(fg, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        diff = torch.nn.functional.avg_pool2d(diff * fg, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        diff = diff / pooled_fg.clamp_min(1e-6)
        d_mean = ((diff * fg).sum(dim=(2, 3), keepdim=True) / fg_sum.clamp_min(1e-6)).clamp_min(1e-6)
        boost = (1.0 + alpha * (diff / d_mean - 1.0).clamp_min(0.0)).clamp(1.0, max_boost)
        w_map = torch.where(has_fg, 1.0 + fg * (boost - 1.0), torch.ones_like(boost))
        if spatial_3d:
            w_map = w_map.squeeze(1)
        eff = w_in * w_map
        return eff / eff.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

    def _pair_loss(self, idx, x0, conds, weight, noise, sigma, x_t, percents, acc: int) -> torch.Tensor:
        """An image slider's micro-batch: the dataset's pictures and their partners from the same
        noise at the same noise level, the LoRA at +1 towards one end and -1 towards the other, each
        the objective's own loss (a backward each, inside its strength). Returns the loss, detached,
        averaged over the two."""
        if self.streams.multi:
            raise ValueError("image sliders are for still-image models for now (this one trains several streams)")
        model = self.models.patcher.model
        partner = torch.stack([self.dataset.samples[i].refs[0] for i in idx]).to(self.device, torch.float32)
        x0_other = model.process_latent_in(partner)
        x_other = self.objective.noisy(self.denoiser.model_sampling, sigma, noise, x0_other)
        own = 1.0 if self.spec.slider.dataset_end == "positive" else -1.0
        total = torch.zeros((), device=self.device)
        for strength, xt, target in ((own, x_t, x0), (-own, x_other, x0_other)):
            with self.network.at_strength(strength):
                with self._autocast():
                    pred = self.denoiser(xt.requires_grad_(getattr(self, "_input_grad", True)), sigma, conds, None)
                loss = self.objective.train_loss(xt.detach(), target, pred, sigma, weight, percents).mean()
                scaled = loss / (acc * 2)
                (self.scaler.scale(scaled) if self.scaler else scaled).backward()
            total += loss.detach().float() / 2
        return total

    def _slider_prompts(self) -> dict[str, str]:
        sl = self.spec.slider
        out = {"positive": sl.positive, "neutral": sl.neutral, "negative": sl.negative}
        out.update({f"anchor{k}": a for k, a in enumerate(a for a in sl.anchors if a.strip())})
        return out

    def _encode_texts(self, prompts: dict[str, str]) -> dict:
        """Prompts' text encodings, through the captions' text cache."""
        texts = data.TextCache(self.cache_dir, self.encoder_id)
        out = {}
        with torch.no_grad():
            for name, text in prompts.items():
                cond = texts.get(text)
                if cond is None:
                    clip = self.models.clip
                    cond = data._to_cpu(clip.encode_from_tokens_scheduled(clip.tokenize(text)))
                    texts.put(text, cond)
                out[name] = cond
        return out

    def _slider_cond(self, name: str, x0: torch.Tensor, shapes) -> dict:
        key = (name, tuple(x0.shape[1:]))
        if key not in self._slider_conds:
            with torch.no_grad():
                self._slider_conds[key] = self.denoiser.prepare(self._slider_text[name], x0[:1], self.device, shapes)
        return self._slider_conds[key]

    def _autocast(self):
        """A training forward's autocast. Without its cast cache: a micro-batch can run the model more
        than once in one region (ComfyUI runs each picture's conditioning apart), and a cached cast of
        a trained weight then skips the cast the checkpoint's recompute does again, which a block
        keeping attention (memory.checkpoint_save) can't replay. Each forward casts the adapters'
        weights itself; they're small."""
        return torch.autocast(self.device.type, dtype=self.train_dtype, enabled=self.train_dtype != torch.float32,
                              cache_enabled=False)

    def _slider_loss(self, x0: torch.Tensor, shapes, x_t: torch.Tensor, sigma: torch.Tensor, acc: int) -> torch.Tensor:
        """A text slider's micro-batch: the base model's predictions (strength 0, no grad) make the
        targets; then the LoRA trains at +1 (and -1) on the neutral prompt, a backward each, inside
        its strength (gradient checkpointing recomputes the forward during the backward). Returns
        the loss, detached, averaged over the directions."""
        from . import slider

        sl, n = self.spec.slider, x0.shape[0]
        autocast = self._autocast
        cond = {k: [self._slider_cond(k, x0, shapes)] * n for k in self._slider_text}
        anchors = [k for k in cond if k.startswith("anchor")]
        with torch.no_grad(), self.network.at_strength(0.0), autocast():
            base = {k: self.denoiser(x_t, sigma, cond[k], None).float() for k in cond}
        plus, minus = slider.text_targets(self.spec.objective.target, x_t, sigma, base["positive"], base["neutral"],
                                          base["negative"], sl.guidance)
        directions = [(1.0, plus), (-1.0, minus)] if sl.directions == "both" else [(1.0, plus)]
        total = torch.zeros((), device=self.device)
        for strength, target in directions:
            with self.network.at_strength(strength):
                with autocast():
                    pred = self.denoiser(x_t.requires_grad_(getattr(self, "_input_grad", True)), sigma, cond["neutral"], None)
                loss = self.objective.loss(x_t.detach(), target, pred, sigma).mean()
                for a in anchors:  # what the slider should leave alone, at either end
                    with autocast():
                        held = self.denoiser(x_t, sigma, cond[a], None)
                    loss = loss + sl.anchor_weight * self.objective.loss(x_t.detach(), base[a], held, sigma).mean() / len(anchors)
                scaled = loss / (acc * len(directions))
                (self.scaler.scale(scaled) if self.scaler else scaled).backward()
            total += loss.detach().float() / len(directions)
        return total

    def _tread(self, idx: list[int]) -> dict | None:
        """TREAD's block replacements for this step: only on a video clip, only for models whose
        blocks take the replace hook with a sequence layout (MiniMax H3)."""
        share = self.spec.memory.tread
        if share <= 0 or any(self.dataset.samples[i].latent.ndim != 4 or self.dataset.samples[i].latent.shape[1] < 2 for i in idx):
            return None
        if self.spec.memory.tread_steps < 1.0 and torch.rand((), generator=self.generator).item() >= self.spec.memory.tread_steps:
            return None  # a whole step: keeps the LoRA working on the unrouted model it'll be used on
        dm = self.models.patcher.model.diffusion_model
        if "minimax" not in type(dm).__module__.lower() or not hasattr(dm, "blocks"):
            return None
        from .memory.tread import patches

        p = patches(len(dm.blocks), share, self.generator)
        return {"patches_replace": {"dit": p}} if p else None

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor | None, list | None]:
        """The model-ready x0 for these samples, its loss weights (masks; for a multi-stream
        model also which part is the picture) and, for a multi-stream model, the stream shapes
        its conds need. See streams.py."""
        model = self.models.patcher.model
        latent = torch.stack([self.dataset.samples[i].latent for i in idx]).to(self.device, torch.float32)
        weight = self._mask_weight(idx, latent) if self.spec.dataset.masked_loss else None
        audio = [self.dataset.samples[i].audio for i in idx]
        packed = self.streams.pack(latent, weight, audio if any(a is not None for a in audio) else None)
        if packed is None:
            return model.process_latent_in(latent), weight, None
        model.latent_shapes = packed.shapes  # how the sampler leaves it: process_latent_in reads it
        return model.process_latent_in(packed.x0), packed.weight, packed.shapes

    def _mask_weight(self, idx: list[int], x0: torch.Tensor) -> torch.Tensor | None:
        """(B, h, w) loss weights: mask where present, 1 elsewhere; the unmasked area
        keeps `unmasked_weight` (0 = ignore it entirely)."""
        masks = [self.dataset.samples[i].mask for i in idx]
        if all(m is None for m in masks):
            return None
        floor = self.spec.dataset.unmasked_weight
        hw = x0.shape[-2:]
        w = torch.stack([m if m is not None else torch.ones(hw) for m in masks]).to(x0.device)
        return floor + (1.0 - floor) * w

    @contextlib.contextmanager
    def held_out(self):
        """batch() and fixed_cond() on the validation dataset (validation.dataset), with its own
        prepared conds: caption numbers are per dataset. Without one, the training set as always."""
        if self.val_dataset is None:
            yield
            return
        ds, conds = self.dataset, self._conds
        self.dataset, self._conds = self.val_dataset, self._val_conds
        try:
            yield
        finally:
            self.dataset, self._conds = ds, conds

    def fixed_cond(self, i: int, x0: torch.Tensor, shapes: list | None = None) -> dict:
        """A sample's own caption, prepared; never dropped out (validation uses this)."""
        sample = self.dataset.samples[i]
        return self._prepared(i, sample.caption, x0, shapes)

    def _prepared(self, i: int, cap: int, x0: torch.Tensor, shapes: list | None, keep: tuple | None = None) -> dict:
        """A caption's processed conds for sample i's shape; an edit pair's carry its own input
        picture, so those are kept per sample. `keep`: which channel inputs this step keeps (None:
        all)."""
        sample = self.dataset.samples[i]
        pairs = self.spec.slider.kind == "pairs"  # an image slider's partner is the other end, not an input
        own = (sample.refs and not pairs) or sample.cond is not None or self.concat_inputs
        key = (cap, tuple(sample.latent.shape), i if own else None, keep)
        # a disk dataset's pairs (thousands, each its own): made each step, never all kept on the GPU
        passing = own and isinstance(sample, data.DiskSample)
        if passing or key not in self._conds:
            cond = self.dataset.conditionings[cap]
            if sample.cond is not None:  # grounded: the encoder saw this image's inputs
                empty = cap == self.dataset.empty_caption and sample.cond_empty is not None
                cond = sample.cond_empty if empty else sample.cond
            if self.concat_inputs:  # channel inputs: every call carries them, zeros where missing or left out
                from .data.edit import with_concat

                cond = with_concat(cond, self._concat(sample, keep))
            elif sample.refs and not pairs:
                from .data.edit import with_refs

                cond = with_refs(cond, sample.refs, self.edit_method)
            with torch.no_grad():
                prepared = self.denoiser.prepare(cond, x0[:1], self.device, shapes)
            if passing:
                return prepared
            self._conds[key] = prepared
        return self._conds[key]

    def _classes(self) -> tuple[str, ...]:
        """objective.preserve's class words."""
        return tuple(w.strip() for w in self.spec.objective.preserve.split(",") if w.strip())

    def _build_prior_latents(self) -> None:
        """Sample (or load cached) independent generic class latents from the frozen base model once
        before training for Sparse Prior-Latent DOP (objective.preserve_prior). Generated under
        torch.no_grad() (never inference_mode) so they feed training cleanly."""
        import hashlib
        import json
        import pickle

        import comfy.model_management as mm
        import comfy.sample

        if self.streams.multi:
            raise ValueError("objective.preserve_prior is for still-image models (multi-stream/video isn't supported)")
        s = self.spec
        sa = s.samples
        classes = tuple(dict.fromkeys(self._classes()))
        n = int(s.objective.preserve_prior)
        res = int(s.dataset.resolution)
        steps = len(sa.sigmas) - 1 if sa.sigmas else int(sa.steps)
        sigmas = (torch.tensor(sa.sigmas, dtype=torch.float32) if sa.sigmas
                  else node_sigmas(sa.scheduler, sa.scheduler_options, steps, res, res))
        scheduler = sa.scheduler if sigmas is None else "simple"  # KSampler checks the name even with sigmas

        vae = self.models.vae
        comp = int(vae.spacial_compression_encode())
        t_lat = 1 if int(getattr(vae, "latent_dim", 2)) == 3 else 0
        train_lf = self.models.patcher.model.latent_format
        train_channels = int(train_lf.latent_channels)

        key_parts = [
            s.model.kind, s.model.ckpt_name, s.model.unet_name, s.model.unet_weight_dtype,
            s.model.clip_name, s.model.clip_type, s.model.vae_name,
            type(train_lf).__name__, comp, train_channels, t_lat,
            s.network.base_lora, s.network.base_strength,
            sa.model_name, sa.model_weight_dtype, sa.turbo_lora, sa.turbo_strength,
            list(classes), res, n, steps, sa.cfg, sa.sampler, sa.scheduler, list(sa.sigmas), s.seed,
        ] + ([sa.scheduler_options] if sa.scheduler_options else [])
        key = hashlib.sha1(json.dumps(key_parts, default=str).encode()).hexdigest()[:20]
        cache_path = self.cache_dir / f"prior_{key}.pt"
        if cache_path.is_file():
            loaded = None
            try:
                loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
            except (OSError, RuntimeError, ValueError, EOFError, TypeError, pickle.UnpicklingError) as e:
                logging.warning("[ZenTrainer] Prior-Latent DOP: unreadable cache %s (%s); rebuilding", cache_path.name, e)
            if isinstance(loaded, dict) and all(
                w in loaded and isinstance(loaded[w], list) and len(loaded[w]) == n
                and all(isinstance(t, torch.Tensor) for t in loaded[w])
                for w in classes
            ):
                self._prior_latents = {w: [t.to(torch.bfloat16) for t in loaded[w]] for w in classes}
                logging.info("[ZenTrainer] Prior-Latent DOP: reused %d cached base latents per class (%s)",
                             n, ", ".join(classes))
                return
            if loaded is not None:
                logging.warning("[ZenTrainer] Prior-Latent DOP: invalid cache layout in %s; rebuilding", cache_path.name)

        # Mirror the sampling model (e.g. a turbo model or turbo_lora) because sa.steps/cfg/sigmas
        # are tuned for it; sampling the raw training base at turbo steps/cfg produces under-converged latents.
        train_name = s.model.unet_name if s.model.kind == "split" else s.model.ckpt_name
        same_sample_model = (bool(sa.model_name) and sa.model_name == train_name
                             and (s.model.kind != "split" or sa.model_weight_dtype == s.model.unet_weight_dtype))
        alt = None
        if sa.model_name and not same_sample_model:
            import comfy.sd
            import folder_paths

            if s.model.kind == "split":
                opts = {}
                if sa.model_weight_dtype.startswith("fp8_e4m3fn"):
                    opts["dtype"] = torch.float8_e4m3fn
                elif sa.model_weight_dtype == "fp8_e5m2":
                    opts["dtype"] = torch.float8_e5m2
                path = folder_paths.get_full_path_or_raise("diffusion_models", sa.model_name)
                alt = comfy.sd.load_diffusion_model(path, model_options=opts)
            else:
                path = folder_paths.get_full_path_or_raise("checkpoints", sa.model_name)
                alt = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=False)[0]
            patcher = alt
            # Mirror the frozen sampling stack (base_lora + turbo_lora) without the trained adapter.
            if s.network.base_lora:
                import comfy.utils

                base_sd = comfy.utils.load_torch_file(
                    folder_paths.get_full_path_or_raise("loras", s.network.base_lora), safe_load=True)
                patcher, _ = comfy.sd.load_lora_for_models(patcher, None, base_sd, s.network.base_strength, 0)
            if sa.turbo_lora and sa.turbo_strength:
                import comfy.utils

                turbo_sd = comfy.utils.load_torch_file(
                    folder_paths.get_full_path_or_raise("loras", sa.turbo_lora), safe_load=True)
                patcher, _ = comfy.sd.load_lora_for_models(patcher, None, turbo_sd, sa.turbo_strength, 0)
        else:
            patcher = self.models.patcher

        channels = int(patcher.model.latent_format.latent_channels)
        ds = self.dataset
        index = {c: i for i, c in enumerate(ds.captions)}
        neg = ds.conditionings[ds.empty_caption]

        self._status("loading", message=f"sampling {n * len(classes)} base prior latents for DOP…")
        mm.load_models_gpu([patcher], memory_required=self.headroom if s.memory.offloading else 1e20,
                           force_full_load=not s.memory.offloading)
        patcher.model.eval()
        out: dict[str, list[torch.Tensor]] = {w: [] for w in classes}
        assist_prev = getattr(self.network, "assist", True)
        turbo_prev = getattr(self.network, "turbo", 0.0)
        try:
            if alt is None:
                self.network.assist = False
                self.network.turbo = sa.turbo_strength
            ctx = contextlib.nullcontext() if alt is not None else self.network.disabled()
            with torch.no_grad(), ctx, quiet_reloads():
                for ci, word in enumerate(classes):
                    pos = ds.conditionings[index[data.plain_class(word)]]
                    for k in range(n):
                        seed = int(s.seed) + 10000 + ci * 1000 + k
                        lat = torch.zeros([1, channels] + ([t_lat] if t_lat else []) + [res // comp, res // comp])
                        lat = comfy.sample.fix_empty_latent_channels(patcher, lat)
                        noise = comfy.sample.prepare_noise(lat, seed)
                        with torch.autocast(self.device.type, dtype=self.train_dtype,
                                            enabled=self.train_dtype != torch.float32):
                            sampled = comfy.sample.sample(
                                patcher, noise, steps, sa.cfg, sa.sampler, scheduler,
                                pos, neg, lat, sigmas=sigmas, seed=seed, disable_pbar=True,
                            )
                        out[word].append(sampled[0].detach().to("cpu", torch.bfloat16).clone())
        finally:
            if alt is not None:
                mm.unload_model_and_clones(patcher)
                del patcher, alt
                mm.cleanup_models_gc()
                mm.soft_empty_cache()
            else:
                self.network.assist = assist_prev
                self.network.turbo = turbo_prev
        self._prior_latents = out
        tmp = cache_path.with_suffix(".pt.tmp")
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(out, tmp)
            tmp.replace(cache_path)
        except (OSError, RuntimeError) as e:
            logging.warning("[ZenTrainer] Prior-Latent DOP: couldn't write cache %s (%s); continuing in memory",
                            cache_path.name, e)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        logging.info("[ZenTrainer] Prior-Latent DOP: sampled %d base latents per class (%s) at %d px%s",
                     n, ", ".join(classes), res, f" via {sa.model_name}" if (sa.model_name and not same_sample_model) else "")

    def _prior_cond(self, word: str, x0: torch.Tensor, shapes: list | None) -> dict:
        key = (word, tuple(x0.shape[1:]))
        if key not in self._prior_conds:
            ds = self.dataset
            index = getattr(ds, "_class_index", None)
            if index is None:
                index = ds._class_index = {c: n for n, c in enumerate(ds.captions)}
            cond = ds.conditionings[index[data.plain_class(word)]]
            with torch.no_grad():
                self._prior_conds[key] = self.denoiser.prepare(cond, x0[:1], self.device, shapes)
        return self._prior_conds[key]

    def _preserve_cond(self, i: int, x0: torch.Tensor, shapes: list | None, plain: bool = False) -> dict | None:
        """One of sample i's captions with a class word in the trigger's place (objective.preserve),
        or with `plain` the class word's plain prompt, prepared; None for a sample that brings its
        own encoding (a grounded or H3 one)."""
        sample = self.dataset.samples[i]
        if sample.cond is not None:
            return None
        ds = self.dataset
        index = getattr(ds, "_class_index", None)
        if index is None:  # caption text -> its index, per dataset (each stage has its own)
            index = ds._class_index = {c: n for n, c in enumerate(ds.captions)}
        word = random.choice(self._classes())
        if plain:
            return self._prepared(i, index[data.plain_class(word)], x0, shapes)
        cap = random.choice(sample.variants) if len(sample.variants) > 1 else sample.caption
        trigger = ds.triggers[i] if ds.triggers else self.spec.dataset.trigger
        return self._prepared(i, index[data.as_class(ds.captions[cap], trigger, word)], x0, shapes)

    @staticmethod
    def _apply_pcgrad(trainable: list[torch.nn.Parameter], class_grads: list[torch.Tensor | None]) -> None:
        """Project each parameter's accumulated subject gradient (`p.grad`) off the conflicting
        component of its accumulated class gradient (`gc`) on device (zero host syncs), then sum."""
        with torch.no_grad():
            for p, gc in zip(trainable, class_grads):
                if gc is None:
                    continue
                gi = p.grad
                if gi is None:
                    p.grad = gc.to(p.dtype)
                    continue
                gi_f, gc_f = gi.float(), gc.float()
                dot = (gi_f * gc_f).sum()
                coeff = dot.clamp_max(0.0) / (gc_f * gc_f).sum().clamp_min(1e-12)
                p.grad = (gi_f - coeff * gc_f + gc_f).to(p.dtype)

    def _preserve_loss(self, idx: list, x0: torch.Tensor, shapes: list | None, x_t: torch.Tensor,
                       sigma: torch.Tensor, noise: torch.Tensor, acc: int,
                       class_grads: list[torch.Tensor | None] | None = None) -> torch.Tensor | None:
        """objective.preserve: the same noisy pictures with a class word for the trigger, the base
        model's prediction (adapter zeroed) the target for the adapter's own; backward run here.
        Its own forward without TREAD, so the target is the whole model's. When preserve_prior > 0,
        runs instead on independent cached base-model class latents across all configured scheduler
        levels (or [0.05, 0.90) on continuous schedules) so the base model's target never sees the
        subject's face at mid/low noise."""
        s = self.spec.objective
        if not s.preserve.strip() or self.step % s.preserve_every:
            return None
        priors = getattr(self, "_prior_latents", None)
        if priors:
            ms = self.denoiser.model_sampling
            words = [random.choice(self._classes()) for _ in idx]
            raw = torch.stack([random.choice(priors[w]) for w in words]).to(self.device, torch.float32)
            x0_p = self.models.patcher.model.process_latent_in(raw)
            if self._schedule is not None:
                percents = torch.rand(len(idx), generator=self.generator)
            else:
                percents = 0.05 + torch.rand(len(idx), generator=self.generator) * 0.85
            sigma = sigmas_for(ms, percents, self._shift, self._schedule).to(self.device)
            noise_p = torch.randn(x0_p.shape, generator=self.generator).to(self.device)
            x_t = self.objective.noisy(ms, sigma, noise_p, x0_p).detach()
            conds = [self._prior_cond(w, x0_p, shapes) for w in words]
        else:
            plain = s.preserve_plain > 0 and random.random() < s.preserve_plain
            conds = [self._preserve_cond(i, x0, shapes, plain) for i in idx]
            if any(c is None for c in conds):
                return None
            if plain:
                ms = self.denoiser.model_sampling
                percents = torch.rand(len(idx), generator=self.generator) * 0.3  # percent 0 = full noise
                sigma = sigmas_for(ms, percents, self._shift, self._schedule).to(self.device)
                x_t = self.objective.noisy(ms, sigma, noise, x0)
            x_t = x_t.detach()
        with torch.no_grad(), self.network.disabled(), self._autocast():
            target = self.denoiser(x_t, sigma, conds, None)
        # Prior-Latent DOP uses per-tensor PCGrad orthogonal projection so class preservation never
        # cancels out non-conflicting subject identity gradients.
        saved_g = None
        trainable = None
        if priors and callable(getattr(self.network, "trainable", None)):
            trainable = self.network.trainable()
            saved_g = [p.grad for p in trainable]
            for p in trainable:
                p.grad = None
        with self._autocast():
            pred = self.denoiser(x_t.requires_grad_(getattr(self, "_input_grad", True)), sigma, conds, None)
        loss = torch.nn.functional.mse_loss(pred.float(), target.float())
        scaled = loss * s.preserve_weight / acc
        (self.scaler.scale(scaled) if self.scaler else scaled).backward()
        if saved_g is not None and trainable is not None:
            if class_grads is not None:
                # Defer PCGrad until all micro-batches finish so earlier class grads never pollute
                # the subject gradient accumulator.
                with torch.no_grad():
                    for k, (p, gi) in enumerate(zip(trainable, saved_g)):
                        gc = p.grad
                        if gc is not None:
                            class_grads[k] = gc if class_grads[k] is None else class_grads[k] + gc
                        p.grad = gi
            else:
                step_gc = [p.grad for p in trainable]
                for p, gi in zip(trainable, saved_g):
                    p.grad = gi
                self._apply_pcgrad(trainable, step_gc)
        return loss.detach().float()

    def _cond(self, i: int, x0: torch.Tensor, shapes: list | None = None) -> dict:
        sample = self.dataset.samples[i]
        cap = random.choice(sample.variants) if len(sample.variants) > 1 else sample.caption
        if self.spec.dataset.caption_dropout and random.random() < self.spec.dataset.caption_dropout:
            cap = self.dataset.empty_caption  # an edit pair keeps its input picture
        keep = None
        if self.concat_inputs and self.spec.dataset.control_dropout:  # each input left out on its own
            keep = tuple(random.random() >= self.spec.dataset.control_dropout for _ in range(self.concat_inputs))
        return self._prepared(i, cap, x0, shapes, keep)

    def _concat(self, sample, keep: tuple | None) -> torch.Tensor:
        """A sample's channel inputs, processed, (1, C × inputs, h, w): zeros where it has no input
        in a set, or `keep` leaves it out."""
        model = self.models.patcher.model
        refs = sample.refs or [None] * self.concat_inputs
        parts = []
        for k, r in enumerate(refs):
            if r is None or (keep is not None and not keep[k]):
                parts.append(torch.zeros((1,) + tuple(sample.latent.shape)))
            else:
                parts.append(model.process_latent_in((r if r.ndim == 4 else r[None]).float()))
        return torch.cat(parts, dim=1)

    def _handle_commands(self) -> None:
        import comfy.model_management as mm

        self._apply(self.control.drain())
        if self.control.paused:
            self._status("paused")
            while not self.control.wait_resumed(0.5):
                mm.throw_exception_if_processing_interrupted()
                if _comfy_waiting():
                    self._park()
            self._apply(self.control.drain())  # whatever arrived while paused (set_lr, stop, ...)
            self._status("training")

    def _park(self) -> None:
        """Paused, and another ComfyUI prompt is waiting behind this run: let go of ComfyUI (its
        queue and the GPU) rather than hold them. The run stops as a stop does, saving its state,
        and the queue keeps it paused to continue from there (server/jobqueue.py, routes/runs.py
        parked). Without resume states it can't continue, so it stays paused and says so."""
        if self.spec.output.keep_states == "none":
            if not getattr(self, "_park_told", False):
                self._park_told = True
                self._status("paused", message="a ComfyUI workflow is waiting, but this run keeps no resume states "
                                               "(Output → Resume states), so pausing can't free ComfyUI: stop it, or resume")
            return
        if self.store:
            self.store.update(self.run_id, park=True)
        logging.info("[ZenTrainer] paused and a ComfyUI prompt is waiting: saving and letting go of ComfyUI")
        raise Stop("stopped")

    def _partial(self, name: str, what: str, kept: int, left_out: list) -> None:
        """Say so when a frozen adapter fits only part of this model (it was made for another build
        of it, e.g. the full H3 against a pruned one): what it does then is only partly there."""
        if not left_out:
            return
        share = len(left_out) / (kept + len(left_out))
        msg = (f"{name}: {len(left_out)} of {kept + len(left_out)} layers don't fit this model (made for another "
               f"build of it?), so {what} is only partly applied")
        logging.warning("[ZenTrainer] %s", msg)
        if share >= 0.05:
            self._status("loading", message=msg)

    def _apply(self, commands) -> None:
        tries: list[dict] = []
        for cmd in commands:
            if cmd.name == "stop":
                raise Stop("stopped")
            if cmd.name == "save":
                self.save(f"manual-step{self.step:06d}")
            elif cmd.name == "sample" and self._samples:
                if cmd.args.get("prompt"):
                    tries.append(cmd.args)  # "Try a prompt": batched below
                else:
                    self._samples.render(self)
            elif cmd.name == "profile":
                self._profile_next = True
            elif cmd.name == "set_lr":
                optim.set_lr(self.optimizer, self.scheduler, float(cmd.args["lr"]))
            elif cmd.name == "samples":  # validated by the route (spec.live_samples): from the next sample on
                self.spec.samples = dataclasses.replace(self.spec.samples, **cmd.args)
                if self._samples is not None:
                    self._samples.every = self.spec.samples.every
                logging.info("[ZenTrainer] sample settings changed: %s", cmd.args)
        if tries and self._samples:
            # manual tries in one session; ones queued while it renders join it, so the model and
            # encoder aren't swapped in and out per try. Other commands that arrive meanwhile
            # wait for the next step boundary.
            later = []

            def more():
                got = []
                for c in self.control.drain():
                    (got.append(c.args) if c.name == "sample" and c.args.get("prompt") else later.append(c))
                return got

            self._samples.render_manual(self, tries, more)
            if later:
                self._apply(later)

    # ---- outputs ---------------------------------------------------------------

    def save(self, tag: str, final: bool = False) -> str:
        import folder_paths
        import safetensors.torch

        optim.set_mode(self.optimizer, training=False)  # schedule-free: save the eval weights
        try:
            if self.ema is None:
                return self._save(tag, final, folder_paths, safetensors.torch)
            with self.ema.applied() as live:  # the LoRA file is the average; the state keeps the live weights
                return self._save(tag, final, folder_paths, safetensors.torch, live)
        finally:
            optim.set_mode(self.optimizer, training=True)

    def _save(self, tag, final, folder_paths, sft, live: dict | None = None) -> str:
        root, base = lora_root(self.spec.output.lora_dir)
        name = f"{slugify(self.spec.name)}_{self.run_id}" + ("" if final else f"_{tag}")
        folder = base / slugify(self.spec.name) if final else base / "checkpoints" / self.run_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.safetensors"
        save_as = _DTYPES[self.spec.output.save_dtype]
        weights = {k: v if k.endswith(".set_weight") else v.to(save_as) for k, v in self.network.state_dict().items()}
        if live is None and save_as.itemsize < self.network.dtype.itemsize:
            live = {k: v.detach() for k, v in self.network.params.items()}  # resume from the full weights, not the file's
        keep = self.spec.output.keep_states
        state = state_dir(self.run_id) / f"{name}.pt"
        _room_for(folder, sum(t.numel() * t.element_size() for t in weights.values()))
        # written beside it under a name ComfyUI doesn't list, flushed, then swapped in: a full disk,
        # a kill or a power cut mid-save leaves no half-written LoRA in the loras folder
        words = sorted({w for w in self.dataset.triggers if w}) if self.spec.dataset.folder_triggers else []
        meta = write_metadata(self.spec.to_dict(), self.step, words)
        safeio.write_to_path(path, lambda tmp: sft.save_file(weights, tmp, metadata=meta))
        # safetensors writes owner-only (0600); a LoRA is an output like ComfyUI's images, readable
        # by whatever else serves or syncs the folder (Docker, a share, another user's ComfyUI)
        os.chmod(path, 0o644)
        # resumable state (optimizer, schedule, step, RNG) goes outside the LoRA folders:
        # those are registered with ComfyUI, which would list a .pt there as a "LoRA"
        if keep != "none":
            state.parent.mkdir(parents=True, exist_ok=True)
            ramping = self._rewarm_from is not None and self.step < self._rewarm_from + optim.REWARM_STEPS
            # on disk, its name included, before the older states are deleted below
            safeio.write_with(state, lambda f: torch.save({
                "step": self.step, "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "rng": self.generator.get_state(),
                "train_seconds": self.train_seconds,
                **({"balance": self.objective.balance.state_dict()} if self.objective.balance is not None else {}),
                **({"live": {k: v.cpu() for k, v in live.items()}} if live is not None else {}),
                **({"ema": self.ema.state_dict()} if self.ema is not None else {}),
                **({"rewarm_from": self._rewarm_from} if ramping else {}),
            }, f), sync_dir=True)
            if keep == "latest":  # resume only ever needs the newest
                for old in state.parent.glob("*.pt"):
                    if old != state:
                        old.unlink(missing_ok=True)
        row = {"run_id": self.run_id, "step": self.step, "path": str(path), "final": final,
               "lora_name": os.path.relpath(path, root), "state": str(state) if keep != "none" else None}
        self.emit(events.CHECKPOINT, row)
        if self.store:
            self.store.append(self.run_id, "checkpoints", row)
        return str(path)

    def _status(self, status: str, message: str | None = None, **fields: Any) -> None:
        if self.sample_job and status in ("loading", "training", "sampling"):
            # setup's progress, while sampling a finished run: still just sampling, said plainly
            status, message = "sampling", f"sampling step {self.sample_job['step']}"
        self.emit(events.STATUS, {"run_id": self.run_id, "status": status, "message": message, "step": self.step})
        self.emit(events.ZENKIT_JOB, {
            "id": f"zentrainer:{self.run_id}", "name": f"Train {self.spec.name}",
            "status": {"loading": "start", "training": "progress", "paused": "progress", "sampling": "progress",
                       "done": "done"}.get(
                status, "error"),
            "current": self.step, "total": self.spec.optim.steps, "message": message or status,
            "source": "ZenTrainer",
        })
        if self.store:
            self.store.update(self.run_id, status=status, message=message, **fields)


def _room_for(folder: Path, need: int) -> None:
    """Stop with a clear message instead of a half-written file when the disk is nearly full:
    room for this save twice over (the LoRA and its training state) plus a margin."""
    import shutil

    free = shutil.disk_usage(folder).free
    if free < need * 2 + (256 << 20):
        raise RuntimeError(f"not enough disk space to save a checkpoint in {folder}: {free / 1e9:.1f} GB free. "
                           "Free some up (System → Storage) and resume from the last checkpoint")

