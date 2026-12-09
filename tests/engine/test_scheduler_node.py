"""Samples on a ComfyUI scheduler node (samples.scheduler "Ideogram4Scheduler"): sigmas made for each
sample's own size, and a clear error for a node that's missing, can't be used or lacks an input."""

import sys
import types

import pytest
import torch

from zentrainer.harness.objective import node_sigmas
from zentrainer.spec import SpecError, TrainSpec


class SizeScheduler:  # like Ideogram4Scheduler: steps, width and height, plus its own inputs
    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"steps": ("INT",), "width": ("INT",), "height": ("INT",), "mu": ("FLOAT", {"min": -2.0})},
                "optional": {"alpha": ("FLOAT", {"min": 0.0, "max": 1.0})}}

    def run(self, steps, width, height, mu, alpha=0.5):
        return (torch.linspace(1, 0, steps + 1) * (width * height / 1024**2) ** alpha + torch.tensor(mu + 1).log(),)


class ModelScheduler:  # like BasicScheduler: needs the model, which ZenTrainer doesn't pass
    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "steps": ("INT",)}}


@pytest.fixture(autouse=True)
def comfy(monkeypatch):
    samplers = types.ModuleType("comfy.samplers")
    samplers.KSampler = types.SimpleNamespace(SCHEDULERS=["normal", "simple"])
    nodes = types.ModuleType("nodes")
    nodes.NODE_CLASS_MAPPINGS = {"SizeScheduler": SizeScheduler, "ModelScheduler": ModelScheduler}
    package = types.ModuleType("comfy")
    package.samplers = samplers
    monkeypatch.setitem(sys.modules, "comfy", package)
    monkeypatch.setitem(sys.modules, "comfy.samplers", samplers)
    monkeypatch.setitem(sys.modules, "nodes", nodes)


def test_ksampler_schedulers_are_left_to_ksampler():
    assert node_sigmas("normal", {}, 12, 1024, 1024) is None


def test_a_node_makes_each_sizes_own_sigmas():
    square = node_sigmas("SizeScheduler", {"mu": 0.0, "alpha": 1.0}, 4, 1024, 1024)
    assert torch.allclose(square, torch.linspace(1, 0, 5))
    assert torch.allclose(node_sigmas("SizeScheduler", {"mu": 0.0, "alpha": 1.0}, 4, 512, 1024), square / 2)


@pytest.mark.parametrize("name, options, says", [
    ("NoSuchScheduler", {}, "neither one of ComfyUI's schedulers"),
    ("ModelScheduler", {}, "take steps, width and height"),
    ("SizeScheduler", {}, "needs samples.scheduler_options: mu"),
    ("SizeScheduler", {"mu": 1.0, "beta": 2.0}, "takes no beta"),
    ("SizeScheduler", {"mu": 1.0, "width": 512}, "takes no width"),  # each sample's size is its own
    ("SizeScheduler", {"mu": 1.0, "alpha": 2.0}, "alpha goes from 0 to 1, not 2"),
    ("SizeScheduler", {"mu": -1.0}, "gives no usable sigmas"),  # infinite, though within the node's range
])
def test_a_node_it_cant_use_says_why(name, options, says):
    with pytest.raises(ValueError, match=says):
        node_sigmas(name, options, 12, 1024, 1024)


def test_scheduler_options_are_numbers():
    base = {"model": {"ckpt_name": "m.safetensors"}, "dataset": {"folder": "x"}}
    TrainSpec.from_dict({**base, "samples": {"scheduler": "SizeScheduler", "scheduler_options": {"mu": 1.25}}})
    with pytest.raises(SpecError, match="scheduler_options are numbers"):
        TrainSpec.from_dict({**base, "samples": {"scheduler_options": {"mu": "high"}}})
