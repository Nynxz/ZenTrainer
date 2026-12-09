"""A ComfyUI without Ideogram 4.6 loads a 4.6 file as Ideogram 4 (wrong latent scaling): the run
stops at load with a message instead of training on it. And only 4.6 trains edits."""

import pytest
import torch
from safetensors.torch import save_file

from zentrainer.harness.models import _check_ideogram46


class Ideogram4Transformer2DModel(torch.nn.Module):  # named as ComfyUI's, which is what the check reads
    pass


class Patcher:
    def __init__(self, dm):
        self.model = type("M", (), {"diffusion_model": dm})()


def _file(tmp_path, keys):
    path = tmp_path / "m.safetensors"
    save_file({k: torch.zeros(1) for k in keys}, str(path))
    return str(path)


def test_46_file_on_a_comfyui_without_46_stops(tmp_path):
    path = _file(tmp_path, ["input_proj.weight", "ref_latent_proj.weight"])
    with pytest.raises(RuntimeError, match="Ideogram 4.6"):
        _check_ideogram46(Patcher(Ideogram4Transformer2DModel()), path)


def test_ideogram4_file_loads(tmp_path):
    _check_ideogram46(Patcher(Ideogram4Transformer2DModel()), _file(tmp_path, ["input_proj.weight"]))


def test_ideogram4_pt_file_loads(tmp_path):  # ComfyUI also loads .pt state dicts, which safetensors can't open
    path = tmp_path / "m.pt"
    torch.save({"input_proj.weight": torch.zeros(1)}, path)
    _check_ideogram46(Patcher(Ideogram4Transformer2DModel()), str(path))


def test_comfyui_with_46_loads_it(tmp_path):
    dm = Ideogram4Transformer2DModel()
    dm.ref_latent_proj = None  # ComfyUI with 4.6 has the attribute (None on a 4.0 file)
    _check_ideogram46(Patcher(dm), _file(tmp_path, ["ref_latent_proj.weight"]))


def test_only_ideogram_46_trains_edits():
    from zentrainer.harness.data.edit import takes_references

    class Ideogram4:  # ComfyUI's model class, shared by 4.0 and 4.6, reads references
        def extra_conds(self, **kwargs):
            return kwargs.get("reference_latents")

    def model(ref_latent_proj):
        m = Ideogram4()
        m.diffusion_model = Ideogram4Transformer2DModel()
        m.diffusion_model.ref_latent_proj = ref_latent_proj
        return m

    assert takes_references(model(torch.nn.Linear(1, 1)))
    assert not takes_references(model(None))  # 4.0: no weights for references, it would drop them
