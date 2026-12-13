"""W8A8 benchmarking keeps reports local and rejects faster settings with different outputs."""

import json
import sys
from types import SimpleNamespace

import pytest

from zt import benchmark as bench


def test_existing_report_survives_without_loading_gpu_packages(tmp_path, monkeypatch):
    out = tmp_path / "results.json"
    out.write_text("original")
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--output", str(out)])
    with pytest.raises(SystemExit, match="already exists"):
        bench.main()
    assert out.read_text() == "original"


def test_report_contains_each_shape_once(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from zentrainer.harness import kernels

    monkeypatch.setattr(kernels, "w8a8_backward", SimpleNamespace(__file__=__file__), raising=False)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(torch.version, "hip", "test")
    gpu = SimpleNamespace(name="Radeon", gcnArchName="gfx1101")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)

    def measure(m, n, k, device):
        return {"m": m, "n": n, "k": k, "pipeline_us": {"current": [5], "candidate": [4]},
                "quantize": {"rejected": []}, "gemm": {"rejected": []}, "rotation": {"rejected": []}}

    monkeypatch.setattr(bench, "_measure", measure)
    for quick, count in [(True, 1), (False, 12)]:
        out = tmp_path / f"{count}.json"
        bench._run(0, quick, out)
        report = json.loads(out.read_text())
        assert report["gpu"] == "Radeon" and report["arch"] == "gfx1101"
        assert report["planned_shapes"] == len(report["results"]) == count
        assert len({(r["m"], r["n"], r["k"]) for r in report["results"]}) == count
        assert str(tmp_path) not in out.read_text()


def test_only_exact_candidates_are_timed(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "triton.errors", SimpleNamespace(TritonError=RuntimeError))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    ref = torch.tensor([0.0, 1.0])
    out = torch.empty_like(ref)

    def launch(config):
        if config == "unsupported":
            raise RuntimeError()
        out[0] = -0.0 if config == "wrong" else 0.0
        if config != "partial":
            out[1] = ref[1]
        return config

    monkeypatch.setattr(bench, "_micros", lambda fn: {"current": 10, "fast": 8}[fn()])
    result = bench._sweep("current", ["fast", "wrong", "partial", "unsupported"], launch, {"step": (out, ref)})
    assert result["candidate"] == "fast"
    assert result["timings"][0]["us"] == [8, 8, 8]
    assert [e["config"] for e in result["rejected"]] == ["wrong", "partial", "unsupported"]
    assert result["rejected"][0]["different_bytes"] == {"step": 1}
    assert result["rejected"][1]["different_bytes"] == {"step": 4}
    with pytest.raises(RuntimeError, match="baseline"):
        bench._sweep("wrong", [], launch, {"step": (out, ref)})


def test_w8a8_pipeline_on_gpu(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    pytest.importorskip("triton")
    row = bench._measure(65, 3072, 256, torch.device("cuda", torch.cuda.current_device()))
    for stage in ("quantize", "gemm", "rotation"):
        assert row[stage]["candidate"] == row[stage]["timings"][0]["config"]
        assert any(t["config"] == row[stage]["current"] for t in row[stage]["timings"])
    for times in row["pipeline_us"].values():
        assert len(times) == 6 and min(times) > 0
