"""Time ZenTrainer's W8A8 Triton kernels with synthetic inputs in the managed ComfyUI Python."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

# MOSS ConvRot layers and the token counts used to choose the original RDNA 3 tiles.
SHAPES = [(m, n, k) for m in (2304, 4096, 4352)
          for n, k in ((3072, 3072), (9216, 3072), (16384, 3072), (3072, 8192))]


def arguments(parser) -> None:
    parser.add_argument("--quick", action="store_true", help="test one shape instead of all twelve")
    parser.add_argument("--device", type=int, metavar="N", help="GPU index (default: the managed ComfyUI's GPU)")
    parser.add_argument("--output", type=Path, metavar="FILE", help="new JSON file (default: .zentrainer/benchmarks/)")


def launch(a) -> None:
    from . import repo, ui

    python = repo.venv_python()
    if not python.is_file():
        ui.die("no managed ComfyUI yet: run `zt setup` first")
    device = repo.local().get("cuda_device", 0) if a.device is None else a.device
    cmd = [str(python), "-I", str(repo.ROOT / "cli/zt/benchmark.py"), "--device", str(device)]
    if a.quick:
        cmd.append("--quick")
    if a.output:
        cmd.extend(["--output", str(a.output)])
    subprocess.run(cmd, check=True)


def _micros(fn) -> float:
    from triton.testing import do_bench

    return round(1000 * do_bench(fn, warmup=5, rep=20, return_mode="median"), 3)


def _mismatches(outputs) -> dict[str, int]:
    import torch

    counts = {}
    for name, (out, ref) in outputs.items():
        actual, expected = out.view(torch.uint8), ref.view(torch.uint8)
        if not torch.equal(actual, expected):
            counts[name] = int(torch.count_nonzero(actual != expected).item())
    return counts


def _sweep(baseline, choices, launch, outputs) -> dict:
    """Only time configurations that reproduce every output byte of the shipping kernel."""
    import torch
    from triton.errors import TritonError

    valid = []
    rejected = []
    for config in dict.fromkeys([baseline, *choices]):
        # A partial write must not pass by inheriting the previous candidate's result.
        for out, ref in outputs.values():
            torch.bitwise_not(ref.view(torch.uint8), out=out.view(torch.uint8))
        try:
            launch(config)
            torch.cuda.synchronize()
        except TritonError as exc:
            if config == baseline:
                raise
            rejected.append({"config": config, "reason": type(exc).__name__})
            continue
        if counts := _mismatches(outputs):
            if config == baseline:
                raise RuntimeError(f"Benchmark baseline {config} differs from ZenTrainer's output")
            rejected.append({"config": config, "reason": "output mismatch", "different_bytes": counts})
            continue
        valid.append({"config": config, "us": []})

    rng = random.Random(42)
    for _ in range(3):
        rng.shuffle(valid)
        for entry in valid:
            entry["us"].append(_micros(lambda: launch(entry["config"])))
    valid.sort(key=lambda entry: median(entry["us"]))
    return {"current": baseline, "candidate": valid[0]["config"], "timings": valid, "rejected": rejected}


def _tile(config) -> tuple:
    return tuple(config.kwargs[key] for key in ("BM", "BK", "BN")) + (config.num_warps, config.num_stages)


def _measure(m: int, n: int, k: int, device) -> dict:
    import torch
    import triton
    from zentrainer.harness.kernels import w8a8_backward as wb

    grad = torch.randn((m, n), device=device, dtype=torch.bfloat16)
    grad[0].zero_()
    scale = torch.rand(n, device=device) * .001
    seed = torch.tensor([1234567], device=device, dtype=torch.int32)
    weight = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    residual = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    ref_q, ref_step = wb.quantize_rows(grad, scale, seed)
    ref_mm = wb.int8_matmul(ref_q, weight, ref_step)
    ref_y = wb.hadamard256_residual(ref_mm, residual)
    tile = _tile(wb._int8_matmul_kernel.best_config)
    q, step, mm, y = map(torch.empty_like, (ref_q, ref_step, ref_mm, ref_y))
    h16 = wb._hadamard16(device)
    groups = m * (k // 256)
    bucket = 1 << (m - 1).bit_length()

    def quantize(config):
        passes, block, warps = config
        fn = wb._quantize_rows_1pass_kernel if passes == 1 else wb._quantize_rows_kernel
        fn[(m,)](grad, scale, q, step, n, n, n, seed, BLOCK=block, num_warps=warps)

    def multiply(config):
        bm, bk, bn, warps, stages = config
        grid = (triton.cdiv(m, bm) * triton.cdiv(k, bk),)
        wb._int8_matmul_kernel.fn[grid](
            q, weight, step, mm, mm, m, n, k, bucket, n, 1, k, 1, k, 1, k, 1,
            BM=bm, BK=bk, BN=bn, GROUP=8, EVEN_N=(n % 128 == 0), EVEN_K=(k % 256 == 0),
            HAS_RES=False, num_warps=warps, num_stages=stages)

    def rotate(config):
        bg, warps = config
        wb._hadamard256_res_kernel[(triton.cdiv(groups, bg),)](
            mm, h16, residual, y, groups, HAS_RES=True, BG=bg, num_warps=warps)

    default = (2, 2048, 8) if n >= 8192 else (2, 1024, 4)
    choices = [(2, 1024, 4), (2, 2048, 8), (2, 2048, 4), (2, 4096, 8)]
    if n <= 4096:
        choices += [(1, 4096, 4), (1, 4096, 8), (1, 4096, 16)]
    qcheck = {"int8": (q, ref_q), "step": (step, ref_step)}
    mmcheck = {"product": (mm, ref_mm)}
    ycheck = {"rotated": (y, ref_y)}
    quant = _sweep(default, choices, quantize, qcheck)
    quantize(default)
    tiles = [_tile(c) for c in wb._tile_configs()]
    tiles += [(128, 64, 64, 4, 3), (128, 128, 64, 8, 3), (64, 64, 64, 4, 2)]
    gemm = _sweep(tile, tiles, multiply, mmcheck)
    multiply(tile)
    rotation = _sweep((4, 4), [(2, 2), (4, 2), (8, 4), (8, 8)], rotate, ycheck)

    def pipeline(key):
        quantize(quant[key])
        multiply(gemm[key])
        rotate(rotation[key])

    # Individual wins needn't add up. Remeasure the chain in alternating order.
    times = {"current": [], "candidate": []}
    for i in range(6):
        for key in (times if i % 2 == 0 else reversed(times)):
            pipeline(key)
            if counts := _mismatches(qcheck | mmcheck | ycheck):
                raise RuntimeError(f"Output mismatch in {key} pipeline (different bytes {counts})")
            times[key].append(_micros(lambda: pipeline(key)))
    return {"m": m, "n": n, "k": k, "quantize": quant, "gemm": gemm, "rotation": rotation,
            "pipeline_us": times}


def _run(device_index: int, quick: bool, output: Path) -> None:
    try:
        import torch
        import triton
    except ImportError as e:
        sys.exit(f"Benchmark needs PyTorch and Triton in the ComfyUI environment ({e}). Check `zt doctor`.")
    if not torch.cuda.is_available():
        sys.exit("No GPU visible to PyTorch. Check your CUDA or ROCm installation with `zt doctor`.")
    if not 0 <= device_index < torch.cuda.device_count():
        sys.exit(f"No GPU {device_index}. Choose --device from 0 to {torch.cuda.device_count() - 1}.")

    from zentrainer.harness.kernels import w8a8_backward as wb

    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "") if torch.version.hip else f"sm_{props.major}{props.minor}"
    shapes = SHAPES[:1] if quick else SHAPES
    report = {
        "version": 1, "gpu": props.name, "arch": arch,
        "os": platform.system(), "torch": torch.__version__, "hip": torch.version.hip,
        "cuda": torch.version.cuda, "triton": triton.__version__,
        "kernel_sha256": hashlib.sha256(Path(wb.__file__).read_bytes()).hexdigest(),
        "mode": "eager Triton W8A8, bf16, ConvRot 256 with residual, preallocated buffers",
        "config_fields": {"gemm": ["BM", "BK", "BN", "warps", "stages"],
                          "quantize": ["passes", "block", "warps"], "rotation": ["groups", "warps"]},
        "planned_shapes": len(shapes), "results": [],
    }
    print(f"Triton W8A8 on {props.name} (GPU {device_index}). Use an idle GPU for reliable timings.")
    torch.manual_seed(12345)
    with output.open("x", encoding="utf-8") as f, torch.no_grad():
        for i, shape in enumerate(shapes, 1):
            print(f"[{i}/{len(shapes)}] M,N,K = {shape}", end="  ", flush=True)
            try:
                row = _measure(*shape, device)
            except torch.OutOfMemoryError:
                sys.exit("GPU out of memory. Close other GPU workloads or choose another --device.")
            times = row["pipeline_us"]
            before, after = median(times["current"]), median(times["candidate"])
            rejected = sum(len(row[key]["rejected"]) for key in ("quantize", "gemm", "rotation"))
            print(f"current {before:.1f} us, candidate {after:.1f} us, {rejected} rejected", flush=True)
            report["results"].append(row)
            f.seek(0)
            json.dump(report, f, indent=2, allow_nan=False)
            f.flush()
    print(f"Report saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    a = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = a.output or root / ".zentrainer/benchmarks" / time.strftime("w8a8-%Y%m%d-%H%M%S.json")
    if path.exists():
        sys.exit(f"Report already exists at {path}. Choose a new --output file.")
    sys.path.insert(0, str(root / "engine"))
    try:
        if not a.output:
            path.parent.mkdir(parents=True, exist_ok=True)
        # Tuning synthetic inputs must not change the tile cache used for training.
        with tempfile.TemporaryDirectory(prefix="zt-bench-", ignore_cleanup_errors=True) as cache:
            os.environ["TRITON_CACHE_DIR"] = cache
            _run(a.device if a.device is not None else 0, a.quick, path)
    except OSError as e:
        sys.exit(f"Cannot run the benchmark ({e})")


if __name__ == "__main__":
    main()
