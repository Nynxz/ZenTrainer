"""Shared options for ZenTrainer's training kernels."""

import inspect


def autotune(*, configs, key):
    """Reuse tile timings across runs on Triton versions with an on-disk autotune cache."""
    import triton

    options = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}
    return triton.autotune(configs=configs, key=key, **options)
