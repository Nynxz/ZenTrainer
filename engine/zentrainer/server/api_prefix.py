"""Where ComfyUI keeps its routes: /api-prefixed since 0.50, which deprecates the plain paths.

ComfyUI 0.50 serves every route again under /api and logs a deprecation warning when a client
uses the unprefixed one. Older ComfyUI (0.41 - 0.49, still supported) has only the plain paths,
so ask the running server which it is before building a URL for it.
"""

from __future__ import annotations

import re

_MIN = (0, 50, 0)


def has_prefix() -> bool:
    try:
        from comfyui_version import __version__ as version
    except ImportError:
        version = ""
    nums = tuple(int(x) for x in re.findall(r"\d+", version)[:3])
    if nums:
        return nums >= _MIN
    try:  # a build without comfyui_version.py: the attribute the 0.50 middleware adds
        import server
        return hasattr(server, "_unprefixed_api_routes")
    except ImportError:
        return False


def prefix() -> str:
    """"/api" on ComfyUI 0.50+, "" on the older ones (their routes never had the prefix)."""
    return "/api" if has_prefix() else ""
