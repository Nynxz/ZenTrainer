"""Theme packs for the app: ZenKit's JSON format, served by the engine itself.

Sources, later wins on an id clash:
  1. engine/themes             bundled (synced from ZenKit), so no dependency on it
  2. a ComfyUI-ZenKit install  its built-ins, if present in custom_nodes
  3. <user>/zenkit/themes      the drop-in folder ZenKit also reads: one place for both
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from .api_prefix import prefix

BUNDLED = Path(__file__).resolve().parents[2] / "themes"


def _zenkit_dirs() -> list[Path]:
    import folder_paths

    out = []
    for base in folder_paths.get_folder_paths("custom_nodes"):
        try:
            entries = list(Path(base).iterdir())
        except OSError:
            continue
        for d in entries:
            if (d / "zenkit_themes_api.py").is_file() and (d / "themes").is_dir():
                out.append(d / "themes")
    return out


def theme_dirs() -> list[Path]:
    import folder_paths

    dirs = [BUNDLED, *_zenkit_dirs(), Path(folder_paths.get_user_directory()) / "zenkit" / "themes"]
    seen, out = set(), []
    for d in dirs:
        real = d.resolve()
        if real not in seen and real.is_dir():
            seen.add(real)
            out.append(real)
    return out


def _resolve_css(pack: dict, folder: Path) -> None:
    """A `css` of filename ref(s) becomes inlined CSS text; refs can't leave the folder."""
    css = pack.get("css")
    refs = css if isinstance(css, list) else [css] if isinstance(css, str) else []
    if not refs or any(isinstance(r, str) and "{" in r for r in refs):
        return
    parts = []
    for ref in refs:
        if isinstance(ref, str) and ref.strip():
            try:
                parts.append((folder / os.path.basename(ref)).read_text(encoding="utf-8"))
            except OSError:
                continue
    if parts:
        pack["css"] = "\n".join(parts)
    else:
        pack.pop("css", None)


def _packs(dirs: list[Path] | None) -> dict[str, tuple[dict, Path]]:
    """Each pack by id, with its folder: the winning source's (later wins)."""
    by_id: dict[str, tuple[dict, Path]] = {}
    for base in dirs if dirs is not None else theme_dirs():
        for folder in sorted(p for p in base.iterdir() if p.is_dir()):
            try:
                pack = json.loads((folder / "theme.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(pack, dict) and isinstance(pack.get("id"), str):
                by_id.pop(pack["id"], None)  # re-insert so order follows the winning source
                by_id[pack["id"]] = (pack, folder)
    return by_id


def list_themes(dirs: list[Path] | None = None, css: bool = True) -> list[dict]:
    """Every pack. With css=False (the app's list) a pack's CSS is left out, `has_css` saying it has
    some: a pack's fonts can be most of its size (Isotope's, ~160 KB), so the app fetches only the
    one it shows (theme_css) instead of every pack's on every load."""
    out = []
    for pack, folder in _packs(dirs).values():
        _resolve_css(pack, folder)
        if isinstance(pack.get("css"), str):
            pack["css"] = _api_urls(pack["css"])
        if not css and "css" in pack:
            pack.pop("css")
            pack["has_css"] = True
        out.append(pack)
    return sorted(out, key=lambda p: str(p.get("name", p["id"])).lower())


def theme_css(theme_id: str, dirs: list[Path] | None = None) -> str | None:
    """One pack's CSS (its files inlined), or None when it has none (or there's no such pack)."""
    found = _packs(dirs).get(theme_id)
    if found is None:
        return None
    pack, folder = found
    _resolve_css(pack, folder)
    css = pack.get("css")
    return _api_urls(css) if isinstance(css, str) and css else None


def _api_urls(css: str) -> str:
    """A pack's CSS can point at engine routes (font faces under /zentrainer/api/themes/...);
    on ComfyUI 0.50+ those live under /api too."""
    p = prefix()
    if not p or "/zentrainer/api/" not in css:
        return css
    return re.sub(r'(["\'(])/zentrainer/api/', lambda m: m.group(1) + p + "/zentrainer/api/", css)


MAX_FONT_BYTES = 5 * 1024 * 1024


def _open_font(folder: Path, name: str) -> int:
    if os.name == "nt":
        # Windows lacks dir_fd. Reject reparse points and recheck both identities after opening.
        path = folder / name
        parent, child = folder.lstat(), path.lstat()
        if (parent.st_file_attributes | child.st_file_attributes) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError("linked theme folder or font")
        fd = os.open(path, os.O_RDONLY | os.O_BINARY)
        try:
            if not os.path.samestat(parent, folder.lstat()) or not os.path.samestat(child, os.fstat(fd)):
                raise OSError("theme changed while opening font")
        except OSError:
            os.close(fd)
            raise
        return fd

    # Keep the pack open so a rename cannot redirect the font lookup.
    directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


def theme_font(theme_id: str, name: str, dirs: list[Path] | None = None) -> bytes | None:
    """Read a WOFF2 file directly inside the winning pack, without following font symlinks."""
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.woff2", name):
        return None
    found = _packs(dirs).get(theme_id)
    if found is None:
        return None
    try:
        with os.fdopen(_open_font(found[1], name), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or not 48 <= info.st_size <= MAX_FONT_BYTES:
                return None
            data = f.read(info.st_size + 1)
    except OSError:
        return None
    if len(data) != info.st_size or data[:4] != b"wOF2" or int.from_bytes(data[8:12], "big") != len(data):
        return None
    return data
