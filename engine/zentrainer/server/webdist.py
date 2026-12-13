"""Fetch the matching frontend on first visit. Registry installs already include it."""

from __future__ import annotations

import hashlib
import http.client
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WEB_DIST = ROOT / "web" / "dist"
ARCHIVE = "https://codeload.github.com/Nynxz/ZenTrainer/zip/refs/heads/web-dist"
MAX_ZIP = 32 * 1024 * 1024
why = ""  # safe to show in the browser


class FetchError(Exception):
    """A failed download or a build we can't use."""


def source_digest() -> str:
    """Also run by web-dist CI. Match source ZIPs and shallow clones without relying on Git history."""
    web = ROOT / "web"
    digest = hashlib.sha256()
    files = [p for p in web.iterdir() if p.is_file() and not p.name.startswith(".")]
    for folder in ("src", "public"):
        files.extend(p for p in (web / folder).rglob("*") if p.is_file())
    for path in sorted(files, key=lambda p: p.relative_to(web).as_posix()):
        data = path.read_bytes()
        if b"\0" not in data:  # Git for Windows can check out text files with CRLF
            data = data.replace(b"\r\n", b"\n")
        digest.update(path.relative_to(web).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def _git(*args: str) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, timeout=30,
                                env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"})
    except FileNotFoundError as e:
        raise FetchError("Git isn't on ComfyUI's PATH") from e
    except subprocess.TimeoutExpired as e:
        raise FetchError(f"git {args[0]} timed out") from e
    except OSError as e:
        raise FetchError(f"couldn't run git {args[0]}: {e.strerror}") from e
    if result.returncode:
        # Git errors can contain private paths and remote URLs with credentials.
        detail = result.stderr.decode(errors="replace").strip()
        logging.warning("[ZenTrainer] git %s: %s", args[0], re.sub(r"https?://\S+", "[remote]", detail))
        raise FetchError(f"git {args[0]} failed (exit {result.returncode}, see ComfyUI console)")
    return result.stdout


def _wanted() -> str | None:
    have = (WEB_DIST / "index.html").is_file()
    stamp = WEB_DIST / ".source"
    if have and not stamp.is_file():
        return None  # a manual build
    want = ""
    if (ROOT / ".git").exists():
        try:
            want = _git("log", "-1", "--format=%H", "--", "web").decode("ascii").strip()
            # A depth-limited fetch of web-dist alone can mark the entire repo shallow.
            shallow = ROOT / os.fsdecode(_git("rev-parse", "--git-path", "shallow").strip())
            if shallow.is_file() and want in shallow.read_text().splitlines():
                want = ""
        except FetchError as e:
            logging.warning("[ZenTrainer] %s. Checking frontend source files instead.", e)
    if not want:
        if not (ROOT / "web" / "package.json").is_file():
            return None
        want = "sha256:" + source_digest()
    return None if have and stamp.read_text().strip() == want else want


def _download(want: str) -> bytes:
    if not want.startswith("sha256:"):
        try:
            _git("fetch", "--quiet", "--depth", "1", "--no-tags", "origin", "web-dist")
            return _git("archive", "--format=zip", "FETCH_HEAD")
        except FetchError as e:
            logging.warning("[ZenTrainer] %s. Trying the official HTTPS archive.", e)
    try:
        with urllib.request.urlopen(ARCHIVE, timeout=30) as response:
            data = response.read(MAX_ZIP + 1)
    except (OSError, http.client.HTTPException) as e:
        logging.warning("[ZenTrainer] web app HTTPS download: %s", e)
        raise FetchError("HTTPS download failed. Check connectivity to codeload.github.com and the ComfyUI console") from e
    if len(data) > MAX_ZIP:
        raise FetchError("the frontend download exceeded the size limit")
    return data


def _unpack(data: bytes, want: str, new: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        # Git archive uses the root. GitHub's ZIP wraps everything in one directory.
        sources = [p for p in archive.namelist() if p == "SOURCE" or re.fullmatch(r"[^/]+/SOURCE", p)]
        if len(sources) != 1 or sum(m.file_size for m in archive.infolist()) > 4 * MAX_ZIP:
            raise FetchError("the downloaded frontend archive is invalid")
        prefix = sources[0][:-len("SOURCE")]
        source = archive.read(sources[0]).strip()
        if want.startswith("sha256:"):
            marker = prefix + "WEB_SHA256"
            if marker not in archive.namelist() or archive.read(marker).strip() != want[7:].encode():
                raise FetchError("the published build doesn't match these web files. Use a full clone or build locally")
        elif source != want.encode():
            raise FetchError(f"the published build doesn't match web/ at {want[:12]}. If you just updated, retry shortly")

        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename.removeprefix(prefix)
            if name in ("SOURCE", "WEB_SHA256"):
                continue
            if (not member.filename.startswith(prefix) or "\\" in name or ":" in name
                    or any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in name.split("/"))):
                raise FetchError("the frontend archive contains an invalid path")
            path = new / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(archive.read(member))

    index = new / "index.html"
    if not index.is_file() or not index.stat().st_size:
        raise FetchError("the downloaded frontend is missing index.html")
    for asset in re.findall(r'(?:href|src)="/zentrainer/(assets/[^"]+)"', index.read_text(encoding="utf-8")):
        if not (new / asset).is_file():
            raise FetchError("the downloaded frontend is missing an asset")
    (new / ".source").write_text(want + "\n")


def _install(data: bytes, want: str) -> None:
    # Stage on the same volume. Keep the old build until the new folder is in place.
    with tempfile.TemporaryDirectory(dir=WEB_DIST.parent, prefix=".web-") as tmp:
        new = Path(tmp) / "new"
        old = Path(tmp + "-old")  # survive cleanup if Windows also blocks restoring the backup
        new.mkdir()
        _unpack(data, want, new)
        managed = (WEB_DIST / ".source").is_file()
        if WEB_DIST.exists():
            if not managed and (WEB_DIST / "index.html").exists():
                return
            WEB_DIST.rename(old)
        try:
            new.rename(WEB_DIST)
        except OSError:
            if old.exists():
                old.rename(WEB_DIST)
            raise
        if old.exists():
            if managed:
                try:
                    shutil.rmtree(old)
                except OSError as e:
                    logging.warning("[ZenTrainer] web app installed, couldn't remove backup %s: %s", old, e)
            else:
                logging.info("[ZenTrainer] previous incomplete web folder kept at %s", old)


def ensure() -> None:
    global why
    why = ""
    try:
        want = _wanted()
        if not want:
            if not (WEB_DIST / "index.html").is_file() and (ROOT / ".git").exists():
                why = "couldn't read git history or find the web source files"
            return
        logging.info("[ZenTrainer] fetching the prebuilt web app for this version…")
        _install(_download(want), want)
    except FetchError as e:
        why = str(e)
    except (zipfile.BadZipFile, UnicodeError, NotImplementedError) as e:
        logging.warning("[ZenTrainer] invalid web archive: %s", e)
        why = "the download was incomplete or the archive couldn't be read"
    except OSError as e:
        logging.warning("[ZenTrainer] web app file error: %s", e)
        why = "couldn't read or install web/dist. Check folder permissions and the ComfyUI console"
    if why:
        logging.warning("[ZenTrainer] web app: %s", why)
    else:
        logging.info("[ZenTrainer] web app ready")
