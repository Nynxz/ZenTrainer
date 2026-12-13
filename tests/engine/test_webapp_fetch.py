"""When the node pack fetches the prebuilt web app (server/webdist.py), offline."""

import io
import subprocess
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
from zentrainer.server import webdist


@pytest.fixture
def clone(tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "app.ts").write_text("x")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "web")
    monkeypatch.setattr(webdist, "ROOT", tmp_path)
    monkeypatch.setattr(webdist, "WEB_DIST", tmp_path / "web" / "dist")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return tmp_path / "web" / "dist", head


def test_a_clone_without_the_app_wants_its_version(clone):
    dist, head = clone
    assert webdist._wanted() == head


def test_a_fetched_app_is_replaced_only_when_web_moved_on(clone):
    dist, head = clone
    dist.mkdir()
    (dist / "index.html").write_text("<html>")
    (dist / ".source").write_text(head + "\n")
    assert webdist._wanted() is None
    (dist / ".source").write_text("0" * 40 + "\n")  # a pull moved web/ on
    assert webdist._wanted() == head


def test_a_build_of_your_own_is_left_alone(clone):
    dist, _ = clone
    dist.mkdir()
    (dist / "index.html").write_text("<html>")
    assert webdist._wanted() is None


def test_not_a_git_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(webdist, "ROOT", tmp_path)
    monkeypatch.setattr(webdist, "WEB_DIST", tmp_path / "web" / "dist")
    assert webdist._wanted() is None  # a Registry install: nothing to fetch with


def test_the_registry_pack_leaves_it_out():
    root = Path(__file__).parents[2]
    assert "engine/zentrainer/server/webdist.py" in (root / ".comfyignore").read_text().splitlines()


def test_webapp_retries_fetch_until_app_is_present(tmp_path, monkeypatch):
    import asyncio
    from zentrainer.server.routes import webapp

    dist = tmp_path / "web" / "dist"
    monkeypatch.setattr(webapp, "WEB_DIST", dist)
    monkeypatch.setattr(webapp, "_checked", False)
    monkeypatch.setattr(webapp, "_fetch", None)

    calls = 0

    def fake_ensure():
        nonlocal calls
        calls += 1
        if calls == 2:
            dist.mkdir(parents=True)
            (dist / "index.html").write_text("<html>")

    monkeypatch.setattr(webapp.webdist, "ensure", fake_ensure)

    async def two_tabs():
        await asyncio.gather(webapp._ensure_once(), webapp._ensure_once())

    asyncio.run(two_tabs())
    assert calls == 1 and webapp._checked is False  # failed fetch must not latch

    asyncio.run(webapp._ensure_once())
    assert calls == 2 and webapp._checked is True  # succeeded: now latched

    asyncio.run(webapp._ensure_once())
    assert calls == 2


def test_ensure_explains_missing_git_history(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(webdist, "ROOT", tmp_path)
    monkeypatch.setattr(webdist, "WEB_DIST", tmp_path / "web" / "dist")
    monkeypatch.setattr(webdist, "_git", lambda *a: b"")
    webdist.ensure()
    assert "git" in webdist.why


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(webdist.urllib.request, "urlopen", unexpected)
    monkeypatch.setattr(webdist, "why", "")


def github_zip(monkeypatch, source, digest=None, asset="assets/app.js"):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("ZenTrainer-web-dist/SOURCE", source)
        if digest:
            z.writestr("ZenTrainer-web-dist/WEB_SHA256", digest)
        z.writestr("ZenTrainer-web-dist/index.html", '<script src="/zentrainer/assets/app.js"></script>')
        z.writestr("ZenTrainer-web-dist/" + asset, "js")

    def download(url, timeout):
        assert url == webdist.ARCHIVE and timeout > 0
        return io.BytesIO(data.getvalue())

    monkeypatch.setattr(webdist.urllib.request, "urlopen", download)


def test_real_git_download(clone):
    dist, head = clone
    build = dist.parent.parent / "build"
    build.mkdir()
    webdist._git("init", "-b", "web-dist", str(build))
    (build / "SOURCE").write_text(head)
    (build / "index.html").write_text("built")
    webdist._git("-C", str(build), "add", "-A")
    webdist._git("-C", str(build), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "build")
    webdist._git("remote", "add", "origin", str(build))
    webdist.ensure()
    assert (dist / "index.html").read_text() == "built"
    assert webdist._wanted() is None


def test_missing_origin_uses_https(clone, monkeypatch, caplog):
    dist, head = clone
    github_zip(monkeypatch, head)
    webdist.ensure()
    assert "git fetch" in caplog.text
    assert (dist / "assets/app.js").read_text() == "js"
    assert (dist / ".source").read_text().strip() == head
    assert webdist._wanted() is None


@pytest.mark.parametrize("mode", ["no_git", "shallow", "source_zip"])
def test_without_history_checks_source_files(clone, monkeypatch, mode):
    dist, head = clone
    package = dist.parent / "package.json"
    package.write_bytes(b"{}\n")
    digest = webdist.source_digest()
    package.write_bytes(b"{}\r\n")
    if mode == "no_git":
        monkeypatch.setenv("PATH", "")
    elif mode == "shallow":
        (webdist.ROOT / ".git/shallow").write_text(head + "\n")
    else:
        (webdist.ROOT / ".git").rename(webdist.ROOT / "hidden")
    github_zip(monkeypatch, "different", "wrong")
    webdist.ensure()
    assert "doesn't match" in webdist.why and not dist.exists()
    github_zip(monkeypatch, "different", digest)
    webdist.ensure()
    assert (dist / "index.html").is_file() and not webdist.why
    assert webdist._wanted() is None
    package.write_bytes(b"changed")
    assert webdist._wanted() is not None


@pytest.mark.parametrize("asset", ["../escape", r"..\escape", "assets/other.js", "assets/app.js"])
def test_bad_build_preserves_installed_app(clone, monkeypatch, asset):
    dist, head = clone
    dist.mkdir()
    (dist / "index.html").write_text("old")
    (dist / ".source").write_text("old")
    github_zip(monkeypatch, "wrong" if asset == "assets/app.js" else head, asset=asset)
    webdist.ensure()
    assert webdist.why
    assert (dist / "index.html").read_text() == "old"
    assert (dist / ".source").read_text() == "old"


def test_locked_folder_rolls_back(clone, monkeypatch):
    dist, head = clone
    dist.mkdir()
    (dist / "index.html").write_text("old")
    (dist / ".source").write_text("old")
    github_zip(monkeypatch, head)
    rename = Path.rename

    def locked(path, target):
        if path.name == "new":
            raise PermissionError("in use")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    webdist.ensure()
    assert "permissions" in webdist.why
    assert (dist / "index.html").read_text() == "old"


def test_locked_backup_does_not_fail_install(clone, monkeypatch, caplog):
    dist, head = clone
    dist.mkdir()
    (dist / "index.html").write_text("old")
    (dist / ".source").write_text("old")
    github_zip(monkeypatch, head)
    rmtree = webdist.shutil.rmtree

    def locked(path, *args, **kwargs):
        if str(path).endswith("-old"):
            raise PermissionError("in use")
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(webdist.shutil, "rmtree", locked)
    webdist.ensure()
    assert not webdist.why and webdist._wanted() is None
    assert (dist / "assets/app.js").read_text() == "js"
    assert "couldn't remove backup" in caplog.text


def test_both_downloads_fail_then_reload_works(clone, monkeypatch, caplog):
    from zentrainer.server.routes import webapp

    dist, head = clone

    def offline_download(url, timeout):
        raise TimeoutError("timed out")

    monkeypatch.setattr(webdist.urllib.request, "urlopen", offline_download)
    webdist.ensure()
    assert "git fetch" in caplog.text and "timed out" in caplog.text
    assert "HTTPS" in webapp._missing_page() and "Reload" in webapp._missing_page()
    assert not dist.exists()
    github_zip(monkeypatch, head)
    webdist.ensure()
    assert not webdist.why and (dist / "index.html").is_file()


def test_git_errors_hide_remote_credentials(monkeypatch, caplog):
    def fail(*args, **kwargs):
        return subprocess.CompletedProcess(args, 128, stderr=b"fatal: https://token@example.org/ blocked")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(webdist.FetchError, match="exit 128"):
        webdist._git("fetch")
    assert "blocked" in caplog.text and "token" not in caplog.text
