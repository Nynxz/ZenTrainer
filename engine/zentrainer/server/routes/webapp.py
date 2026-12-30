"""The standalone web app (web/dist, built by `pnpm build`); its catch-all route registers last.

A Registry/Manager install ships web/dist. A git clone fetches it on the first visit
(server/webdist.py, which the Registry pack leaves out).
"""

from __future__ import annotations

import asyncio
import logging

from aiohttp import web

from .common import WEB_DIST

try:
    from .. import webdist
except ImportError:  # the Registry pack: the app came built
    webdist = None

_checked = False
_fetch: asyncio.Task | None = None


async def _fetch_app() -> None:
    global _checked, _fetch
    try:
        await asyncio.to_thread(webdist.ensure)
        _checked = not webdist.why and (WEB_DIST / "index.html").is_file()
    except Exception:
        logging.exception("[ZenTrainer] web app fetch failed")
    finally:
        _fetch = None


async def _ensure_once() -> None:
    global _fetch
    if _checked or webdist is None:
        return
    # Tabs share one download even if the first browser disconnects. Reload retries a failure.
    if _fetch is None:
        _fetch = asyncio.create_task(_fetch_app())
    await asyncio.shield(_fetch)


def _missing_page() -> str:
    if webdist is None:
        return "ZenTrainer's bundled web app is missing. Reinstall ZenTrainer from ComfyUI Manager."
    reason = webdist.why or "Check the ComfyUI console for [ZenTrainer] errors"
    return (f"ZenTrainer couldn't load the web app.\n{reason}.\n\n"
            "Reload this page to retry. No ComfyUI restart is needed.\n"
            "For a manual install, extract the matching web-dist build into ZenTrainer/web/dist/ "
            "so it contains index.html and assets/.\n"
            "ComfyUI Manager's Registry package includes the app.")


def register(server) -> None:
    # The standalone app. Built by `pnpm build` in web/; dev uses Vite's server instead.
    # Registered straight on the app, not on server.routes: ComfyUI 0.50 duplicates every
    # PromptServer route under /api and warns when the plain one is used, and a page is not an
    # API route. The catch-all skips /zentrainer/api/... so the engine's own routes — added to
    # server.routes later — still win over it.
    app_router = server.app.router

    async def app_redirect(_request):
        raise web.HTTPFound("/zentrainer/")

    async def app(request):
        rel = request.match_info["path"] or "index.html"
        if not rel.startswith(("assets/", "logos/", "favicon.svg")):
            await _ensure_once()
        target = (WEB_DIST / rel).resolve()
        if WEB_DIST not in target.parents or not target.is_file():
            target = WEB_DIST / "index.html"  # SPA fallback
        if not target.is_file():
            return web.Response(text=_missing_page(), status=503, headers={"Cache-Control": "no-store"})
        return web.FileResponse(target)

    app_router.add_get("/zentrainer", app_redirect)
    app_router.add_get("/zentrainer/{path:(?!api/).*}", app)


_client_id: str | None = None
