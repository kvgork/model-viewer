"""FastAPI application factory.

A single ``create_app(archive_dir=...)`` builds the full app graph:
    GET  /version                — health + version
    WS   /live                   — browser subscriber feed
    WS   /ingest                 — producer feed (Inspector → WebSocketSink)
    GET  /tensor/{sid}/{step}/{layer}  — safetensors download (requires ZarrSink)
    POST /replay                 — drive an ndjson into /live
    POST /posthoc                — run one forward and stream to /live
    GET  /static/*               — built Vue SPA
    GET  /                       — index.html (or 404 with hint)
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .._version import __version__
from ..core.snapshot import Snapshot
from ..logging import get_logger

_log = get_logger("model_viewer.server.app")

_RING_SIZE = 100


class ReplayRequest(BaseModel):
    ndjson_path: str
    speed: float = 1.0


class PostHocRequest(BaseModel):
    checkpoint: str
    connector: str = "generic"
    input_shape: list[int] | None = None
    save_ndjson: str | None = None


class SessionRegistry:
    """Tracks active producer/consumer state per session."""

    def __init__(self, archive_dir: Path) -> None:
        self.archive_dir = archive_dir
        self.subscribers: dict[str, list[WebSocket]] = defaultdict(list)
        self.ring: dict[str, deque[Snapshot]] = defaultdict(
            lambda: deque(maxlen=_RING_SIZE)
        )
        self.all_subscribers: list[WebSocket] = []

    async def publish(self, snap: Snapshot) -> None:
        self.ring[snap.session_id].append(snap)
        payload = snap.to_json_line()
        for ws in list(self.subscribers[snap.session_id]):
            try:
                await ws.send_text(payload)
            except Exception:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    self.subscribers[snap.session_id].remove(ws)
        for ws in list(self.all_subscribers):
            try:
                await ws.send_text(payload)
            except Exception:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    self.all_subscribers.remove(ws)


def create_app(archive_dir: Path | str | None = None) -> FastAPI:
    """Build a FastAPI app with all routes wired."""
    archive = Path(archive_dir) if archive_dir else Path("./.model-viewer-archive")
    archive.mkdir(parents=True, exist_ok=True)
    registry = SessionRegistry(archive)

    app = FastAPI(title="model-viewer", version=__version__)
    app.state.registry = registry

    @app.get("/version")
    async def version() -> dict[str, str]:
        return {"name": "model-viewer", "version": __version__}

    @app.websocket("/ingest")
    async def ws_ingest(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                line = await ws.receive_text()
                try:
                    snap = Snapshot.from_json_line(line)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("ws_ingest: bad payload (%s): %s", exc, line[:200])
                    continue
                await registry.publish(snap)
        except WebSocketDisconnect:
            return

    @app.websocket("/live")
    async def ws_live(ws: WebSocket) -> None:
        await ws.accept()
        session_id = ws.query_params.get("session_id")
        if session_id:
            registry.subscribers[session_id].append(ws)
            for snap in list(registry.ring.get(session_id, ())):
                await ws.send_text(snap.to_json_line())
        else:
            registry.all_subscribers.append(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            if session_id:
                with contextlib.suppress(Exception):
                    registry.subscribers[session_id].remove(ws)
            else:
                with contextlib.suppress(Exception):
                    registry.all_subscribers.remove(ws)

    @app.get("/sessions")
    async def list_sessions() -> dict[str, list[str]]:
        return {"sessions": sorted(registry.ring.keys())}

    @app.get("/sessions/{session_id}/snapshots")
    async def list_snapshots(session_id: str) -> dict[str, Any]:
        ring = registry.ring.get(session_id)
        if not ring:
            raise HTTPException(404, detail=f"unknown session {session_id!r}")
        return {
            "session_id": session_id,
            "count": len(ring),
            "first_step": ring[0].step,
            "last_step": ring[-1].step,
        }

    @app.get("/tensor/{session_id}/{step}/{layer}")
    async def get_tensor(session_id: str, step: int, layer: str) -> Response:
        from ..persistence.zarr_store import _safe_name

        zarr_dir = archive / f"{session_id}.zarr"
        if not zarr_dir.exists():
            raise HTTPException(404, detail="no archive for session")
        arr_dir = zarr_dir / _safe_name(layer)
        if not arr_dir.exists():
            raise HTTPException(404, detail="layer not archived")
        try:
            import safetensors.torch
            import torch

            from ..persistence.zarr_store import read_layer_activation

            np_arr = read_layer_activation(zarr_dir, layer, step)
            t = torch.from_numpy(np_arr.copy())
            blob = safetensors.torch.save({layer: t})
            return Response(blob, media_type="application/octet-stream")
        except IndexError as exc:
            raise HTTPException(404, detail=f"step {step} not in archive") from exc

    @app.post("/replay")
    async def post_replay(req: ReplayRequest) -> dict[str, Any]:
        path = Path(req.ndjson_path)
        if not path.exists():
            raise HTTPException(404, detail=f"ndjson not found: {path}")

        async def _drive() -> None:
            from ..persistence.ndjson_replay import iter_snapshots

            last_wall: int | None = None
            for snap in iter_snapshots(path):
                if last_wall is not None:
                    delta_ms = (snap.wall_time_ms - last_wall) / req.speed
                    if delta_ms > 0:
                        await asyncio.sleep(delta_ms / 1000.0)
                await registry.publish(snap)
                last_wall = snap.wall_time_ms

        asyncio.create_task(_drive())
        return {"status": "started", "ndjson": str(path), "speed": req.speed}

    @app.post("/posthoc")
    async def post_posthoc(req: PostHocRequest) -> dict[str, Any]:
        from .posthoc import drive_posthoc

        return await drive_posthoc(
            registry=registry,
            checkpoint=Path(req.checkpoint),
            connector=req.connector,
            input_shape=req.input_shape,
            save_ndjson=Path(req.save_ndjson) if req.save_ndjson else None,
        )

    static_root = Path(__file__).resolve().parent.parent / "web" / "static"
    have_static = static_root.exists() and any(
        p for p in static_root.iterdir() if not p.name.startswith(".")
    )
    if have_static:
        app.mount("/static", StaticFiles(directory=str(static_root)), name="static")

        @app.get("/")
        async def index() -> Response:
            index_path = static_root / "index.html"
            if index_path.exists():
                return HTMLResponse(index_path.read_text(encoding="utf-8"))
            return HTMLResponse(_FALLBACK_INDEX, status_code=200)
    else:

        @app.get("/")
        async def fallback_index() -> Response:
            return HTMLResponse(_FALLBACK_INDEX, status_code=200)

    return app


_FALLBACK_INDEX = """<!doctype html>
<html><head><meta charset="utf-8"><title>model-viewer</title></head>
<body>
<h1>model-viewer</h1>
<p>The Vue SPA has not been built into <code>src/model_viewer/web/static/</code> yet.</p>
<p>Run <code>pixi run build-web</code> to build it (requires nodejs).</p>
<p>The API endpoints are still live:</p>
<ul>
  <li><code>GET /version</code></li>
  <li><code>WS  /ingest</code> (producer)</li>
  <li><code>WS  /live</code> (subscriber)</li>
  <li><code>POST /replay</code></li>
  <li><code>POST /posthoc</code></li>
  <li><code>GET /tensor/{session}/{step}/{layer}</code></li>
</ul>
</body></html>
"""
