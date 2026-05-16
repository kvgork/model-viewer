"""``model-viewer replay`` — CLI helper to drive an ndjson into /live via uvicorn."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ..logging import get_logger

_log = get_logger("model_viewer.server.replay")


def run_replay(
    *,
    ndjson_path: Path,
    speed: float = 1.0,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> int:
    """Run server + replay in one process. Returns process exit code."""
    if not ndjson_path.exists():
        _log.error("ndjson not found: %s", ndjson_path)
        return 2

    import uvicorn

    from .app import create_app

    app = create_app(archive_dir=Path("./.model-viewer-archive"))
    registry = app.state.registry

    async def _replay() -> None:
        from ..persistence.ndjson_replay import iter_snapshots

        last_wall: int | None = None
        for snap in iter_snapshots(ndjson_path):
            if last_wall is not None:
                delta_ms = (snap.wall_time_ms - last_wall) / speed
                if delta_ms > 0:
                    await asyncio.sleep(delta_ms / 1000.0)
            await registry.publish(snap)
            last_wall = snap.wall_time_ms

    @app.on_event("startup")
    async def _startup() -> None:  # type: ignore[unused-ignore]
        asyncio.create_task(_replay())

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run()
    return 0
