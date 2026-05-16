"""Post-hoc on checkpoint — load → forward once → snapshots → /live.

Two entry points:
    - ``drive_posthoc(registry, ...)``     async, invoked by ``POST /posthoc``
    - ``run_posthoc(checkpoint, serve=...)``  sync CLI helper used by ``model-viewer posthoc``
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.inspector import Inspector
from ..core.snapshot import Phase
from ..logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from .app import SessionRegistry

_log = get_logger("model_viewer.server.posthoc")


def _load_checkpoint(path: Path) -> Any:
    """Best-effort checkpoint loader."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def _build_input(model: Any, input_shape: list[int] | None) -> Any:
    """Build a random input tensor for the model."""
    import torch
    from torch import nn

    if input_shape is not None:
        return torch.randn(*input_shape)

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            return torch.randn(1, mod.in_features)
        if isinstance(mod, nn.Conv2d):
            return torch.randn(1, mod.in_channels, 32, 32)
    raise RuntimeError(
        "Could not infer input shape from model. Pass --input-shape or extend posthoc."
    )


async def drive_posthoc(
    *,
    registry: SessionRegistry,
    checkpoint: Path,
    connector: str = "generic",
    input_shape: list[int] | None = None,
    save_ndjson: Path | None = None,
    watch: list[str] | None = None,
    n_snapshots: int = 1,
) -> dict[str, Any]:
    """Async entry — load checkpoint, attach inspector, run forward, publish."""
    _log.info("posthoc: ckpt=%s connector=%s", checkpoint, connector)
    obj = _load_checkpoint(checkpoint)

    import torch
    from torch import nn

    if not isinstance(obj, nn.Module):
        return {
            "status": "error",
            "detail": (
                "Checkpoint is not an nn.Module (likely a state-dict only file). "
                "Pass a connector that knows the model class."
            ),
        }

    obj.eval()
    inputs = _build_input(obj, input_shape)
    used_watch = watch or ["**"]

    sinks: list[Any] = []
    if save_ndjson:
        from ..sinks.ndjson import NDJsonSink

        sinks.append(NDJsonSink(save_ndjson))

    insp = Inspector(obj, watch=used_watch, sink=sinks or None, phase=Phase.POSTHOC)
    insp.attach()
    matched = insp.matched_paths()
    published = 0
    try:
        with torch.no_grad():
            for _ in range(max(1, n_snapshots)):
                _ = obj(inputs)
                snap = await insp.astep()
                await registry.publish(snap)
                published += 1
    finally:
        # Flush async sink writes before unwinding.
        await _async_detach(insp)

    return {
        "status": "ok",
        "session_id": insp.session.session_id,
        "published": published,
        "watched_paths": matched,
    }


async def _async_detach(insp: Inspector) -> None:
    """Async-safe detach: remove hooks, then await sink close."""
    insp._hooks.detach()
    if insp._sink is not None:
        with contextlib.suppress(Exception):
            await insp._sink.close()


def run_posthoc(
    *,
    checkpoint: Path,
    connector: str = "generic",
    input_sample: Path | None = None,
    save: Path | None = None,
    serve: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> int:
    """Sync CLI helper. Returns process exit code."""
    if not checkpoint.exists():
        _log.error("checkpoint not found: %s", checkpoint)
        return 2

    import uvicorn

    from .app import create_app

    app = create_app(archive_dir=Path("./.model-viewer-archive"))
    registry = app.state.registry

    async def _bootstrap() -> None:
        await drive_posthoc(
            registry=registry,
            checkpoint=checkpoint,
            connector=connector,
            save_ndjson=save,
            n_snapshots=5,
        )

    if not serve:
        asyncio.run(_bootstrap())
        return 0

    @app.on_event("startup")
    async def _startup() -> None:  # type: ignore[unused-ignore]
        asyncio.create_task(_bootstrap())

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run()
    return 0
