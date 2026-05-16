"""WebSocketSink — producer-side async sink that pushes Snapshots over WS.

Uses ``websockets`` (already a dev dep) for the client connection. A bounded
queue absorbs short producer/consumer mismatches; on overflow the snapshot is
dropped and ``SinkDropped`` is raised.

Reconnect strategy: best-effort. If the connection drops the next ``write()``
attempts a reconnect; failure is logged and the snapshot dropped.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any

from ..logging import get_logger
from .base import SinkDropped

if TYPE_CHECKING:
    from ..core.snapshot import Snapshot

_log = get_logger("model_viewer.sinks.websocket")


class WebSocketSink:
    """Async client that connects to a model-viewer server's ingest endpoint."""

    def __init__(self, url: str, *, queue_size: int = 8) -> None:
        self.url = url
        self.queue_size = queue_size
        self._queue: asyncio.Queue[str] | None = None
        self._ws: Any | None = None
        self._sender_task: asyncio.Task[None] | None = None
        self._closed = False

    async def _ensure_started(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self.queue_size)
        if self._sender_task is None or self._sender_task.done():
            self._sender_task = asyncio.create_task(self._sender_loop())

    async def _connect(self) -> Any:
        import websockets

        return await websockets.connect(self.url, ping_interval=None)

    async def _sender_loop(self) -> None:
        assert self._queue is not None
        while not self._closed:
            try:
                line = await self._queue.get()
            except asyncio.CancelledError:
                return
            if line is None:  # type: ignore[unreachable]
                return
            try:
                if self._ws is None:
                    self._ws = await self._connect()
                await self._ws.send(line)
            except Exception as exc:  # noqa: BLE001
                _log.debug("ws send failed (%s); will reconnect on next message", exc)
                with contextlib.suppress(Exception):
                    if self._ws is not None:
                        await self._ws.close()
                self._ws = None

    async def write(self, snapshot: Snapshot) -> None:
        await self._ensure_started()
        assert self._queue is not None
        line = snapshot.to_json_line()
        try:
            self._queue.put_nowait(line)
        except asyncio.QueueFull as exc:
            raise SinkDropped() from exc

    async def close(self) -> None:
        self._closed = True
        if self._sender_task is not None:
            self._sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._sender_task
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
