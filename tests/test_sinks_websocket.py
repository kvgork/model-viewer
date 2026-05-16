"""WebSocketSink test — round-trip against an in-process echo server."""

from __future__ import annotations

import asyncio

import pytest

from model_viewer.core.snapshot import Phase, empty_snapshot
from model_viewer.sinks.base import SinkDropped
from model_viewer.sinks.websocket import WebSocketSink


@pytest.fixture
async def echo_server():
    import websockets

    received: list[str] = []
    started = asyncio.Event()
    port_box: list[int] = []

    async def handler(ws):
        async for msg in ws:
            received.append(msg)

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port_box.append(server.sockets[0].getsockname()[1])
    started.set()
    try:
        yield port_box[0], received
    finally:
        server.close()
        await server.wait_closed()


async def test_websocket_sink_sends_one_snapshot(echo_server) -> None:
    port, received = echo_server
    sink = WebSocketSink(f"ws://127.0.0.1:{port}")
    await sink.write(empty_snapshot("s", 1, Phase.INFER, 0))
    # Give the sender loop time to flush.
    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.01)
    await sink.close()
    assert len(received) == 1
    assert '"step":1' in received[0]


async def test_websocket_sink_drops_on_queue_full() -> None:
    sink = WebSocketSink("ws://127.0.0.1:1", queue_size=1)
    # We never start the server; the sender loop will fail to connect and the
    # queue will fill up. First put succeeds; second raises SinkDropped.
    await sink.write(empty_snapshot("s", 1, Phase.INFER, 0))
    # The sender consumes one item immediately; push enough to fill the queue
    # back up after the sender has tried (and failed) to connect.
    raised = False
    for i in range(10):
        try:
            await sink.write(empty_snapshot("s", i + 2, Phase.INFER, 0))
        except SinkDropped:
            raised = True
            break
        await asyncio.sleep(0.01)
    assert raised, "expected SinkDropped after queue saturates with no consumer"
    await sink.close()
