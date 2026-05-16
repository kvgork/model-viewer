"""Sink protocol + SinkRouter behavior tests."""

from __future__ import annotations

import pytest

from model_viewer.core.snapshot import Phase, Snapshot, empty_snapshot
from model_viewer.sinks.base import Sink, SinkDropped, SinkRouter


class _Recorder:
    """Test-double sink that records writes."""

    def __init__(self, *, drop: bool = False) -> None:
        self.drop = drop
        self.writes: list[Snapshot] = []
        self.closed = False

    async def write(self, snapshot: Snapshot) -> None:
        if self.drop:
            raise SinkDropped()
        self.writes.append(snapshot)

    async def close(self) -> None:
        self.closed = True


def _snap() -> Snapshot:
    return empty_snapshot("s", 1, Phase.POSTHOC, 0)


async def test_router_fans_out_to_all_sinks() -> None:
    a, b = _Recorder(), _Recorder()
    r = SinkRouter([a, b])
    await r.write(_snap())
    assert len(a.writes) == 1
    assert len(b.writes) == 1


async def test_router_skips_dropped_sinks_but_continues() -> None:
    a, dropper, c = _Recorder(), _Recorder(drop=True), _Recorder()
    r = SinkRouter([a, dropper, c])
    await r.write(_snap())
    assert len(a.writes) == 1
    assert len(dropper.writes) == 0
    assert len(c.writes) == 1


async def test_router_close_calls_all() -> None:
    a, b = _Recorder(), _Recorder()
    r = SinkRouter([a, b])
    await r.close()
    assert a.closed and b.closed


def test_runtime_checkable_protocol() -> None:
    assert isinstance(_Recorder(), Sink)


def test_sink_dropped_is_exception() -> None:
    with pytest.raises(SinkDropped):
        raise SinkDropped()
