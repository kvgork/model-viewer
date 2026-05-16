"""Sink protocol and SinkRouter (fan-out across multiple sinks).

A Sink is an async write-only target for Snapshot objects. Sinks must:
- Be non-blocking from the producer's perspective.
- Drop frames silently when overwhelmed (and either raise ``SinkDropped`` or
  silently increment their own counter — both are acceptable; the Inspector
  treats raises as drops).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..core.snapshot import Snapshot


class SinkDropped(Exception):
    """Raised by a sink when it drops a snapshot due to backpressure."""


@runtime_checkable
class Sink(Protocol):
    """Async write-only target for Snapshot objects."""

    async def write(self, snapshot: Snapshot) -> None: ...

    async def close(self) -> None: ...


class SinkRouter:
    """Fan-out across multiple sinks.

    A drop from any one sink is silent (its own counter is bumped). The router
    never short-circuits — every sink gets every snapshot.
    """

    def __init__(self, sinks: list[Sink]) -> None:
        self.sinks = list(sinks)

    async def write(self, snapshot: Snapshot) -> None:
        for s in self.sinks:
            try:
                await s.write(snapshot)
            except SinkDropped:
                # Each sink's own counter handles drop accounting.
                continue

    async def close(self) -> None:
        for s in self.sinks:
            with contextlib.suppress(Exception):
                await s.close()
