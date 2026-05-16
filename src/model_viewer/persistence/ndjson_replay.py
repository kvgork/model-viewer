"""Replay engine — read an ``.ndjson`` file and emit Snapshots with timed gaps.

Provides:
- ``iter_snapshots(path)``: lazy generator, no timing.
- ``replay_to_sink(path, sink, speed)``: pace replay to match real wall-time
  intervals, scaled by ``speed`` (1.0 = real time, 10.0 = 10x faster).
"""

from __future__ import annotations

import asyncio
import gzip
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.snapshot import Snapshot

if TYPE_CHECKING:
    from ..sinks.base import Sink


def _open_maybe_gz(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_snapshots(path: Path | str) -> Iterator[Snapshot]:
    """Yield every Snapshot in the ``.ndjson`` (or ``.ndjson.gz``) file in order."""
    p = Path(path)
    with _open_maybe_gz(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield Snapshot.from_json_line(line)


async def replay_to_sink(
    path: Path | str,
    sink: Sink,
    *,
    speed: float = 1.0,
) -> int:
    """Replay every snapshot in ``path`` to ``sink``, pacing to wall-time deltas.

    Returns the count of snapshots replayed.
    """
    if speed <= 0:
        raise ValueError("speed must be > 0")

    sent = 0
    last_wall: int | None = None
    async for snap in _aiter_snapshots(path):
        if last_wall is not None:
            delta_ms = (snap.wall_time_ms - last_wall) / speed
            if delta_ms > 0:
                await asyncio.sleep(delta_ms / 1000.0)
        await sink.write(snap)
        last_wall = snap.wall_time_ms
        sent += 1
    return sent


async def _aiter_snapshots(path: Path | str) -> AsyncIterator[Snapshot]:
    for snap in iter_snapshots(path):
        yield snap
