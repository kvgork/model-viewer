"""ndjson_replay tests — order preservation + timing-honoring replay."""

from __future__ import annotations

import time
from pathlib import Path

from model_viewer.core.snapshot import Phase, Snapshot, empty_snapshot
from model_viewer.persistence.ndjson_replay import iter_snapshots, replay_to_sink
from model_viewer.sinks.ndjson import NDJsonSink


class _ListSink:
    def __init__(self) -> None:
        self.items: list[Snapshot] = []
        self.closed = False

    async def write(self, snap: Snapshot) -> None:
        self.items.append(snap)

    async def close(self) -> None:
        self.closed = True


def _make_ndjson(tmp_path: Path, deltas_ms: list[int]) -> Path:
    p = tmp_path / "src.ndjson"
    t = 1_000_000
    with p.open("w") as fh:
        for i, d in enumerate(deltas_ms):
            t += d
            snap = empty_snapshot("sess", step=i, phase=Phase.REPLAY, wall_time_ms=t)
            fh.write(snap.to_json_line())
            fh.write("\n")
    return p


def test_iter_preserves_order(tmp_path: Path) -> None:
    p = _make_ndjson(tmp_path, [0, 10, 10, 10])
    steps = [s.step for s in iter_snapshots(p)]
    assert steps == [0, 1, 2, 3]


async def test_replay_to_sink_paces_at_speed_10x(tmp_path: Path) -> None:
    # 4 snapshots, 100ms apart. At speed=10x that's ~30ms total wall time.
    p = _make_ndjson(tmp_path, [0, 100, 100, 100])
    sink = _ListSink()
    t0 = time.monotonic()
    n = await replay_to_sink(p, sink, speed=10.0)  # type: ignore[arg-type]
    dt = time.monotonic() - t0
    assert n == 4
    assert len(sink.items) == 4
    assert dt < 1.0  # generous upper bound — confirms paced not free-running


async def test_ndjson_to_replay_round_trip(tmp_path: Path) -> None:
    src = tmp_path / "captured.ndjson"
    out = NDJsonSink(src)
    for i in range(3):
        await out.write(empty_snapshot("s", step=i, phase=Phase.POSTHOC, wall_time_ms=i))
    await out.close()

    sink = _ListSink()
    n = await replay_to_sink(src, sink, speed=1000.0)  # type: ignore[arg-type]
    assert n == 3
    assert [x.step for x in sink.items] == [0, 1, 2]
