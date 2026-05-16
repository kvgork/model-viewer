"""NDJsonSink round-trip tests."""

from __future__ import annotations

import gzip
from pathlib import Path

from model_viewer.core.snapshot import Phase, Snapshot, empty_snapshot
from model_viewer.sinks.ndjson import NDJsonSink


def _snap(step: int) -> Snapshot:
    return empty_snapshot("sess", step, Phase.TRAIN, wall_time_ms=1000 + step)


async def test_ndjson_writes_one_line_per_snapshot(tmp_path: Path) -> None:
    p = tmp_path / "run.ndjson"
    sink = NDJsonSink(p)
    for i in range(5):
        await sink.write(_snap(i))
    await sink.close()
    lines = p.read_text().strip().splitlines()
    assert len(lines) == 5
    parsed = [Snapshot.from_json_line(line) for line in lines]
    assert [s.step for s in parsed] == [0, 1, 2, 3, 4]


async def test_ndjson_gzip_on_close(tmp_path: Path) -> None:
    p = tmp_path / "run.ndjson"
    sink = NDJsonSink(p, gzip_on_close=True)
    for i in range(3):
        await sink.write(_snap(i))
    await sink.close()
    assert not p.exists()
    gz = p.with_suffix(p.suffix + ".gz")
    assert gz.exists()
    with gzip.open(gz, "rt") as fh:
        n = sum(1 for _ in fh)
    assert n == 3


async def test_ndjson_creates_parent_dir(tmp_path: Path) -> None:
    p = tmp_path / "nested" / "dir" / "run.ndjson"
    sink = NDJsonSink(p)
    await sink.write(_snap(0))
    await sink.close()
    assert p.exists()
