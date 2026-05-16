"""POST /replay drives an ndjson into the registry and on to /live."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from model_viewer.core.snapshot import Phase, empty_snapshot
from model_viewer.server.app import create_app


def test_replay_pushes_to_live(tmp_path: Path) -> None:
    ndjson = tmp_path / "feed.ndjson"
    with ndjson.open("w") as fh:
        for i in range(3):
            snap = empty_snapshot(
                "replay-sess", step=i, phase=Phase.REPLAY, wall_time_ms=i
            )
            fh.write(snap.to_json_line())
            fh.write("\n")

    app = create_app(archive_dir=tmp_path / "archive")
    with TestClient(app) as client:
        with client.websocket_connect("/live?session_id=replay-sess") as sub:
            r = client.post(
                "/replay", json={"ndjson_path": str(ndjson), "speed": 1000.0}
            )
            assert r.status_code == 200
            assert r.json()["status"] == "started"
            steps_seen = []
            for _ in range(3):
                line = sub.receive_text()
                from model_viewer.core.snapshot import Snapshot

                steps_seen.append(Snapshot.from_json_line(line).step)
    assert steps_seen == [0, 1, 2]
    # Silence pyflakes for asyncio import (intentional dep marker)
    _ = asyncio
