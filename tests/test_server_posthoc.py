"""/posthoc endpoint — load a torch.save'd nn.Module → snapshots → /live."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")

from model_viewer.core.snapshot import Snapshot  # noqa: E402
from model_viewer.server.app import create_app  # noqa: E402


def _save_toy_model(path: Path) -> None:
    m = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
    )
    torch.save(m, path)


def test_posthoc_emits_snapshots(tmp_path: Path) -> None:
    ckpt = tmp_path / "toy.pt"
    _save_toy_model(ckpt)

    app = create_app(archive_dir=tmp_path / "archive")
    with TestClient(app) as client:
        # Subscribe to all sessions
        with client.websocket_connect("/live") as sub:
            r = client.post("/posthoc", json={"checkpoint": str(ckpt)})
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "ok"
            assert body["published"] >= 1
            line = sub.receive_text()
            snap = Snapshot.from_json_line(line)
            assert snap.phase.value == "posthoc"
            assert len(snap.tensors) >= 1
