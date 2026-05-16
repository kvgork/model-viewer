"""FastAPI app smoke tests via TestClient."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_viewer.core.snapshot import Phase, empty_snapshot
from model_viewer.server.app import create_app


@pytest.fixture
def app_client(tmp_path: Path):
    app = create_app(archive_dir=tmp_path / "archive")
    with TestClient(app) as client:
        yield client


def test_version_endpoint(app_client: TestClient) -> None:
    r = app_client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "model-viewer"
    assert body["version"]


def test_index_returns_html(app_client: TestClient) -> None:
    r = app_client.get("/")
    assert r.status_code == 200
    assert "model-viewer" in r.text.lower()


def test_sessions_empty(app_client: TestClient) -> None:
    r = app_client.get("/sessions")
    assert r.status_code == 200
    assert r.json() == {"sessions": []}


def test_unknown_session_404(app_client: TestClient) -> None:
    r = app_client.get("/sessions/nope/snapshots")
    assert r.status_code == 404


def test_ws_ingest_to_live_roundtrip(app_client: TestClient) -> None:
    """Producer pushes to /ingest; subscriber on /live receives it."""
    snap = empty_snapshot("sess-A", 7, Phase.POSTHOC, 1234)
    # Subscribe first
    with app_client.websocket_connect("/live?session_id=sess-A") as sub:
        with app_client.websocket_connect("/ingest") as prod:
            prod.send_text(snap.to_json_line())
            received_line = sub.receive_text()
    assert '"step":7' in received_line
    assert '"session_id":"sess-A"' in received_line


def test_replay_missing_file_404(app_client: TestClient) -> None:
    r = app_client.post("/replay", json={"ndjson_path": "/no/such/file"})
    assert r.status_code == 404
