"""/tensor/{...} safetensors round-trip via the Zarr archive."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")
import safetensors.torch  # noqa: E402

from model_viewer.core.snapshot import Phase, Snapshot, TensorEntry, TensorStats  # noqa: E402
from model_viewer.server.app import create_app  # noqa: E402
from model_viewer.sinks.zarr import ZarrSink  # noqa: E402


def _stats() -> TensorStats:
    return TensorStats(
        mean=0.0, std=1.0, min=-1.0, max=1.0, p1=-0.9, p50=0.0, p99=0.9, sparsity=0.0
    )


async def _seed_archive(tmp_path: Path) -> str:
    sink = ZarrSink(tmp_path)
    snap = Snapshot(
        session_id="abc",
        step=3,
        wall_time_ms=999,
        phase=Phase.POSTHOC,
        tensors={
            "layer.x": TensorEntry(
                shape=[2, 2], dtype="float32", device="cpu", stats=_stats()
            )
        },
    )
    await sink.write(snap)
    sink.archive_tensor("layer.x", 3, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    return "abc"


async def test_tensor_round_trip(tmp_path: Path) -> None:
    session_id = await _seed_archive(tmp_path)
    app = create_app(archive_dir=tmp_path)
    with TestClient(app) as client:
        r = client.get(f"/tensor/{session_id}/3/layer.x")
        assert r.status_code == 200
        blob = r.content
        loaded = safetensors.torch.load(blob)
        assert "layer.x" in loaded
        assert torch.equal(loaded["layer.x"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


async def test_tensor_missing_session_404(tmp_path: Path) -> None:
    app = create_app(archive_dir=tmp_path)
    with TestClient(app) as client:
        r = client.get("/tensor/unknown/0/x")
        assert r.status_code == 404
