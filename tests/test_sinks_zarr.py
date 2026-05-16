"""ZarrSink tests — manifest writing + tensor archive round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model_viewer.core.snapshot import Phase, Snapshot, TensorEntry, TensorStats  # noqa: E402
from model_viewer.persistence.zarr_store import read_layer_activation  # noqa: E402
from model_viewer.sinks.zarr import ZarrSink  # noqa: E402


def _stats() -> TensorStats:
    return TensorStats(
        mean=0.0, std=1.0, min=-1.0, max=1.0, p1=-0.9, p50=0.0, p99=0.9, sparsity=0.1
    )


def _snap(session: str, step: int) -> Snapshot:
    return Snapshot(
        session_id=session,
        step=step,
        wall_time_ms=1000 + step,
        phase=Phase.POSTHOC,
        tensors={
            "layer.a": TensorEntry(
                shape=[3, 3], dtype="float32", device="cpu", stats=_stats()
            ),
        },
    )


async def test_zarr_writes_manifest(tmp_path: Path) -> None:
    sink = ZarrSink(tmp_path)
    await sink.write(_snap("sess1", step=0))
    await sink.write(_snap("sess1", step=1))
    manifest_path = tmp_path / "sess1.zarr" / "steps.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert set(manifest.keys()) == {"0", "1"}
    assert manifest["0"]["layers"] == ["layer.a"]
    await sink.close()


async def test_archive_tensor_round_trip(tmp_path: Path) -> None:
    sink = ZarrSink(tmp_path)
    await sink.write(_snap("sess2", step=0))
    t = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    sink.archive_tensor("layer.a", step=0, tensor=t)
    arr = read_layer_activation(tmp_path / "sess2.zarr", "layer.a", 0)
    assert arr.shape == (3, 3)
    assert float(arr[0, 0]) == 0.0
    assert float(arr[2, 2]) == 8.0
    await sink.close()


async def test_archive_tensor_requires_session(tmp_path: Path) -> None:
    sink = ZarrSink(tmp_path)
    with pytest.raises(RuntimeError):
        sink.archive_tensor("layer.a", 0, torch.zeros(2))
