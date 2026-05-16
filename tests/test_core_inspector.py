"""Inspector integration test — toy model → NDJsonSink → parseable file."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import model_viewer as mv  # noqa: E402
from model_viewer.core.snapshot import Phase, Snapshot  # noqa: E402
from model_viewer.sinks.ndjson import NDJsonSink  # noqa: E402


def _toy_model() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
    )


def test_inspector_with_ndjson_writes_valid_snapshots(tmp_path: Path) -> None:
    model = _toy_model()
    out_path = tmp_path / "run.ndjson"
    sink = NDJsonSink(out_path)
    with mv.Inspector(model, watch=["0", "2"], sink=sink, phase=Phase.POSTHOC) as insp:
        for _ in range(3):
            model(torch.randn(1, 8))
            insp.step(loss=0.5)

    text = out_path.read_text().strip().splitlines()
    assert len(text) == 3
    for line in text:
        snap = Snapshot.from_json_line(line)
        assert snap.phase == Phase.POSTHOC
        # Both watched layers should appear.
        assert set(snap.tensors.keys()) == {"0", "2"}
        assert "loss" in snap.scalars


def test_inspector_attach_helper() -> None:
    model = _toy_model()
    with mv.attach(model, watch=["**"], sink=None) as insp:
        model(torch.randn(1, 8))
        snap = insp.step()
    assert isinstance(snap, Snapshot)
    assert snap.step == 1
    assert len(snap.tensors) >= 3  # one per module


def test_inspector_no_sink_still_builds_snapshots() -> None:
    model = _toy_model()
    insp = mv.Inspector(model, watch=["0"], sink=None, phase=Phase.INFER)
    insp.attach()
    model(torch.randn(1, 8))
    snap = insp.step(lr=1e-3)
    insp.detach()
    assert snap.step == 1
    assert "0" in snap.tensors
    assert snap.scalars["lr"] == pytest.approx(1e-3)


def test_step_advances_session(tmp_path: Path) -> None:
    model = _toy_model()
    insp = mv.Inspector(model, watch=["0"], sink=None)
    insp.attach()
    snaps: list[int] = []
    for _ in range(5):
        model(torch.randn(1, 8))
        s = insp.step()
        snaps.append(s.step)
    insp.detach()
    assert snaps == [1, 2, 3, 4, 5]
