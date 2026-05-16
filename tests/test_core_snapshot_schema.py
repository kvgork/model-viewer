"""Snapshot schema round-trip + validation tests."""

from __future__ import annotations

import json

import pytest

from model_viewer.core.snapshot import (
    AttentionEntry,
    GradEntry,
    Histogram,
    IOEntry,
    Phase,
    Snapshot,
    TensorEntry,
    TensorPreview,
    TensorStats,
    empty_snapshot,
)


def _make_stats() -> TensorStats:
    return TensorStats(
        mean=0.1, std=0.5, min=-1.0, max=1.0, p1=-0.9, p50=0.0, p99=0.9, sparsity=0.05
    )


def test_empty_snapshot_validates() -> None:
    snap = empty_snapshot("abc", step=1, phase=Phase.POSTHOC, wall_time_ms=1000)
    assert snap.session_id == "abc"
    assert snap.step == 1
    assert snap.phase == Phase.POSTHOC
    assert snap.tensors == {}


def test_round_trip_json_line() -> None:
    snap = Snapshot(
        session_id="s1",
        step=42,
        wall_time_ms=1234,
        phase=Phase.TRAIN,
        tensors={
            "layer.0": TensorEntry(
                shape=[4, 8],
                dtype="float32",
                device="cpu",
                stats=_make_stats(),
                histogram=Histogram(bin_edges=[0.0, 1.0], counts=[3]),
                preview=TensorPreview(kind="heatmap", format="heatmap_b64", data="aGVsbG8="),
            )
        },
        attention={"attn.0": AttentionEntry(heads=2, q_len=4, k_len=4, format="png_b64", data="x")},
        io_input={"rgb": IOEntry(shape=[1, 3, 64, 64])},
        io_output={"action": IOEntry(shape=[7], values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])},
        grads={"layer.0.weight": GradEntry(norm=1.0, max=0.5, nans=0)},
        scalars={"loss": 0.21, "lr": 1e-4},
        dropped_since_last=2,
    )
    line = snap.to_json_line()
    again = Snapshot.from_json_line(line)
    assert again.step == 42
    assert again.tensors["layer.0"].stats.mean == pytest.approx(0.1)
    assert again.io_output["action"].values == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert again.dropped_since_last == 2


def test_extra_field_rejected() -> None:
    payload = {
        "session_id": "s",
        "step": 0,
        "wall_time_ms": 0,
        "phase": "train",
        "unknown": "field",
    }
    with pytest.raises(Exception):
        Snapshot.model_validate(payload)


def test_phase_serialization() -> None:
    snap = empty_snapshot("s", 1, Phase.INFER, 0)
    obj = json.loads(snap.to_json_line())
    assert obj["phase"] == "infer"


def test_with_dropped_bumps_counter() -> None:
    snap = empty_snapshot("s", 1, Phase.INFER, 0)
    snap2 = snap.with_dropped(3)
    assert snap.dropped_since_last == 0
    assert snap2.dropped_since_last == 3
