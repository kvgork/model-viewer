"""SmolVLA connector tests — validated against a path-compatible mock."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model_viewer.connectors import WatchPathError  # noqa: E402
from model_viewer.connectors.lerobot.smolvla import (  # noqa: E402
    DEFAULT_WATCH,
    attach_smolvla,
    validate_paths,
)


def test_validate_paths_against_fake(fake_smolvla) -> None:
    missing = validate_paths(fake_smolvla)
    assert missing == []


def test_validate_paths_detects_missing() -> None:
    m = torch.nn.Linear(8, 4)  # no `vlm` or `_action_expert`
    missing = validate_paths(m)
    assert "vlm" in missing
    assert "_action_expert" in missing


def test_attach_raises_on_missing_paths() -> None:
    m = torch.nn.Linear(8, 4)
    with pytest.raises(WatchPathError) as ei:
        attach_smolvla(m)
    assert "vlm" in ei.value.missing


def test_attach_then_forward_fires_hooks(fake_smolvla) -> None:
    with attach_smolvla(fake_smolvla, sink=None, watch=DEFAULT_WATCH) as insp:
        out = fake_smolvla(torch.randn(1, 4, 8))
        assert out.shape == (1, 7)
        snap = insp.step()
    # 2 vision layers + 1 text layer + 1 action expert = 4 watched modules.
    assert len(snap.tensors) >= 4
    assert any("vision_model" in k for k in snap.tensors)
    assert any("text_model" in k for k in snap.tensors)
    assert "_action_expert" in snap.tensors


def test_matched_paths_survives_detach(fake_smolvla) -> None:
    insp = attach_smolvla(fake_smolvla, sink=None)
    insp.attach()
    matched = insp.matched_paths()
    insp.detach()
    assert insp.matched_paths() == matched
    assert any("vision_model" in p for p in matched)


def test_default_watch_is_immutable_tuple() -> None:
    assert isinstance(DEFAULT_WATCH, tuple)
    assert len(DEFAULT_WATCH) > 0
