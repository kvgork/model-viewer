"""Session id + step counter tests."""

from __future__ import annotations

from model_viewer.core.session import Session, new_session_id


def test_session_id_is_unique() -> None:
    assert new_session_id() != new_session_id()


def test_step_advances_monotonically() -> None:
    s = Session(session_id="x")
    assert s.step == 0
    assert s.advance() == 1
    assert s.advance() == 2
    assert s.step == 2


def test_now_ms_is_positive() -> None:
    assert Session.now_ms() > 0
