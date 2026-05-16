"""Smoke test — confirms model-viewer is importable in the default env."""

from __future__ import annotations


def test_import_top_level() -> None:
    import model_viewer

    assert model_viewer.__version__


def test_import_subpackages_default_env() -> None:
    """Core packages must import without lerobot / torch."""
    import model_viewer.connectors  # noqa: F401
    import model_viewer.connectors.lerobot  # noqa: F401
    import model_viewer.core  # noqa: F401
    import model_viewer.persistence  # noqa: F401
    import model_viewer.server  # noqa: F401
    import model_viewer.sinks  # noqa: F401
