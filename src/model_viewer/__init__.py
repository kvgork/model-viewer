"""model-viewer — standalone tool to inspect AI model internals.

Public API (intentionally narrow):
    >>> import model_viewer as mv
    >>> with mv.attach(model, watch=[...], sink="ws://localhost:8765/ingest") as insp:
    ...     out = model(batch)
    ...     insp.step(loss=loss.item())

Note: Top-level names are populated lazily so ``import model_viewer`` is cheap and
works even when optional heavy deps (torch, lerobot) are missing. Concrete
symbols become available the first time you access them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__

__all__ = [
    "Inspector",
    "NDJsonSink",
    "Sink",
    "Snapshot",
    "__version__",
    "attach",
]


if TYPE_CHECKING:
    from .core.inspector import Inspector, attach
    from .core.snapshot import Snapshot
    from .sinks.base import Sink
    from .sinks.ndjson import NDJsonSink


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute access — defers heavy imports until first use."""
    if name in {"Inspector", "attach"}:
        from .core.inspector import Inspector, attach

        return {"Inspector": Inspector, "attach": attach}[name]
    if name == "Snapshot":
        from .core.snapshot import Snapshot

        return Snapshot
    if name == "Sink":
        from .sinks.base import Sink

        return Sink
    if name == "NDJsonSink":
        from .sinks.ndjson import NDJsonSink

        return NDJsonSink
    raise AttributeError(f"module 'model_viewer' has no attribute {name!r}")
