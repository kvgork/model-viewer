"""ZarrSink — opt-in sink that writes full tensors to a Zarr v3 archive.

Unlike NDJsonSink (summary-only), ZarrSink can persist the raw activations and
gradients so the HTTP ``/tensor/{session}/{step}/{layer}`` endpoint can serve
them on demand.

ZarrSink is fed via a separate channel because the Snapshot wire payload
intentionally does NOT carry full tensors. Producers that want full archives
must hand the raw tensor to ``ZarrSink.archive_tensor(layer, step, tensor)``
directly. The hot-path ``write(snapshot)`` only records the session metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..persistence.zarr_store import append_layer_activation, open_store

if TYPE_CHECKING:
    from ..core.snapshot import Snapshot


class ZarrSink:
    """Sink that captures full tensors to a Zarr v3 archive.

    Args:
        archive_dir: parent directory where ``<session_id>.zarr/`` will live.
    """

    def __init__(self, archive_dir: Path | str) -> None:
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._store_path: Path | None = None
        self._known_session: str | None = None
        self._step_index: dict[tuple[str, int], list[str]] = {}

    async def write(self, snapshot: Snapshot) -> None:
        """Record snapshot metadata. Full tensors come in via ``archive_tensor``."""
        if self._known_session != snapshot.session_id:
            self._store_path = open_store(self.archive_dir, snapshot.session_id)
            self._known_session = snapshot.session_id

        assert self._store_path is not None
        # Record step manifest so /tensor can list what's available per step.
        manifest_path = self._store_path / "steps.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
        key = str(snapshot.step)
        manifest.setdefault(key, {})
        manifest[key]["wall_time_ms"] = snapshot.wall_time_ms
        manifest[key]["phase"] = snapshot.phase.value
        manifest[key]["layers"] = sorted(snapshot.tensors.keys())
        manifest_path.write_text(json.dumps(manifest))

    async def close(self) -> None:
        # Zarr arrays are written eagerly; nothing to flush.
        pass

    def archive_tensor(self, layer_name: str, step: int, tensor: Any) -> None:
        """Direct-write API for full tensors (not part of the Sink protocol)."""
        if self._store_path is None:
            raise RuntimeError(
                "ZarrSink.archive_tensor() called before first write(snapshot). "
                "Send at least one Snapshot first so the session id is known."
            )
        append_layer_activation(self._store_path, layer_name, step, tensor)
