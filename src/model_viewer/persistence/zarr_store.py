"""Zarr v3 archive — opt-in store for full-tensor activations.

Layout::

    <session_id>.zarr/
      meta.json           — session metadata
      stats/              — group of per-step stats (later)
      <layer-name>/
        activation        — array shape (steps, *tensor_shape)
        grad              — array shape (steps, *tensor_shape) (if backward hooks)

For v1, we keep the implementation minimal: ``open_store`` creates the dir,
``append_layer`` appends a single tensor at a given step. Stats Parquet sidecar
is deferred to v2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _import_zarr() -> Any:
    import zarr

    return zarr


def open_store(archive_dir: Path, session_id: str) -> Path:
    """Create (or open) the Zarr store directory and write meta.json."""
    store_path = archive_dir / f"{session_id}.zarr"
    store_path.mkdir(parents=True, exist_ok=True)
    meta_path = store_path / "meta.json"
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps({"schema_version": 1, "session_id": session_id}, indent=2)
        )
    return store_path


def append_layer_activation(
    store_path: Path,
    layer_name: str,
    step: int,
    tensor: Any,
) -> None:
    """Append ``tensor`` for ``layer_name`` at index ``step``.

    Creates the array on first call; resizes on subsequent calls.
    """
    zarr = _import_zarr()
    import numpy as np

    arr_dir = store_path / _safe_name(layer_name)
    arr_dir.mkdir(parents=True, exist_ok=True)
    arr_path = str(arr_dir / "activation")

    # Convert torch -> numpy without importing torch unconditionally.
    np_t = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)

    if np_t.ndim == 0:
        np_t = np_t.reshape(1)

    # Open or create the zarr array.
    try:
        z = zarr.open_array(arr_path, mode="a")
    except Exception:
        z = None

    if z is None:
        shape = (step + 1, *np_t.shape)
        chunks = (1, *np_t.shape)
        z = zarr.create_array(
            store=arr_path,
            shape=shape,
            chunks=chunks,
            dtype=np_t.dtype,
        )
    else:
        if z.shape[0] <= step:
            z.resize((step + 1, *z.shape[1:]))

    z[step] = np_t


def read_layer_activation(store_path: Path, layer_name: str, step: int) -> Any:
    """Return the activation numpy array stored at (layer, step)."""
    zarr = _import_zarr()
    arr_path = str(store_path / _safe_name(layer_name) / "activation")
    z = zarr.open_array(arr_path, mode="r")
    return z[step][:]


def _safe_name(layer_name: str) -> str:
    """Replace characters that are awkward in path names."""
    return layer_name.replace("/", "__").replace(".", "_")
