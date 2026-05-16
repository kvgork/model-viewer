"""Convenience helpers used by the ``/tensor/...`` HTTP endpoint.

The endpoint itself is wired in ``app.py``; this module exists so future
changes (e.g. dtype-preserving safetensors save, on-demand decoding) can live
in one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def tensor_to_safetensors_blob(layer: str, np_arr: Any) -> bytes:
    """Wrap a numpy array as a safetensors blob keyed by ``layer``."""
    import safetensors.torch
    import torch

    t = torch.from_numpy(np_arr.copy())
    return safetensors.torch.save({layer: t})


def archived_layer_path(archive_dir: Path, session_id: str, layer: str) -> Path:
    from ..persistence.zarr_store import _safe_name

    return archive_dir / f"{session_id}.zarr" / _safe_name(layer)
