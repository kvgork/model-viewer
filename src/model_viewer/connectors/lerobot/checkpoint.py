"""Checkpoint loading helpers (generic torch.load wrapper)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_checkpoint(path: Path | str) -> Any:
    """Load a torch.save'd object from disk.

    Uses ``weights_only=False`` because v1 supports loading whole-module
    checkpoints (real lerobot policies + the toy CNN example). Future v2 will
    likely add a connector-aware loader that knows the model class and uses
    ``weights_only=True`` for safety.
    """
    import torch

    return torch.load(Path(path), map_location="cpu", weights_only=False)
