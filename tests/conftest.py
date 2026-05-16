"""Shared pytest fixtures.

The ``fake_smolvla`` fixture builds a toy ``nn.Module`` whose attribute paths
mirror real SmolVLA so connector code can be tested without installing lerobot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def tmp_archive_dir(tmp_path: Path) -> Path:
    p = tmp_path / "archive"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def fake_smolvla() -> Any:
    """Toy module that mirrors SmolVLA's attribute paths.

    Hierarchy::

        policy.vlm.model.vision_model.encoder.layers[0..1].self_attn
        policy.vlm.model.text_model.encoder.layers[0].self_attn
        policy._action_expert

    Skips the test cleanly if torch is not available.
    """
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class _Attn(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(d, num_heads=2, batch_first=True)

        def forward(self, x: Any) -> Any:
            out, _ = self.attn(x, x, x)
            return out

    class _Block(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.self_attn = _Attn(d)
            self.mlp = nn.Linear(d, d)

        def forward(self, x: Any) -> Any:
            return self.mlp(self.self_attn(x))

    class _Tower(nn.Module):
        def __init__(self, n_layers: int = 2, d: int = 8) -> None:
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])

        def forward(self, x: Any) -> Any:
            for layer in self.encoder.layers:
                x = layer(x)
            return x

    class _VLMInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = _Tower(n_layers=2, d=8)
            self.text_model = _Tower(n_layers=1, d=8)

    class _VLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _VLMInner()

        def forward(self, x: Any) -> Any:
            # Run both towers so hooks for either tree fire during tests.
            v = self.model.vision_model(x)
            _ = self.model.text_model(x)
            return v

    class _SmolVLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm = _VLM()
            self._action_expert = nn.Linear(8, 7)

        def forward(self, x: Any) -> Any:
            h = self.vlm(x)
            return self._action_expert(h.mean(dim=1))

    return _SmolVLA()
