"""Save a toy CNN checkpoint at ``examples/dummy.pt``.

Run::

    pixi run python examples/posthoc_dummy.py

Then inspect it with::

    pixi run posthoc -- --checkpoint examples/dummy.pt --serve --save run.ndjson

This is the v1 smoke test — proves the entire pipeline works without lerobot.

Implementation note: we use ``nn.Sequential`` (built-in class) rather than a
custom subclass so that ``torch.load`` from a different ``__main__`` succeeds
without needing the class to be importable. For real models, use a connector
that knows the class.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def build_toy_cnn() -> nn.Module:
    """A tiny but realistic-shaped model: image in, class scores out."""
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10),
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent / "dummy.pt"
    m = build_toy_cnn()
    m.eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    torch.save(m, out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
