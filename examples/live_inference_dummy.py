"""Live inference demo — toy model in a loop, snapshots streamed to /live.

Start a server in another terminal::

    pixi run serve

Then run::

    pixi run python examples/live_inference_dummy.py

Browser at http://localhost:8765 will show snapshots arriving in real time.
"""

from __future__ import annotations

import time

import torch
from torch import nn

import model_viewer as mv
from model_viewer.core.snapshot import Phase


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16))
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def main(steps: int = 200, hz: float = 5.0) -> None:
    model = _ToyModel().eval()
    with mv.attach(
        model,
        watch=["encoder.0", "encoder.2", "head"],
        sink="ws://localhost:8765/ingest",
        phase=Phase.INFER,
    ) as insp:
        for i in range(steps):
            inp = torch.randn(1, 8)
            out = model(inp)
            insp.step(
                scalars={"action_norm": float(out.norm().item())},
                io_input={"x": inp},
                io_output={"action": out},
            )
            time.sleep(1.0 / hz)
    print(f"sent {steps} snapshots.")


if __name__ == "__main__":
    main()
