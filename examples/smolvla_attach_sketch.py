"""SmolVLA attach sketch — annotated example, optional real-lerobot smoke.

In v1 this script is a *sketch*. It demonstrates the integration shape without
requiring the real lerobot package. If lerobot is installed (``pixi install -e
full``), the ``if __name__ == "__main__"`` block tries the real SmolVLAPolicy
import path; if not, it prints a helpful message and exits 0.
"""

from __future__ import annotations

import sys

from model_viewer.connectors.lerobot.smolvla import (
    DEFAULT_WATCH,
    _check_lerobot_available,
    attach_smolvla,
    validate_paths,
)


def sketch_with_fake_smolvla() -> None:
    """Run the integration against a hand-built path-compatible mock.

    See ``tests/conftest.py::fake_smolvla`` for the exact module hierarchy.
    """
    import torch
    from torch import nn

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(8, num_heads=2, batch_first=True)

        def forward(self, x):
            out, _ = self.attn(x, x, x)
            return out

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Attn()

        def forward(self, x):
            return self.self_attn(x)

    class _Tower(nn.Module):
        def __init__(self, n) -> None:
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([_Block() for _ in range(n)])

        def forward(self, x):
            for layer in self.encoder.layers:
                x = layer(x)
            return x

    class _VLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.vision_model = _Tower(2)
            self.model.text_model = _Tower(1)

        def forward(self, x):
            return self.model.vision_model(x)

    class _SmolVLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm = _VLM()
            self._action_expert = nn.Linear(8, 7)

        def forward(self, x):
            return self._action_expert(self.vlm(x).mean(dim=1))

    policy = _SmolVLA()
    missing = validate_paths(policy)
    print(f"validate_paths missing: {missing}")
    assert missing == []

    with attach_smolvla(policy, sink=None, watch=DEFAULT_WATCH) as insp:
        for _ in range(3):
            _ = policy(torch.randn(1, 4, 8))
            snap = insp.step()
            print(
                f"step={snap.step} watched_tensors={list(snap.tensors)} "
                f"matched_paths={insp.matched_paths()}"
            )


def main() -> int:
    available, msg = _check_lerobot_available()
    if not available:
        print(msg, file=sys.stderr)
        print("Falling back to fake-SmolVLA sketch...\n")
        sketch_with_fake_smolvla()
        return 0

    print("lerobot is installed. Try the real SmolVLAPolicy import:\n")
    try:
        # The exact public symbol may shift across lerobot versions; this is
        # a sketch, not a contract.
        from lerobot.policies.smolvla.modeling_smolvla import (  # type: ignore[import-not-found]
            SmolVLAPolicy,
        )

        print(f"SmolVLAPolicy found: {SmolVLAPolicy}. Build one and call attach_smolvla(policy).")
    except ImportError as exc:
        print(f"Real SmolVLAPolicy import failed ({exc}); skipping real-policy demo.")

    print("\nRunning the fake-SmolVLA sketch for visual confirmation:\n")
    sketch_with_fake_smolvla()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
