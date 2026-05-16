"""HookManager: register + detach correctness."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model_viewer.core.hooks import HookManager  # noqa: E402
from model_viewer.core.paths import compile_watchlist  # noqa: E402


def _toy_model() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
    )


def test_hooks_fire_for_matched_paths() -> None:
    model = _toy_model()
    fired: list[str] = []

    def on_act(path: str, mod, inp, out) -> None:
        fired.append(path)

    mgr = HookManager(model, compile_watchlist(["0", "2"]), on_activation=on_act)
    mgr.attach()
    assert sorted(mgr.matched_paths) == ["0", "2"]
    out = model(torch.randn(1, 8))
    assert out.shape == (1, 4)
    assert sorted(fired) == ["0", "2"]
    mgr.detach()


def test_detach_clears_handles() -> None:
    model = _toy_model()
    fired: list[str] = []

    def on_act(path: str, mod, inp, out) -> None:
        fired.append(path)

    mgr = HookManager(model, compile_watchlist(["0"]), on_activation=on_act)
    mgr.attach()
    mgr.detach()
    fired.clear()
    model(torch.randn(1, 8))
    assert fired == []
    assert not mgr.attached


def test_context_manager_form() -> None:
    model = _toy_model()
    fired: list[str] = []

    def on_act(path: str, mod, inp, out) -> None:
        fired.append(path)

    with HookManager(model, compile_watchlist(["**"]), on_activation=on_act):
        model(torch.randn(1, 8))
    assert len(fired) >= 3
    # After context exit, no more fires.
    fired.clear()
    model(torch.randn(1, 8))
    assert fired == []


def test_backward_hooks_fire() -> None:
    model = _toy_model()
    grads_seen: list[str] = []

    def on_grad(path: str, mod, gi, go) -> None:
        grads_seen.append(path)

    mgr = HookManager(
        model,
        compile_watchlist(["2"]),
        on_gradient=on_grad,
        forward=False,
        backward=True,
    )
    mgr.attach()
    out = model(torch.randn(1, 8))
    out.sum().backward()
    assert "2" in grads_seen
    mgr.detach()
