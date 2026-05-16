"""HookManager — register/remove forward and backward hooks across an ``nn.Module``.

The class never holds tensor references after the hook callback returns; all
processing is delegated to a user-supplied ``on_activation``/``on_gradient``
callback. The manager only tracks ``RemovableHandle`` objects so it can clean
up reliably on ``detach()``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from .paths import WatchPath, matching_paths

OnActivation = Callable[[str, Any, Any, Any], None]
"""Signature: (path, module, input, output) -> None."""

OnGradient = Callable[[str, Any, Any, Any], None]
"""Signature: (path, module, grad_input, grad_output) -> None."""


class HookManager:
    """Track and remove forward/backward hooks across a torch module tree.

    Hooks are attached at construction (or via ``attach()``) and removed
    en-masse via ``detach()`` or as a context manager.
    """

    def __init__(
        self,
        model: Any,
        watch: list[WatchPath],
        *,
        on_activation: OnActivation | None = None,
        on_gradient: OnGradient | None = None,
        forward: bool = True,
        backward: bool = False,
    ) -> None:
        self.model = model
        self.watch = list(watch)
        self.on_activation = on_activation
        self.on_gradient = on_gradient
        self.forward = forward
        self.backward = backward
        self._handles: list[Any] = []
        self._attached = False
        self._matched: list[tuple[str, Any]] = []

    @property
    def attached(self) -> bool:
        return self._attached

    @property
    def matched_paths(self) -> list[str]:
        return [p for p, _ in self._matched]

    def attach(self) -> HookManager:
        if self._attached:
            return self
        named = list(self.model.named_modules())
        self._matched = matching_paths(named, self.watch)
        for path, mod in self._matched:
            if self.forward and self.on_activation is not None:
                handle = mod.register_forward_hook(self._make_forward_hook(path))
                self._handles.append(handle)
            if self.backward and self.on_gradient is not None:
                handle = mod.register_full_backward_hook(self._make_backward_hook(path))
                self._handles.append(handle)
        self._attached = True
        return self

    def detach(self) -> None:
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._handles.clear()
        self._matched.clear()
        self._attached = False

    def __enter__(self) -> HookManager:
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()

    # ---- internal -----------------------------------------------------------

    def _make_forward_hook(self, path: str) -> Callable[..., None]:
        cb = self.on_activation
        assert cb is not None  # checked at attach time

        def _hook(module: Any, inp: Any, out: Any) -> None:
            cb(path, module, inp, out)

        return _hook

    def _make_backward_hook(self, path: str) -> Callable[..., None]:
        cb = self.on_gradient
        assert cb is not None

        def _hook(module: Any, grad_input: Any, grad_output: Any) -> None:
            cb(path, module, grad_input, grad_output)

        return _hook
