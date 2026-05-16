"""SmolVLA connector — watch-path constants + validated attach helper.

This module imports cleanly without ``lerobot`` installed. The ``attach_smolvla``
helper performs path validation against the model BEFORE attaching hooks, so a
silent mismatch (e.g. upstream attribute rename) surfaces as a clear error.

Watch paths derived from LeRobot 0.5.1's ``SmolVLAPolicy`` layout, documented
in ``plans/research-findings.md §2``.

Example::

    from model_viewer.connectors.lerobot.smolvla import attach_smolvla, DEFAULT_WATCH

    with attach_smolvla(policy, sink="ws://localhost:8765/ingest") as insp:
        for batch in loader:
            policy(batch)
            insp.step()
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ...core.inspector import Inspector
from ...core.snapshot import Phase
from .. import WatchPathError

if TYPE_CHECKING:  # pragma: no cover
    pass

# Highest-signal watch paths for SmolVLA introspection. Derived from research
# findings §2. Each glob may match multiple modules.
DEFAULT_WATCH: tuple[str, ...] = (
    # Per-block vision attention (highest interpretability signal).
    "vlm.model.vision_model.encoder.layers.*.self_attn",
    # Last text-tower self-attention.
    "vlm.model.text_model.encoder.layers.*.self_attn",
    # Action expert head (final predicted action distribution).
    "_action_expert",
)

# Required paths — at least one module must match each. Used for early validation.
_REQUIRED_PREFIXES: tuple[str, ...] = (
    "vlm",
    "_action_expert",
)


def validate_paths(model: Any, watch: Sequence[str] = DEFAULT_WATCH) -> list[str]:
    """Return the list of required prefixes that are MISSING on the model.

    Returns ``[]`` if everything required is present.
    """
    if not hasattr(model, "named_modules"):
        raise TypeError(
            f"validate_paths expects a torch.nn.Module-like object, got {type(model)!r}"
        )

    all_paths = {name for name, _ in model.named_modules()}

    missing: list[str] = []
    for required in _REQUIRED_PREFIXES:
        if not any(p == required or p.startswith(required + ".") for p in all_paths):
            missing.append(required)
    return missing


def attach_smolvla(
    policy: Any,
    sink: Any = None,
    *,
    watch: Sequence[str] = DEFAULT_WATCH,
    phase: Phase = Phase.INFER,
    backward: bool = False,
) -> Inspector:
    """Attach an Inspector to a SmolVLA policy.

    Validates the policy's module layout BEFORE attaching so a silent upstream
    rename surfaces as ``WatchPathError``.

    Args:
        policy: a SmolVLA-like ``nn.Module`` (real lerobot ``SmolVLAPolicy`` or
                a path-compatible mock).
        sink: a Sink, list of Sinks, ws URL, or .ndjson path. May be None.
        watch: override the default watch list if needed.
        phase: which observe mode this Inspector represents.
        backward: also register backward hooks (default: False).
    """
    missing = validate_paths(policy, watch)
    if missing:
        raise WatchPathError(missing)

    return Inspector(
        model=policy,
        watch=list(watch),
        sink=sink,
        phase=phase,
        backward=backward,
    )


def _check_lerobot_available() -> tuple[bool, str | None]:
    """Return ``(is_available, error_msg)`` for diagnostic output."""
    try:
        import lerobot  # type: ignore[import-not-found]  # noqa: F401

        return True, None
    except ImportError as exc:
        return False, (
            f"lerobot is not installed: {exc}. "
            "Run `pip install \"model-viewer[lerobot]\"` (or `pixi install -e full`)."
        )
