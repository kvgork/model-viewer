"""Inspector — the public-facing context manager that wires it all together.

Lifecycle::

    with attach(model, watch=["*.encoder.*"], sink=NDJsonSink("run.ndjson")) as insp:
        for batch in loader:
            out = model(batch)
            insp.step(loss=loss.item())
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from ..logging import get_logger
from .hooks import HookManager
from .paths import WatchPath, compile_watchlist
from .session import Session
from .snapshot import (
    AttentionEntry,
    GradEntry,
    IOEntry,
    Phase,
    Snapshot,
    TensorEntry,
)
from .summarize import summarize

if TYPE_CHECKING:  # pragma: no cover
    from ..sinks.base import Sink


_log = get_logger("model_viewer.core.inspector")


def _coerce_sink(sink: Any) -> Sink | None:
    """Normalize the ``sink=`` argument.

    Accepts:
        - ``None`` (no-op, builds a Snapshot but does not route it)
        - a ``Sink`` instance
        - a list/tuple of ``Sink`` instances (auto-wrapped in SinkRouter)
        - a string starting with ``ws://`` or ``wss://`` (auto-builds WebSocketSink)
        - a string ending in ``.ndjson`` (auto-builds NDJsonSink)
    """
    if sink is None:
        return None

    from ..sinks.base import Sink, SinkRouter
    from ..sinks.ndjson import NDJsonSink

    if isinstance(sink, str):
        if sink.startswith(("ws://", "wss://")):
            from ..sinks.websocket import WebSocketSink

            return WebSocketSink(sink)
        if sink.endswith(".ndjson"):
            return NDJsonSink(sink)
        raise ValueError(f"Don't know how to interpret sink string: {sink!r}")

    if isinstance(sink, (list, tuple)):
        if len(sink) == 1:
            return sink[0]
        return SinkRouter(list(sink))

    if isinstance(sink, Sink):
        return sink
    if hasattr(sink, "write") and hasattr(sink, "close"):
        return sink  # duck-typed Sink
    raise TypeError(f"Unsupported sink type: {type(sink)!r}")


class Inspector:
    """Bind hooks to a torch module and route snapshots to a sink.

    Args:
        model: any ``torch.nn.Module``.
        watch: list of glob patterns (see ``core.paths.WatchPath``).
        sink: a Sink, list of Sinks, ws URL, or .ndjson path. May be None.
        phase: which observe mode this Inspector represents.
        session: optionally pre-built Session for reproducibility.
        backward: also register full backward hooks (default: False).
        with_histogram: include per-tensor histograms in snapshots (default: True).
        with_preview: include base64 PNG previews of image-shaped tensors.
    """

    def __init__(
        self,
        model: Any,
        watch: Sequence[str],
        sink: Any = None,
        *,
        phase: Phase = Phase.INFER,
        session: Session | None = None,
        backward: bool = False,
        with_histogram: bool = True,
        with_preview: bool = True,
    ) -> None:
        self.model = model
        self.watchlist: list[WatchPath] = compile_watchlist(list(watch))
        self.session = session or Session()
        self.phase = phase
        self.backward = backward
        self.with_histogram = with_histogram
        self.with_preview = with_preview

        # Per-step accumulators — cleared after each step().
        self._tensors: dict[str, TensorEntry] = {}
        self._attention: dict[str, AttentionEntry] = {}
        self._io_input: dict[str, IOEntry] = {}
        self._io_output: dict[str, IOEntry] = {}
        self._grads: dict[str, GradEntry] = {}

        # Backpressure-drop counter.
        self._dropped = 0

        self._sink = _coerce_sink(sink)
        self._hooks = HookManager(
            model,
            self.watchlist,
            on_activation=self._on_activation,
            on_gradient=self._on_gradient if backward else None,
            forward=True,
            backward=backward,
        )

    # ---- context manager ----------------------------------------------------

    def __enter__(self) -> Inspector:
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()

    def attach(self) -> Inspector:
        self._hooks.attach()
        _log.info(
            "Inspector attached: session=%s phase=%s watched=%d",
            self.session.session_id,
            self.phase.value,
            len(self._hooks.matched_paths),
        )
        return self

    def detach(self) -> None:
        self._hooks.detach()
        if self._sink is not None:
            self._sync_close_sink()
        _log.info("Inspector detached: session=%s", self.session.session_id)

    # ---- public API ---------------------------------------------------------

    def step(
        self,
        *,
        scalars: dict[str, float] | None = None,
        io_input: dict[str, Any] | None = None,
        io_output: dict[str, Any] | None = None,
        **named_scalars: float,
    ) -> Snapshot:
        """Build a Snapshot from accumulated hook output and route to the sink.

        Convenience: any keyword args (e.g. ``loss=...``, ``lr=...``) are merged
        into ``scalars``.
        """
        merged_scalars: dict[str, float] = dict(scalars or {})
        merged_scalars.update(named_scalars)

        if io_input:
            for k, v in io_input.items():
                self._io_input[k] = _io_from_tensor(v)
        if io_output:
            for k, v in io_output.items():
                self._io_output[k] = _io_from_tensor(v)

        snap = Snapshot(
            session_id=self.session.session_id,
            step=self.session.advance(),
            wall_time_ms=Session.now_ms(),
            phase=self.phase,
            tensors=dict(self._tensors),
            attention=dict(self._attention),
            io_input=dict(self._io_input),
            io_output=dict(self._io_output),
            grads=dict(self._grads),
            scalars=merged_scalars,
            dropped_since_last=self._dropped,
        )

        # Reset accumulators.
        self._tensors.clear()
        self._attention.clear()
        self._io_input.clear()
        self._io_output.clear()
        self._grads.clear()
        self._dropped = 0

        if self._sink is not None:
            self._sync_route(snap)
        return snap

    def matched_paths(self) -> list[str]:
        """Diagnostic: what module paths did our watchlist actually match?"""
        return self._hooks.matched_paths

    # ---- internal -----------------------------------------------------------

    def _on_activation(self, path: str, module: Any, inp: Any, out: Any) -> None:
        tensor = _extract_tensor(out)
        if tensor is None:
            return
        try:
            entry = summarize(
                tensor,
                with_histogram=self.with_histogram,
                with_preview=self.with_preview,
            )
            self._tensors[path] = entry
        except Exception as exc:  # noqa: BLE001
            _log.debug("activation summarize failed for %s: %s", path, exc)

    def _on_gradient(self, path: str, module: Any, grad_input: Any, grad_output: Any) -> None:
        # Aggregate over grad_output (one tensor per output).
        try:
            import torch

            tensors = [g for g in (grad_output or ()) if g is not None]
            if not tensors:
                return
            flat = torch.cat([g.detach().flatten().to(torch.float32) for g in tensors])
            if flat.numel() == 0:
                return
            self._grads[path] = GradEntry(
                norm=float(flat.norm().item()),
                max=float(flat.abs().max().item()),
                nans=int(torch.isnan(flat).sum().item()),
            )
        except Exception as exc:  # noqa: BLE001
            _log.debug("grad summarize failed for %s: %s", path, exc)

    def _sync_route(self, snap: Snapshot) -> None:
        """Route a snapshot synchronously where possible.

        For async sinks we run a small event loop; sinks that drop on
        backpressure increment ``self._dropped``.
        """
        import asyncio

        async def _go() -> None:
            assert self._sink is not None
            try:
                await self._sink.write(snap)
            except _SinkDropped:
                self._dropped += 1

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # We are inside an active loop (e.g. user is calling .step() from an
                # async coroutine). Schedule and continue.
                asyncio.ensure_future(_go())
            else:
                loop.run_until_complete(_go())
        except RuntimeError:
            asyncio.run(_go())

    def _sync_close_sink(self) -> None:
        import asyncio

        async def _go() -> None:
            assert self._sink is not None
            await self._sink.close()

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(_go())
            else:
                loop.run_until_complete(_go())
        except RuntimeError:
            asyncio.run(_go())


class _SinkDropped(Exception):
    """Sentinel — sinks raise this when they drop on backpressure."""


# ---- helpers ----------------------------------------------------------------


def _extract_tensor(out: Any) -> Any:
    """Pull the first torch.Tensor out of arbitrary hook output."""
    try:
        import torch

        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (tuple, list)) and out:
            for item in out:
                if isinstance(item, torch.Tensor):
                    return item
                if isinstance(item, (tuple, list)):
                    nested = _extract_tensor(item)
                    if nested is not None:
                        return nested
        if isinstance(out, dict):
            for v in out.values():
                if isinstance(v, torch.Tensor):
                    return v
    except ImportError:
        pass
    return None


def _io_from_tensor(value: Any) -> IOEntry:
    """Convert an arbitrary I/O value into a Snapshot IOEntry.

    Tensors: small ones get full ``values``; large ones get shape only.
    Anything else: empty IOEntry with shape ``None``.
    """
    try:
        import torch

        if isinstance(value, torch.Tensor):
            shape = list(value.shape)
            dtype = str(value.dtype).removeprefix("torch.")
            if value.numel() <= 256:
                vals = value.detach().to(torch.float32).cpu().tolist()
                if not isinstance(vals, list):
                    vals = [float(vals)]
                return IOEntry(shape=shape, dtype=dtype, values=vals)
            return IOEntry(shape=shape, dtype=dtype)
    except ImportError:
        pass
    return IOEntry()


# ---- public attach() convenience -------------------------------------------


def attach(
    model: Any,
    watch: Sequence[str] | None = None,
    sink: Any = None,
    *,
    phase: Phase = Phase.INFER,
    backward: bool = False,
) -> Inspector:
    """Convenience constructor matching the README idiom.

    >>> with mv.attach(model, watch=[...], sink="ws://...") as insp:
    ...     ...
    """
    if watch is None:
        # Sensible default: every leaf module. Users should narrow this in real use.
        watch = ["**"]
    return Inspector(model=model, watch=watch, sink=sink, phase=phase, backward=backward)


def _all_iterable(xs: Iterable[Any]) -> bool:  # pragma: no cover — helper stub
    return all(x is not None for x in xs)
