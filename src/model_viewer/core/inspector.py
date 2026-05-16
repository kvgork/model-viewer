"""Inspector — the public-facing context manager that wires it all together.

Lifecycle::

    with attach(model, watch=["*.encoder.*"], sink=NDJsonSink("run.ndjson")) as insp:
        for batch in loader:
            out = model(batch)
            insp.step(loss=loss.item())
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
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
    """Normalize the ``sink=`` argument."""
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
        return sink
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

    Async note: if you're calling ``.step()`` from inside an async function and
    your sink is async, prefer ``await insp.astep(...)`` to ensure the write
    completes before the next step. The sync ``.step()`` will still work but
    schedules the write as a background task (drained on ``detach()``).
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

        self._tensors: dict[str, TensorEntry] = {}
        self._attention: dict[str, AttentionEntry] = {}
        self._io_input: dict[str, IOEntry] = {}
        self._io_output: dict[str, IOEntry] = {}
        self._grads: dict[str, GradEntry] = {}
        self._dropped = 0

        # Cached at attach() time so they survive detach().
        self._cached_matched: list[str] = []

        # Pending async writes — awaited on detach() to flush.
        self._pending: list[asyncio.Task[None]] = []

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
        self._cached_matched = list(self._hooks.matched_paths)
        _log.info(
            "Inspector attached: session=%s phase=%s watched=%d",
            self.session.session_id,
            self.phase.value,
            len(self._cached_matched),
        )
        return self

    def detach(self) -> None:
        self._hooks.detach()
        self._flush_pending_and_close()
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
        """Build a Snapshot from accumulated hook output and route to the sink (sync).

        See ``astep()`` for the async variant that awaits sink writes.
        """
        snap = self._build_snapshot(scalars, io_input, io_output, named_scalars)
        if self._sink is not None:
            self._sync_route(snap)
        return snap

    async def astep(
        self,
        *,
        scalars: dict[str, float] | None = None,
        io_input: dict[str, Any] | None = None,
        io_output: dict[str, Any] | None = None,
        **named_scalars: float,
    ) -> Snapshot:
        """Async variant of ``step()`` — awaits the sink write."""
        snap = self._build_snapshot(scalars, io_input, io_output, named_scalars)
        if self._sink is not None:
            from ..sinks.base import SinkDropped

            try:
                await self._sink.write(snap)
            except SinkDropped:
                self._dropped += 1
        return snap

    def matched_paths(self) -> list[str]:
        """Diagnostic: what module paths did our watchlist actually match?

        Returns the cached list captured at ``attach()``. Survives ``detach()``.
        """
        return list(self._cached_matched)

    # ---- internal -----------------------------------------------------------

    def _build_snapshot(
        self,
        scalars: dict[str, float] | None,
        io_input: dict[str, Any] | None,
        io_output: dict[str, Any] | None,
        named_scalars: dict[str, float],
    ) -> Snapshot:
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

        self._tensors.clear()
        self._attention.clear()
        self._io_input.clear()
        self._io_output.clear()
        self._grads.clear()
        self._dropped = 0
        return snap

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
        """Route a snapshot. Schedules as a task when inside a running loop."""
        from ..sinks.base import SinkDropped

        async def _go() -> None:
            assert self._sink is not None
            try:
                await self._sink.write(snap)
            except SinkDropped:
                self._dropped += 1

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            task = loop.create_task(_go())
            self._pending.append(task)
            return

        # Outside a running loop — run synchronously.
        try:
            asyncio.run(_go())
        except RuntimeError:
            # In some edge cases (closed loop), fall back to a fresh loop.
            new_loop = asyncio.new_event_loop()
            try:
                new_loop.run_until_complete(_go())
            finally:
                new_loop.close()

    def _flush_pending_and_close(self) -> None:
        """Drain any in-flight sink writes, then close the sink."""
        if self._sink is None:
            return

        async def _go() -> None:
            assert self._sink is not None
            if self._pending:
                await asyncio.gather(*self._pending, return_exceptions=True)
            with contextlib.suppress(Exception):
                await self._sink.close()

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            # We're inside an active loop — schedule and let the caller drain.
            loop.create_task(_go())
            return

        try:
            asyncio.run(_go())
        except RuntimeError:
            new_loop = asyncio.new_event_loop()
            try:
                new_loop.run_until_complete(_go())
            finally:
                new_loop.close()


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
    """Convert an arbitrary I/O value into a Snapshot IOEntry."""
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


def attach(
    model: Any,
    watch: Sequence[str] | None = None,
    sink: Any = None,
    *,
    phase: Phase = Phase.INFER,
    backward: bool = False,
) -> Inspector:
    """Convenience constructor matching the README idiom."""
    if watch is None:
        watch = ["**"]
    return Inspector(model=model, watch=watch, sink=sink, phase=phase, backward=backward)
