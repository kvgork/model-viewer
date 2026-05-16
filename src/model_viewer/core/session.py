"""Session — ties one Inspector lifecycle to a unique id, clock, and step counter."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


def new_session_id() -> str:
    """Mint a fresh session id (UUID v4 hex)."""
    return uuid.uuid4().hex


@dataclass
class Session:
    """Per-Inspector context. Cheap to construct."""

    session_id: str = field(default_factory=new_session_id)
    _step: int = 0
    started_wall_time_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    @property
    def step(self) -> int:
        return self._step

    def advance(self) -> int:
        """Advance the step counter and return the new value."""
        self._step += 1
        return self._step

    @staticmethod
    def now_ms() -> int:
        """Current epoch milliseconds. Static so it can be mocked easily."""
        return int(time.time() * 1000)
