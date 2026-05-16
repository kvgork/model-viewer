"""Snapshot — the single wire payload that crosses every model-viewer boundary.

The pydantic model defined here is THE source of truth for:
- the WebSocket /live channel (one JSON message per snapshot)
- the NDJsonSink file format (one line per snapshot)
- the Zarr archive metadata (stats + scalars)
- the TS-side ``wire/snapshot.ts`` (hand-mirrored)

Backwards compatibility: the ``schema_version`` field is bumped whenever a
required field changes shape. Consumers may reject unknown versions.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


class Phase(str, Enum):
    """Which observe mode produced this snapshot."""

    TRAIN = "train"
    INFER = "infer"
    POSTHOC = "posthoc"
    REPLAY = "replay"


class TensorStats(BaseModel):
    """Per-tensor reductions cheap to compute (O(numel))."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float
    min: float
    max: float
    # Percentiles. Cheap via torch.quantile or np.percentile.
    p1: float
    p50: float
    p99: float
    sparsity: Annotated[float, Field(ge=0.0, le=1.0)]
    nans: int = 0
    infs: int = 0


class Histogram(BaseModel):
    """Fixed-width histogram for visualization."""

    model_config = ConfigDict(extra="forbid")

    bin_edges: list[float]
    counts: list[int]


class TensorPreview(BaseModel):
    """Optional downsampled rendering of the tensor.

    ``format == "png_b64"`` means ``data`` is a base64-encoded PNG (typical for
    image-like activations or attention heatmaps). ``"heatmap_b64"`` is the same
    but emits a non-image colormapped PNG (for non-image 2D tensors). When
    ``format`` is ``None`` the preview is omitted this frame (1-of-K sampling).
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "heatmap", "scatter"] | None = None
    format: Literal["png_b64", "heatmap_b64", "scatter_xy"] | None = None
    data: str | None = None  # base64 for png_b64; JSON-encoded list for scatter_xy


class TensorEntry(BaseModel):
    """One watched activation in a Snapshot."""

    model_config = ConfigDict(extra="forbid")

    shape: list[int]
    dtype: str
    device: str
    stats: TensorStats
    histogram: Histogram | None = None
    preview: TensorPreview | None = None


class AttentionEntry(BaseModel):
    """Per-attention-layer heatmap. Always preview-only on the WS hot path."""

    model_config = ConfigDict(extra="forbid")

    heads: int
    q_len: int
    k_len: int
    format: Literal["png_b64"]
    data: str


class IOEntry(BaseModel):
    """One input or output modality.

    For tensors with downsampleable values (e.g. action vectors), ``values`` is
    populated. For image-like inputs, ``format == "png_b64"`` and ``data`` is
    base64.
    """

    model_config = ConfigDict(extra="forbid")

    shape: list[int] | None = None
    dtype: str | None = None
    format: Literal["png_b64", None] = None
    data: str | None = None
    values: list[list[float]] | list[float] | None = None


class GradEntry(BaseModel):
    """Aggregate gradient stats for a parameter (or parameter group)."""

    model_config = ConfigDict(extra="forbid")

    norm: float
    max: float
    nans: int = 0


class Snapshot(BaseModel):
    """One frame of model-internal state ready to ship over the wire."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    session_id: str
    step: int
    wall_time_ms: int
    phase: Phase

    tensors: dict[str, TensorEntry] = Field(default_factory=dict)
    attention: dict[str, AttentionEntry] = Field(default_factory=dict)
    io_input: dict[str, IOEntry] = Field(default_factory=dict)
    io_output: dict[str, IOEntry] = Field(default_factory=dict)
    grads: dict[str, GradEntry] = Field(default_factory=dict)
    scalars: dict[str, float] = Field(default_factory=dict)

    dropped_since_last: int = 0

    def to_json_line(self) -> str:
        """Render as a single-line JSON string suitable for NDJsonSink."""
        return self.model_dump_json()

    @classmethod
    def from_json_line(cls, line: str) -> Snapshot:
        return cls.model_validate_json(line)

    def with_dropped(self, n: int) -> Snapshot:
        """Return a copy with the dropped-frame counter bumped."""
        return self.model_copy(update={"dropped_since_last": self.dropped_since_last + n})


def empty_snapshot(session_id: str, step: int, phase: Phase, wall_time_ms: int) -> Snapshot:
    """Build a minimal snapshot with just the required metadata fields.

    Useful for tests and for `Inspector.step()` calls where no hooks fired (the
    step counter still needs to advance).
    """
    return Snapshot(
        session_id=session_id,
        step=step,
        wall_time_ms=wall_time_ms,
        phase=phase,
    )


def merge_payloads(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge two dict payloads. ``extra`` wins on key collision."""
    out = dict(base)
    out.update(extra)
    return out
