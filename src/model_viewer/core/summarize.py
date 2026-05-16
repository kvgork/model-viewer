"""Tensor summarization — reduce a torch.Tensor to a Snapshot-ready dict.

Soft-imports torch so that this module is importable without torch installed.
The actual ``summarize()`` raises if called without torch.
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any

from .snapshot import Histogram, TensorEntry, TensorPreview, TensorStats


def _import_torch() -> Any:
    """Lazy torch import with a clear error message."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "torch is required for tensor summarization. "
            "Install via `pixi install` (dev env includes torch) or `pip install torch`."
        ) from exc
    return torch


_DEFAULT_BINS = 32


def _safe_quantile(t: Any, q: float, torch: Any) -> float:
    """Compute a quantile robustly. Falls back to a sort for any-dtype tensors."""
    flat = t.detach().to(torch.float32).flatten()
    if flat.numel() == 0:
        return 0.0
    return float(torch.quantile(flat, q).item())


def _stats(t: Any, torch: Any) -> TensorStats:
    detached = t.detach()
    flat = detached.flatten()
    if flat.numel() == 0:
        return TensorStats(
            mean=0.0, std=0.0, min=0.0, max=0.0, p1=0.0, p50=0.0, p99=0.0, sparsity=0.0
        )
    f32 = flat.to(torch.float32)
    finite_mask = torch.isfinite(f32)
    nans = int((torch.isnan(f32)).sum().item())
    infs = int((~finite_mask & ~torch.isnan(f32)).sum().item())
    safe = f32[finite_mask] if finite_mask.any() else f32
    if safe.numel() == 0:
        # All NaN / inf — return zeros but carry the counts.
        return TensorStats(
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            p1=0.0,
            p50=0.0,
            p99=0.0,
            sparsity=0.0,
            nans=nans,
            infs=infs,
        )
    sparsity = float((safe == 0).float().mean().item())
    return TensorStats(
        mean=float(safe.mean().item()),
        std=float(safe.std(unbiased=False).item()) if safe.numel() > 1 else 0.0,
        min=float(safe.min().item()),
        max=float(safe.max().item()),
        p1=_safe_quantile(safe, 0.01, torch),
        p50=_safe_quantile(safe, 0.50, torch),
        p99=_safe_quantile(safe, 0.99, torch),
        sparsity=sparsity,
        nans=nans,
        infs=infs,
    )


def _histogram(t: Any, torch: Any, bins: int = _DEFAULT_BINS) -> Histogram:
    flat = t.detach().to(torch.float32).flatten()
    if flat.numel() == 0:
        return Histogram(bin_edges=[0.0] * (bins + 1), counts=[0] * bins)
    finite = flat[torch.isfinite(flat)]
    if finite.numel() == 0:
        return Histogram(bin_edges=[0.0] * (bins + 1), counts=[0] * bins)
    lo = float(finite.min().item())
    hi = float(finite.max().item())
    if math.isclose(lo, hi):
        hi = lo + 1.0  # avoid zero-width bins
    counts = torch.histc(finite, bins=bins, min=lo, max=hi)
    width = (hi - lo) / bins
    edges = [lo + i * width for i in range(bins + 1)]
    return Histogram(bin_edges=edges, counts=[int(c.item()) for c in counts])


def _maybe_image_preview(t: Any, torch: Any) -> TensorPreview | None:
    """Render a 2D, 3D (C,H,W), or 4D (B,C,H,W) tensor as a base64 PNG.

    Returns ``None`` if the tensor's shape doesn't map cleanly to an image,
    if pillow is not available, or on any error (best-effort).
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        return None

    try:
        x = t.detach().to(torch.float32).cpu()
        if x.dim() == 4:
            x = x[0]  # take first batch element
        if x.dim() == 3:
            c = x.shape[0]
            if c == 1:
                arr = x[0]
            elif c == 3:
                arr = x.permute(1, 2, 0)
            else:
                # Fall back to first channel for unusual C.
                arr = x[0]
        elif x.dim() == 2:
            arr = x
        else:
            return None

        if arr.numel() == 0:
            return None

        # Normalize to [0, 255]
        finite = arr[torch.isfinite(arr)]
        if finite.numel() == 0:
            return None
        lo = float(finite.min().item())
        hi = float(finite.max().item())
        if math.isclose(lo, hi):
            scaled = torch.zeros_like(arr, dtype=torch.uint8)
        else:
            normed = ((arr - lo) / (hi - lo)).clamp(0, 1)
            scaled = (normed * 255).to(torch.uint8)

        np_arr = scaled.numpy()
        if np_arr.ndim == 2:
            img = Image.fromarray(np_arr, mode="L")
            kind: Any = "heatmap"
            fmt: Any = "heatmap_b64"
        else:
            img = Image.fromarray(np_arr, mode="RGB")
            kind = "image"
            fmt = "png_b64"

        # Downsample if huge — cap at 256x256.
        max_dim = 256
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return TensorPreview(kind=kind, format=fmt, data=base64.b64encode(buf.getvalue()).decode())
    except Exception:  # pragma: no cover
        return None


def summarize(
    tensor: Any,
    *,
    with_histogram: bool = True,
    with_preview: bool = True,
) -> TensorEntry:
    """Build a Snapshot ``TensorEntry`` from a single torch.Tensor.

    Args:
        tensor: a ``torch.Tensor`` of any shape and dtype.
        with_histogram: include a 32-bin histogram (cheap).
        with_preview: include a downsampled PNG if the tensor maps to an image.
    """
    torch = _import_torch()
    if not hasattr(tensor, "shape"):
        raise TypeError(f"summarize() expects a torch.Tensor, got {type(tensor)!r}")
    stats = _stats(tensor, torch)
    hist = _histogram(tensor, torch) if with_histogram else None
    prev = _maybe_image_preview(tensor, torch) if with_preview else None
    return TensorEntry(
        shape=list(tensor.shape),
        dtype=str(tensor.dtype).removeprefix("torch."),
        device=str(tensor.device),
        stats=stats,
        histogram=hist,
        preview=prev,
    )
