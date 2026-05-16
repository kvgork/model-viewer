"""Tensor summarization tests — covers shape edge cases and NaN/inf handling."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from model_viewer.core.summarize import summarize  # noqa: E402


def test_1d_tensor() -> None:
    t = torch.linspace(-1.0, 1.0, steps=100)
    entry = summarize(t)
    assert entry.shape == [100]
    assert entry.dtype == "float32"
    assert entry.stats.min == pytest.approx(-1.0)
    assert entry.stats.max == pytest.approx(1.0)
    assert entry.histogram is not None
    assert len(entry.histogram.counts) == 32


def test_2d_image_shaped() -> None:
    t = torch.rand(64, 64)
    entry = summarize(t)
    assert entry.shape == [64, 64]
    assert entry.preview is not None
    assert entry.preview.format in {"heatmap_b64", "png_b64"}
    assert entry.preview.data is not None


def test_4d_bchw_takes_first_batch() -> None:
    t = torch.rand(2, 3, 32, 32)
    entry = summarize(t)
    assert entry.shape == [2, 3, 32, 32]
    assert entry.preview is not None


def test_empty_tensor() -> None:
    t = torch.empty(0)
    entry = summarize(t)
    assert entry.stats.mean == 0.0
    assert entry.stats.std == 0.0


def test_all_zero_tensor() -> None:
    t = torch.zeros(10)
    entry = summarize(t)
    assert entry.stats.sparsity == pytest.approx(1.0)


def test_nan_and_inf_counted() -> None:
    t = torch.tensor([0.0, float("nan"), float("inf"), -float("inf"), 1.0])
    entry = summarize(t)
    assert entry.stats.nans == 1
    assert entry.stats.infs == 2
    # Finite stats computed over the safe subset.
    assert entry.stats.min == 0.0
    assert entry.stats.max == 1.0


def test_constant_value_tensor_doesnt_explode_histogram() -> None:
    t = torch.ones(100) * 0.5
    entry = summarize(t)
    assert entry.histogram is not None
    # All mass should land in some bin; total should equal numel.
    assert sum(entry.histogram.counts) == 100
    assert not any(math.isnan(e) for e in entry.histogram.bin_edges)


def test_dtype_string_shape() -> None:
    t = torch.zeros(3, dtype=torch.int64)
    entry = summarize(t)
    assert entry.dtype == "int64"


def test_summarize_rejects_non_tensor() -> None:
    with pytest.raises(TypeError):
        summarize([1, 2, 3])  # type: ignore[arg-type]
