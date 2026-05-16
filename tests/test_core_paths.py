"""WatchPath glob matching tests."""

from __future__ import annotations

from model_viewer.core.paths import WatchPath, compile_watchlist, matching_paths


def test_exact_match() -> None:
    w = WatchPath.parse("encoder.layers.0.self_attn")
    assert w.matches("encoder.layers.0.self_attn")
    assert not w.matches("encoder.layers.1.self_attn")


def test_single_segment_glob() -> None:
    w = WatchPath.parse("encoder.layers.*.self_attn")
    assert w.matches("encoder.layers.0.self_attn")
    assert w.matches("encoder.layers.42.self_attn")
    assert not w.matches("encoder.layers.0.1.self_attn")  # too many segments


def test_recursive_glob() -> None:
    w = WatchPath.parse("**.self_attn")
    assert w.matches("model.encoder.layers.3.self_attn")
    assert w.matches("self_attn")


def test_prefix_glob() -> None:
    w = WatchPath.parse("vlm.**")
    assert w.matches("vlm.model.vision_model")
    assert w.matches("vlm.model.text_model.layers.0")
    assert not w.matches("decoder.layer")


def test_within_segment_glob() -> None:
    w = WatchPath.parse("*.encoder.*")
    assert w.matches("a.encoder.b")
    assert not w.matches("encoder.b")


def test_matching_paths_dedup_and_skip_root() -> None:
    items = [("", "root"), ("a", "A"), ("a.b", "AB"), ("a.b", "dup")]
    out = matching_paths(items, compile_watchlist(["a.b"]))
    assert len(out) == 1
    assert out[0][0] == "a.b"
