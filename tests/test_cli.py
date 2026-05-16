"""CLI smoke tests — every subcommand supports --dry-run and exits 0."""

from __future__ import annotations

import json
import subprocess
import sys

from model_viewer.cli import main


def test_version_subcommand(capsys) -> None:
    rc = main(["version"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.strip()


def test_serve_dry_run(capsys) -> None:
    rc = main(["serve", "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    plan = json.loads(captured.out)
    assert plan["cmd"] == "uvicorn"
    assert plan["host"] == "127.0.0.1"


def test_posthoc_dry_run(capsys, tmp_path) -> None:
    rc = main([
        "posthoc",
        "--checkpoint",
        str(tmp_path / "x.pt"),
        "--dry-run",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cmd"] == "posthoc"


def test_replay_dry_run(capsys, tmp_path) -> None:
    rc = main([
        "replay",
        "--ndjson",
        str(tmp_path / "x.ndjson"),
        "--dry-run",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cmd"] == "replay"


def test_top_level_version_flag() -> None:
    """`model-viewer --version` should also work via argparse's action='version'."""
    rc = subprocess.call(
        [sys.executable, "-m", "model_viewer.cli", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert rc == 0
