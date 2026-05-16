"""``model-viewer`` console entry point.

Subcommands:
    serve     — start the FastAPI server (live ingest + browser UI)
    posthoc   — load a checkpoint, run one forward pass, capture snapshots
    replay    — re-stream a captured ``.ndjson`` session into the UI
    version   — print the installed version and exit

All subcommands accept ``--dry-run`` to print the resolved plan and exit 0.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from ._version import __version__
from .logging import get_logger

_log = get_logger("model_viewer.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-viewer",
        description="Inspect AI model internals during training and inference.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="CMD")

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("./.model-viewer-archive"),
        help="Directory for ZarrSink archives. Default: %(default)s",
    )
    p_serve.add_argument("--dry-run", action="store_true")

    # posthoc
    p_posthoc = sub.add_parser("posthoc", help="Post-hoc observe on a checkpoint")
    p_posthoc.add_argument("--checkpoint", type=Path, required=True)
    p_posthoc.add_argument(
        "--connector",
        choices=["generic", "smolvla"],
        default="generic",
    )
    p_posthoc.add_argument(
        "--input-sample",
        type=Path,
        default=None,
        help="Optional pickled/torch.saved input batch. Random tensor used otherwise.",
    )
    p_posthoc.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save captured snapshots to this .ndjson path.",
    )
    p_posthoc.add_argument(
        "--serve",
        action="store_true",
        help="Also start the FastAPI server and stream into /live.",
    )
    p_posthoc.add_argument("--host", default="127.0.0.1")
    p_posthoc.add_argument("--port", type=int, default=8765)
    p_posthoc.add_argument("--dry-run", action="store_true")

    # replay
    p_replay = sub.add_parser("replay", help="Replay a captured .ndjson session")
    p_replay.add_argument("--ndjson", type=Path, required=True)
    p_replay.add_argument("--speed", type=float, default=1.0)
    p_replay.add_argument("--host", default="127.0.0.1")
    p_replay.add_argument("--port", type=int, default=8765)
    p_replay.add_argument("--dry-run", action="store_true")

    # version (also exposed as --version)
    sub.add_parser("version", help="Print the version and exit")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    plan = {
        "cmd": "uvicorn",
        "app": "model_viewer.server.app:create_app",
        "factory": True,
        "host": args.host,
        "port": args.port,
        "archive_dir": str(args.archive_dir),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    # Lazy import — keeps `--version` cheap.
    import uvicorn

    from .server.app import create_app

    args.archive_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(archive_dir=args.archive_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_posthoc(args: argparse.Namespace) -> int:
    plan = {
        "cmd": "posthoc",
        "checkpoint": str(args.checkpoint),
        "connector": args.connector,
        "input_sample": str(args.input_sample) if args.input_sample else None,
        "save": str(args.save) if args.save else None,
        "serve": args.serve,
        "host": args.host,
        "port": args.port,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    # Lazy imports keep `--dry-run` and `--version` fast.
    from .server.posthoc import run_posthoc

    return run_posthoc(
        checkpoint=args.checkpoint,
        connector=args.connector,
        input_sample=args.input_sample,
        save=args.save,
        serve=args.serve,
        host=args.host,
        port=args.port,
    )


def _cmd_replay(args: argparse.Namespace) -> int:
    plan = {
        "cmd": "replay",
        "ndjson": str(args.ndjson),
        "speed": args.speed,
        "host": args.host,
        "port": args.port,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    from .server.replay import run_replay

    return run_replay(
        ndjson_path=args.ndjson,
        speed=args.speed,
        host=args.host,
        port=args.port,
    )


def _cmd_version(_args: argparse.Namespace) -> int:
    print(__version__)
    return 0


_DISPATCH = {
    "serve": _cmd_serve,
    "posthoc": _cmd_posthoc,
    "replay": _cmd_replay,
    "version": _cmd_version,
}


def main(argv: list[str] | None = None) -> int:
    """Entry point used by the ``model-viewer`` console script.

    Returns the process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _log.debug("dispatch %s args=%s", args.cmd, shlex.join(sys.argv[1:]))
    return _DISPATCH[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
