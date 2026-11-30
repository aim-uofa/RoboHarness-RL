"""Headless GPU run and prepared-run JSONL entry points."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from liteharness.orchestrator.launch.runtime_world import add_world_options, observer_factory

GPU_ENVIRONMENTS = ("libero", "robotwin")


def _option(values: list[str], name: str) -> str | None:
    for index, value in enumerate(values):
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
        if value == name and index + 1 < len(values):
            return values[index + 1]
    return None


def route(values: list[str]) -> list[str] | None:
    if values[:1] == ["interactive"]:
        return values
    if values[:1] == ["run"] and _option(values[1:], "--env") in GPU_ENVIRONMENTS:
        return values
    return None


def add_forwarded_commands(sub) -> None:
    sub.add_parser("interactive", help="JSONL control for prepared runs", add_help=False).add_argument(
        "args", nargs=argparse.REMAINDER)


def build_parser():
    parser = argparse.ArgumentParser(prog="liteharness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    interactive = sub.add_parser("interactive", help="JSONL control for prepared runs")
    interactive.add_argument("--spec", type=Path, action="append", required=True)
    interactive.add_argument("--confirm-launch", action="store_true",
                             help="authorize launch after normal preflight passes")
    interactive.add_argument("--emit", choices=("jsonl",), default="jsonl")
    interactive.add_argument("--poll", type=float, default=0.2)
    add_world_options(interactive)
    return parser


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    try:
        if values[:1] == ["run"]:
            from liteharness.orchestrator.launch.runtime_run import main as run_main
            return run_main(values[1:])
        args = build_parser().parse_args(values)
        from liteharness.orchestrator.launch.runtime_backend import serve
        return serve(args.spec, confirm_launch=args.confirm_launch, poll=args.poll,
                     observer_factory=observer_factory(args))
    except ModuleNotFoundError as exc:
        print(f"liteharness: dependency {exc.name!r} is unavailable; see docs/installation.md", file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"liteharness: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
