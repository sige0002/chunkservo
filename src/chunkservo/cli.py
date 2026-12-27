"""Command-line entry points for offline diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import get_include
from .replay import demo, replay, write_report


def _unique(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError(f"duplicate key {k!r}")
        obj[k] = v
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("include", help="print the C++17 include directory")
    for mode in ("demo", "replay"):
        sub = subs.add_parser(
            mode, help="replay a synthetic stream" if mode == "demo" else "replay a JSON stream"
        )
        if mode == "replay":
            sub.add_argument("trace", type=Path)
        else:
            sub.add_argument(
                "--terminal",
                choices=("free", "target"),
                default="free",
                help="select a free or last-position terminal hold",
            )
        sub.add_argument("--out", type=Path, default=Path("out"))
        sub.add_argument(
            "--strict",
            action="store_true",
            help="return 3 after writing results if any packet was rejected",
        )
    args = parser.parse_args(argv)
    if args.command == "include":
        print(get_include())
        return 0
    try:
        source = (
            demo()
            if args.command == "demo"
            else json.loads(args.trace.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        )
        if args.command == "demo" and args.terminal == "target":
            source["planner"]["terminal"] = "target"
        report = replay(source)
        write_report(report, args.out, source=source if args.command == "demo" else None)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"chunkservo: {exc}", file=sys.stderr)
        return 2
    summary = report["summary"]
    print(
        f"{summary['accepted']}/{summary['packets']} accepted, {summary['skipped']} elapsed rows skipped"
    )
    print(f"Final reference hold at {summary['final_rest_at']:.6f} s")
    print(args.out / "report.html")
    return 3 if args.strict and summary["rejected"] else 0
