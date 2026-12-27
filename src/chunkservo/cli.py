"""Command-line entry points for offline diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import get_include
from .replay import Timeline, demo, replay, write_report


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
        sub.add_argument("--out", type=Path, help="Write a browser report (default out)")
        choice = sub.add_mutually_exclusive_group()
        choice.add_argument(
            "--at",
            action="append",
            type=float,
            metavar="SECONDS",
            help="Print a JSON sample on the planning clock. Repeat to inspect multiple times",
        )
        choice.add_argument(
            "--from",
            type=float,
            dest="start",
            metavar="SECONDS",
            help="Start of a JSON sample window. Use with --to and --step",
        )
        sub.add_argument("--to", type=float, dest="stop", metavar="SECONDS")
        sub.add_argument("--step", type=float, metavar="SECONDS")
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
        if args.at or any(v is not None for v in (args.start, args.stop, args.step)):
            if args.out is not None:
                raise ValueError("Time queries write JSON to stdout. Omit --out")
            timeline = Timeline(source)
            if args.at and args.stop is None and args.step is None:
                samples = [timeline.at(t) for t in args.at]
            elif all(v is not None for v in (args.start, args.stop, args.step)):
                samples = timeline.window(args.start, args.stop, args.step)
            else:
                raise ValueError("Use --at or specify --from, --to and --step together")
            print(json.dumps({"axes": timeline.axes, "samples": samples}, allow_nan=False))
            return 3 if args.strict and any(not u["accepted"] for u in timeline.updates) else 0
        args.out = args.out or Path("out")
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
