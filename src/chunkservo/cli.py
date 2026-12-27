"""Command-line entry points for offline diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import DelayComparison, Limits, check_report, get_include
from .replay import Timeline, demo, replay, write_report
from .requirements import _from_csv


def _unique(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError(f"duplicate key {k!r}")
        obj[k] = v
    return obj


def _requirements_output(result, as_json):
    if as_json:
        print(json.dumps(result, allow_nan=False))
        return
    print("Peak lower bounds in joint units per second, second squared and second cubed")
    print(f"Times relative to first sample (origin {result['time_origin']} s)")
    source = result["source"]
    if source["kind"] == "lerobot":
        print(f"LeRobot episode {source['episode']}, nominal {source['fps']} Hz action targets")
    print(
        f"Rows below are zero-based within source rows {source['first_row']} to {source['last_row']}"
    )
    print("Axis   Quantity         Lower bound    Rows     Time window (s)")
    for i, axis in enumerate(result["axes"]):
        for name in ("velocity", "acceleration", "jerk"):
            if result[name] is None:
                continue
            w = result[name][i]
            rows = ",".join(map(str, range(w["first_row"], w["last_row"] + 1, w["stride"])))
            print(
                f"{axis:<6} {name:<12} {w['minimum']!r:>14}    {rows:<8} {w['start']:.7g} to {w['end']:.7g}"
            )
    for name, entries in result.get("refined", {}).items():
        for w in entries:
            _witness_line(result, name, w)
    for w in result.get("tracking_error", []):
        _witness_line(result, "position error", w)
    if "time_scale" in result:
        scale = result["time_scale"]
        axis = result["axes"][scale["axis"]]
        print(
            f"Uniform time factor lower bound {'>' if scale['strict_lower'] else '>='} {scale['minimum']!r}"
            f"  duration at least {scale['minimum_duration']!r} s"
            f"  ({axis}, {scale['method']}, {scale['quantity']})"
        )
        if scale["conflict"]:
            print("The requested clock conflicts with the supplied limits and tolerance.")
    if "curve" in result:
        curve = result["curve"]
        print(
            f"Checked cubic at {curve['time_scale']!r}x time"
            f" ({curve['duration']!r} s). Endpoint derivatives are free."
        )
    else:
        print("These tests can rule out a trajectory. Passing them does not prove feasibility.")


def _witness_line(result, name, w):
    axis = w["axis"]
    rows = ",".join(map(str, w["rows"][:12])) or "none"
    if len(w["rows"]) > 12:
        rows += ",..."
    alert = (
        " (exceeds tolerance)"
        if name == "position error" and w["minimum"] > result["tolerance"][axis]
        else ""
    )
    print(f"{result['axes'][axis]}  {name} lower bound {w['minimum']!r}{alert}  rows {rows}")


def _comparison_output(comparison, args, samples):
    summary = comparison.summary
    if args.out is None:
        data = {"summary": summary}
        if samples is None:
            data["decisions"] = comparison.decisions
        else:
            data["samples"] = samples
        print(json.dumps(data, allow_nan=False))
    else:
        comparison.write(args.out)
        print(
            f"Accepted {summary['recorded']['accepted']} -> {summary['shifted']['accepted']} "
            f"of {summary['packets']} packets"
        )
        print(
            f"Reference coverage lost {1000 * summary['lost_coverage']['seconds']:.3f} ms, "
            f"gained {1000 * summary['gained_coverage']['seconds']:.3f} ms"
        )
        print(args.out / "report.html")
    return 3 if args.strict and summary["new_rejections"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("include", help="print the C++17 include directory")
    verify = subs.add_parser(
        "verify", help="Check numerical evidence embedded in a requirements report"
    )
    verify.add_argument("report", type=Path)
    verify.add_argument(
        "--against", type=Path, help="Also match the selected data with a CSV or local LeRobot root"
    )
    verify.add_argument(
        "--at",
        type=float,
        action="append",
        help="Sample the checked cubic in scaled seconds. Repeat as needed",
    )
    bounds = subs.add_parser(
        "requirements", help="estimate minimum peak derivatives from positions"
    )
    bounds.add_argument(
        "csv",
        type=Path,
        metavar="INPUT",
        help="Absolute positions in time,axis1,axis2,... CSV or a local LeRobot v3 directory",
    )
    bounds.add_argument("--episode", type=int, help="LeRobot episode index. Requires --axis")
    bounds.add_argument(
        "--axis",
        dest="axes",
        action="append",
        help="Select a named absolute joint. Repeat for multiple axes",
    )
    bounds.add_argument(
        "--from",
        dest="start",
        metavar="SECONDS",
        help="First included time relative to episode start",
    )
    bounds.add_argument(
        "--to", dest="stop", metavar="SECONDS", help="Last included time relative to episode start"
    )
    bounds.add_argument("--json", action="store_true", help="Write full-precision JSON to stdout")
    bounds.add_argument(
        "--bracket",
        action="store_true",
        help="also fit and verify a cubic with free endpoints (needs limits and positive tolerance)",
    )
    bounds.add_argument(
        "--report", type=Path, help="new self-contained HTML file with target positions"
    )
    bounds.add_argument(
        "--strict",
        action="store_true",
        help="with --limits, return 3 for a proved conflict with the requested tolerance",
    )
    bounds.add_argument(
        "--all-strides", action="store_true", help="Check every integer row spacing. Quadratic cost"
    )
    bounds.add_argument("--tolerance", type=float, default=0, help="Allowed position error per row")
    bounds.add_argument(
        "--refine",
        action="store_true",
        help="Use one consistent position per row for each derivative separately (SciPy)",
    )
    bounds.add_argument(
        "--limits",
        type=float,
        nargs=3,
        metavar=("V", "A", "J"),
        help="Lower-bound necessary position error under these three peak limits (SciPy)",
    )
    bounds.add_argument(
        "--substeps",
        type=int,
        default=1,
        help="Divide each sample interval for --limits, leaving intermediate positions free",
    )
    for mode in ("demo", "replay", "compare"):
        sub = subs.add_parser(
            mode,
            help={
                "demo": "replay a synthetic stream",
                "replay": "replay a JSON stream",
                "compare": "replay the same predictions with changed timing",
            }[mode],
        )
        if mode == "compare":
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("trace", nargs="?", type=Path)
            source.add_argument("--demo", action="store_true", help="Use the two-joint example")
            sub.add_argument(
                "--arrival-ms",
                type=float,
                default=0,
                metavar="MS",
                help="Add milliseconds to both arrival and publication",
            )
            sub.add_argument(
                "--publish-ms",
                type=float,
                default=0,
                metavar="MS",
                help="Add milliseconds to publication only",
            )
            sub.add_argument(
                "--packet",
                type=int,
                action="append",
                metavar="N",
                help="Adjust this zero-based packet only. Repeat to select more (default all)",
            )
        elif mode == "replay":
            sub.add_argument("trace", type=Path)
        else:
            sub.add_argument(
                "--terminal",
                choices=("free", "target"),
                default="free",
                help="select a free or last-position terminal hold",
            )
        sub.add_argument(
            "--out",
            type=Path,
            help="Write a browser report"
            + (" (default JSON to stdout)" if mode == "compare" else " (default out)"),
        )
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
            help="return 3 for a newly rejected packet"
            if mode == "compare"
            else "return 3 after writing results if any packet was rejected",
        )
    args = parser.parse_args(argv)
    if args.command == "include":
        print(get_include())
        return 0
    try:
        if args.command == "verify":
            print(
                json.dumps(
                    check_report(args.report, against=args.against, at=args.at), allow_nan=False
                )
            )
            return 0
        if args.command == "requirements":
            if args.strict and args.limits is None:
                raise ValueError("requirements --strict needs --limits V A J")
            result = _from_csv(
                args.csv,
                args.tolerance,
                args.all_strides,
                refine=args.refine,
                limits=Limits(*args.limits) if args.limits else None,
                substeps=args.substeps,
                bracket=args.bracket,
                report=args.report,
                axes=args.axes,
                episode=args.episode,
                start=args.start,
                stop=args.stop,
            )
            _requirements_output(result, args.json)
            if args.strict and result["time_scale"]["conflict"]:
                return 3
            return 0
        source = (
            demo()
            if args.command == "demo" or (args.command == "compare" and args.demo)
            else json.loads(args.trace.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        )
        if args.command == "demo" and args.terminal == "target":
            source["planner"]["terminal"] = "target"
        comparison = None
        if args.command == "compare":
            comparison = DelayComparison(
                source,
                arrival_ms=args.arrival_ms,
                publish_ms=args.publish_ms,
                packets=args.packet,
            )
        if args.at or any(v is not None for v in (args.start, args.stop, args.step)):
            if args.out is not None:
                raise ValueError("Time queries write JSON to stdout. Omit --out")
            timeline = comparison or Timeline(source)
            if args.at and args.stop is None and args.step is None:
                samples = [timeline.at(t) for t in args.at]
            elif all(v is not None for v in (args.start, args.stop, args.step)):
                samples = timeline.window(args.start, args.stop, args.step)
            else:
                raise ValueError("Use --at or specify --from, --to and --step together")
            if comparison is not None:
                return _comparison_output(comparison, args, samples)
            print(json.dumps({"axes": timeline.axes, "samples": samples}, allow_nan=False))
            return 3 if args.strict and any(not u["accepted"] for u in timeline.updates) else 0
        if comparison is not None:
            return _comparison_output(comparison, args, None)
        args.out = args.out or Path("out")
        report = replay(source)
        write_report(report, args.out, source=source if args.command == "demo" else None)
    except (OSError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        print(f"chunkservo: {exc}", file=sys.stderr)
        return 2
    summary = report["summary"]
    print(
        f"{summary['accepted']}/{summary['packets']} accepted, {summary['skipped']} elapsed rows skipped"
    )
    print(f"Final reference hold at {summary['final_rest_at']:.6f} s")
    print(args.out / "report.html")
    return 3 if args.strict and summary["rejected"] else 0
