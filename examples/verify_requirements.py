"""Compare verified motion bounds on the five pinned action tables."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from multi_robot import ACCELERATION, JERK, SOURCES, VELOCITY, Source, read
from requirement_check import QUANTITIES, every_stride

from chunkservo import Limits, motion_requirements, verify_bound, verify_time_scale

JOINTS = (*range(7), *range(8, 15))
TABLES = (
    *SOURCES,
    Source(
        "pen",
        "Codingpae/openarm_xemb_droid_pen_trial5",
        "ccae8646d476c6478a0dafdc1bcdc9da78f57022",
        "3c4bdce02f40df612aff1ff9d82ad88d157d3d2f00bd14276289be3b211ed6d0",
        tuple(f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)),
        JOINTS,
        30,
        1.0,
    ),
    Source(
        "pipe",
        "Orboh/bi_openarm_exp_pipe_d2_chest_wristr_wristl_v1_train",
        "65f869e8aae1e81131ff87e274dc6d83bf92f6a5",
        "8ced3d828fde455e36d0c5d3a585d5b445d5b4db02cfee75beb77bca8698f9ba",
        tuple(f"{side}_joint_{i}.pos" for side in ("right", "left") for i in range(1, 8)),
        JOINTS,
        30,
        1.0,
    ),
)


def evaluate(source, episode, raw, subdivisions, tolerance=0.01, factor_scale=1.0):
    q = raw[:, source.indices].astype(float)
    period = 1 / source.fps
    caps = np.array([VELOCITY, ACCELERATION, JERK]) * source.scale * factor_scale
    limits = Limits(*caps)
    tol = tolerance * source.scale * factor_scale
    common = dict(period=period, tolerance=tol)
    simple = every_stride(q, source.fps, tol)
    # On the last subdivision also test the combined duration certificate.
    result = motion_requirements(
        q,
        **common,
        refine=True,
        limits=limits if subdivisions else None,
        substeps=subdivisions[-1] if subdivisions else 1,
    )

    def factor(part):
        return max(
            w["minimum"] / cap
            for name, cap in zip(QUANTITIES, caps, strict=True)
            for w in part[name]
        )

    row = dict(
        source=source.name,
        episode=episode,
        rows=len(raw),
        adjacent=(simple[0] / caps).max(),
        first_three=(simple[:3] / caps).max(),
        default=factor(result),
        all_strides=(simple / caps).max(),
        refined=factor(result["refined"]),
    )
    for reports in result["refined"].values():
        for w in reports:
            assert verify_bound(q, w, **common) == w["minimum"]
            if subdivisions:
                assert verify_time_scale(q, w, **common, limits=limits) == w["time_scale"]
    for sub in subdivisions:
        report = (
            result
            if sub == subdivisions[-1]
            else motion_requirements(q, **common, limits=limits, substeps=sub)
        )
        error = report["tracking_error"]
        for w in error:
            assert verify_bound(q, w, **common, limits=limits) == w["minimum"]
            assert verify_time_scale(q, w, **common, limits=limits) == w["time_scale"]
        worst = max(error, key=lambda w: w["minimum"])
        row[f"error_{sub}"] = worst["minimum"]
        row[f"axis_{sub}"] = source.axes[worst["axis"]]
    if subdivisions:
        w = result["time_scale"]
        row.update(
            duration_ratio=w["minimum"],
            duration_axis=source.axes[w["axis"]],
            duration_method=w["method"],
            duration_quantity=w["quantity"],
        )
    return row


def main():
    if not __debug__:
        raise RuntimeError("run without -O to check certificates")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--source", choices=[s.name for s in TABLES])
    parser.add_argument("--substeps", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--episode", type=int)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--scale", type=float, default=1.0, help="multiply caps and tolerance")
    parser.add_argument(
        "--derivatives-only",
        action="store_true",
        help="reuse tracking errors from the same limits for a tolerance sweep",
    )
    args = parser.parse_args()
    writer = None
    for source in TABLES:
        if args.source and args.source != source.name:
            continue
        _, episodes = read(source, args.local)
        for i, raw in enumerate(episodes):
            if args.episode is not None and i != args.episode:
                continue
            row = evaluate(
                source,
                i,
                raw,
                [] if args.derivatives_only else args.substeps,
                args.tolerance,
                args.scale,
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
    if writer is None:
        parser.error("no episodes matched")


if __name__ == "__main__":
    main()
