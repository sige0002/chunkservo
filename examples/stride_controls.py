"""Independent unequal row spacings and warm runtime checks on pinned tables."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
from multi_robot import ACCELERATION, JERK, VELOCITY, read
from requirement_check import every_stride
from verify_requirements import TABLES

from chunkservo import Limits, motion_requirements


def short(q, fps, tol, count):
    best = np.zeros(3)
    for stride in range(1, count + 1):
        diff = q
        for k in range(1, 4):
            if len(diff) <= stride:
                break
            diff = diff[stride:] - diff[:-stride]
            best[k - 1] = max(best[k - 1], (abs(diff).max() - 2**k * tol) * (fps / stride) ** k)
    return best


def mixed(q, fps, tol, width=9):
    """Try all 3 and 4-point differences with row span at most width."""
    n = len(q)
    best = every_stride(q, fps, tol).max(axis=0)
    for k in (2, 3):
        for offsets in itertools.combinations(range(1, min(n, width + 1)), k):
            t = (0, *offsets)
            weights = [
                math.factorial(k) * fps**k / math.prod(i - j for j in t if i != j) for i in t
            ]
            values = sum(w * q[i : n - t[-1] + i] for i, w in zip(t, weights, strict=True))
            best[k - 1] = max(best[k - 1], abs(values).max() - tol * sum(map(abs, weights)))
    return best


def timings(q, fps, tol, caps, repeat):
    opts = dict(period=1 / fps, tolerance=tol)
    limits = Limits(*caps)
    methods = dict(
        adjacent=lambda: short(q, fps, tol, 1),
        first_three=lambda: short(q, fps, tol, 3),
        windows=lambda: motion_requirements(q, **opts),
        every_numpy=lambda: every_stride(q, fps, tol),
        mixed=lambda: mixed(q, fps, tol),
        all_strides=lambda: motion_requirements(q, **opts, all_strides=True),
        refined=lambda: motion_requirements(q, **opts, refine=True),
        error_one=lambda: motion_requirements(q, **opts, limits=limits),
        error_four=lambda: motion_requirements(q, **opts, limits=limits, substeps=4),
        bracket=lambda: motion_requirements(q, **opts, limits=limits, substeps=4, bracket=True),
    )
    samples = {k: [] for k in methods}
    for fn in methods.values():
        fn()
    rng = np.random.default_rng(321)
    for _ in range(repeat):
        for key in rng.permutation(list(methods)):
            start = time.perf_counter_ns()
            methods[key]()
            samples[key].append((time.perf_counter_ns() - start) / 1e6)
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument(
        "--times", type=int, default=0, help="instead record this many repeats per selected trial"
    )
    args = p.parse_args()
    if args.times < 0:
        p.error("--times must be nonnegative")
    writer = None
    for s in TABLES:
        _, episodes = read(s, args.local)
        for i, raw in enumerate(episodes):
            if args.times and i != 0 and not (s.name == "openarm" and i == 126):
                continue
            q = raw[:, s.indices].astype(float)
            tol = 0.01 * s.scale
            caps = np.array([VELOCITY, ACCELERATION, JERK]) * s.scale
            base = dict(source=s.name, episode=i, rows=len(q), axes=q.shape[1])
            if args.times:
                raw_times = timings(q, s.fps, tol, caps, args.times)
                records = [
                    dict(**base, repeat=j, **{k: v[j] for k, v in raw_times.items()})
                    for j in range(args.times)
                ]
            else:
                ratios = mixed(q, s.fps, tol) / caps
                assert abs(ratios.max() - 1) > 1e-7
                records = [dict(**base, **dict(zip(("v", "a", "j"), ratios, strict=True)))]
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(records[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(records)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
