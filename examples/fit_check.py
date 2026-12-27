"""Check the sufficient clock against SciPy extrema and matched tolerance controls."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from multi_robot import ACCELERATION, JERK, VELOCITY, read
from scipy.interpolate import BSpline, CubicSpline
from scipy.signal import savgol_filter
from verify_requirements import TABLES

from chunkservo import Limits, verify_curve
from chunkservo.construct import _fit_curve

PREVIOUS = Path(__file__).resolve().parents[1] / "docs" / "verified-bounds.csv"


def extrema(spline, ticks):
    # In one tick of a cubic: acceleration is linear, jerk constant, and
    # velocity can have an interior extremum where acceleration crosses zero.
    vel = spline(ticks, 1)
    acc = spline(ticks, 2)
    jerk = spline(ticks[:-1] + 0.5, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        roots = -acc[:-1] / jerk
    displacement = np.where((roots > 0) & (roots < 1), roots, 0.0)
    interior = vel[:-1] + displacement * (acc[:-1] + 0.5 * jerk * displacement)
    return np.array(
        [
            np.maximum(np.max(abs(vel), axis=0), np.max(abs(interior), axis=0)),
            np.max(abs(acc), axis=0),
            np.max(abs(jerk), axis=0),
        ]
    )


def scales(peaks, caps, period):
    return np.max((peaks / caps[:, None]) ** (1 / np.arange(1, 4)[:, None]) / period, axis=0)


def baselines(t, q, caps, period, tol):
    raw = CubicSpline(t, q, bc_type="natural")
    baseline = scales(extrema(raw, t), caps, period)
    candidates = [baseline]
    # Give each axis its best window and endpoint condition, even if
    # different axes require different choices. Always stay in the band.
    for width in [1, 5, 9, 17, 33, 65, 129]:
        if width > len(q):
            continue
        if width == 1:
            smoothed = q
        else:
            filtered = savgol_filter(q, width, 2, axis=0, mode="interp")
            budget = tol * (1 - 1e-8)
            smoothed = np.clip(filtered, q - budget, q + budget)
        for mode in ("not-a-knot", "natural"):
            curve = CubicSpline(t, smoothed, bc_type=mode)
            assert np.max(abs(curve(t) - q)) <= tol
            candidates.append(scales(extrema(curve, t), caps, period))
    return np.max(baseline), np.min(candidates, axis=0).max()


def check(src, i, raw, entry):
    q = raw[:, src.indices].astype(float)
    n = len(q)
    lower = float(entry["duration_ratio"])
    assert n == int(entry["rows"])
    period = 1 / src.fps
    tol = 0.01 * src.scale
    caps = np.array([VELOCITY, ACCELERATION, JERK]) * src.scale
    limits = Limits(*caps)
    curve = _fit_curve(q, np.arange(n) * period, period, np.full(q.shape[1], tol), limits, lower)
    checked = verify_curve(q, curve, period=period, tolerance=tol, limits=limits)
    for k, v in checked.items():
        assert curve[k] == v
    ticks = np.arange(n, dtype=float)
    spline = BSpline(np.arange(-3, n + 3, dtype=float), np.array(curve["controls"]), 3)
    peaks = extrema(spline, ticks)
    errs = np.max(abs(spline(ticks) - q), axis=0)
    actual = scales(peaks, caps, period).max()
    assert np.all(errs <= tol + 1e-10)
    assert np.all(checked["error"] <= np.full(q.shape[1], tol))
    assert actual <= checked["time_scale"] + 1e-7 * max(1, actual)
    if actual > 1e-8:
        np.testing.assert_allclose(actual, checked["time_scale"], rtol=1e-7, atol=1e-8)
    direct, smooth = baselines(ticks, q, caps, period, tol)
    assert lower <= min(direct, smooth, actual) + 1e-7 * max(1, lower)
    return dict(
        source=src.name,
        episode=i,
        lower=lower,
        cubic=checked["time_scale"],
        extrema=actual,
        natural=direct,
        smooth=smooth,
        position_error=max(checked["error"]),
        natural_fallback=curve["fit"].count("natural"),
    )


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument("--source", choices=[s.name for s in TABLES])
    p.add_argument("--bounds", type=Path, default=PREVIOUS)
    args = p.parse_args()
    with args.bounds.open() as f:
        records = {(r["source"], int(r["episode"])): r for r in csv.DictReader(f)}
    writer = None
    for source in TABLES:
        if args.source and source.name != args.source:
            continue
        _, episodes = read(source, args.local)
        for i, raw in enumerate(episodes):
            row = check(source, i, raw, records[source.name, i])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
