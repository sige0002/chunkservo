"""Necessary motion bounds from joint targets and their clock."""

from __future__ import annotations

import csv
from bisect import bisect_left, bisect_right
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .spline import Limits, _array, _axes, _scalar


def _grid(rows, times, period):
    if (period is None) == (times is None):
        raise ValueError("provide exactly one of period and times")
    if times is not None:
        t = _array(times, "times")
    else:
        period = _scalar(period, "period")
        with np.errstate(over="ignore"):
            t = np.arange(rows) * period
    if t.shape != (rows,) or not np.isfinite(t).all() or np.any(t[1:] <= t[:-1]):
        raise ValueError("supply one increasing time per row or a positive period")
    return t, period


def motion_requirements(
    positions: ArrayLike,
    *,
    period: float | None = None,
    times: ArrayLike | None = None,
    tolerance: ArrayLike = 0.0,
    all_strides: bool = False,
    refine: bool = False,
    limits: Limits | None = None,
    substeps: int = 1,
    bracket: bool = False,
) -> dict:
    """Lower bounds on peak absolute velocity, acceleration and jerk per axis.

    Supply unwrapped absolute positions [rows, axes] and either a period or
    strictly increasing timestamps in seconds. Each position may differ by
    tolerance (scalar or per axis). Windows at several strides give necessary
    conditions. all_strides checks every integer row spacing in quadratic
    time. Meeting every lower bound does not imply feasibility.

    refine uses a common sample sequence within each derivative order.
    limits requests a lower bound on necessary tracking error under all
    three derivative caps. These offline searches need SciPy. Substeps add
    unknown positions between targets only for the tracking error search.
    With limits, time_scale is a necessary uniform clock multiplier at the
    supplied tolerance. It is not a feasible schedule or safety guarantee.
    bracket also finds a sufficient duration via an explicit cubic spline,
    with free endpoint derivatives and positive position tolerance.
    """
    values = _array(positions, "positions")
    if values.ndim != 2 or len(values) < 2 or values.shape[1] < 1:
        raise ValueError("positions must have at least two rows and one axis")
    t, period = _grid(len(values), times, period)
    if type(refine) is not bool:
        raise ValueError("refine must be boolean")
    if type(bracket) is not bool or (bracket and limits is None):
        raise ValueError("bracket must be boolean and requires derivative limits")
    if type(substeps) is not int or substeps < 1 or (limits is None and substeps != 1):
        raise ValueError("substeps must be positive and values above one require limits")
    if limits is not None and not isinstance(limits, Limits):
        raise ValueError("limits must be a Limits object")
    tol = _axes(tolerance, values.shape[1], "tolerance")
    if np.any(tol < 0):
        raise ValueError("tolerance cannot be negative")
    if bracket and np.any(tol <= 0):
        raise ValueError("use positive position tolerance for --bracket")
    # A slowly moving signal may stay inside overlapping error bands on every
    # adjacent pair. Check larger strides too, always keeping the source clock.
    span = len(t) - 1
    if not isinstance(all_strides, bool):
        raise ValueError("all_strides must be a boolean")
    if all_strides:
        strides = range(1, span + 1)
    else:
        strides = {1 << k for k in range(span.bit_length())}
        if span >= 3:
            strides.add(3)
        strides.update(span // k for k in (1, 2, 3) if k <= span)
    result = {"rows": len(t), "tolerance": tol.tolist(), "strides": sorted(strides)}
    names = ("velocity", "acceleration", "jerk")
    for name in names:
        result[name] = None
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            for stride in result["strides"]:
                for k, floor in enumerate(_floors(values, t, tol, stride, period), 1):
                    name = names[k - 1]
                    if result[name] is None:
                        result[name] = [None] * values.shape[1]
                    for axis, i in enumerate(floor.argmax(axis=0)):
                        previous = result[name][axis]
                        if previous is not None and previous["minimum"] >= floor[i, axis]:
                            continue
                        result[name][axis] = dict(
                            minimum=float(floor[i, axis]),
                            first_row=int(i),
                            last_row=int(i + k * stride),
                            stride=stride,
                            start=float(t[i]),
                            end=float(t[i + k * stride]),
                        )
        except FloatingPointError as exc:
            raise ValueError("requirements exceed numerical range, rescale the data") from exc
    if refine or limits is not None:
        from .certificates import _search

        result.update(_search(values, t, period, tol, refine or bracket, limits, substeps, result))
        if bracket:
            from .construct import _fit_curve

            result["curve"] = _fit_curve(
                values, t, period, tol, limits, result["time_scale"]["minimum"]
            )
            if (
                result["time_scale"]["strict_lower"]
                and result["curve"]["time_scale"] == result["time_scale"]["minimum"]
            ):
                raise ValueError("inconsistent strict time bound")
    return result


def _floors(values, t, tol, stride, period):
    # Propagate intervals through k! times the divided difference recurrence.
    # Round endpoints outward so cancellation cannot create a positive floor.
    lo = np.where(tol > 0, np.nextafter(values - tol, -np.inf), values)
    hi = np.where(tol > 0, np.nextafter(values + tol, np.inf), values)
    for k in (1, 2, 3):
        width_in_rows = k * stride
        if width_in_rows >= len(t):
            break
        # A period defines an exact grid. Subtracting rounded absolute
        # stamps would create artificial acceleration and jerk.
        width = (
            (t[width_in_rows:] - t[:-width_in_rows])[:, None]
            if period is None
            else width_in_rows * period
        )
        narrow, wide = np.nextafter(width, -np.inf), np.nextafter(width, np.inf)
        x = np.nextafter(np.nextafter(lo[stride:] - hi[:-stride], -np.inf) * k, -np.inf)
        y = np.nextafter(np.nextafter(hi[stride:] - lo[:-stride], np.inf) * k, np.inf)
        lo = np.nextafter(x / np.where(x > 0, wide, narrow), -np.inf)
        hi = np.nextafter(y / np.where(y < 0, wide, narrow), np.inf)
        yield np.maximum(0.0, np.maximum(lo, -hi))


def _timestamp(value):
    try:
        stamp = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid time column") from exc
    if not stamp.is_finite() or abs(stamp.as_tuple().exponent) > 400:
        raise ValueError("time outside the supported numeric range")
    return Fraction(stamp)


def _window(values, start, stop, rate=1):
    """Inclusive query in seconds since the first source row."""
    lo = _timestamp(start) if start is not None else 0
    hi = _timestamp(stop) if stop is not None else (values[-1] - values[0]) / rate
    if lo < 0 or hi < lo:
        raise ValueError("expected 0 <= --from <= --to")
    i = bisect_left(values, values[0] + lo * rate)
    j = bisect_right(values, values[0] + hi * rate)
    if j - i < 2:
        raise ValueError("the selected interval must contain at least two rows")
    return i, j


def _read_csv(path: Path, axes=None, start=None, stop=None):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        records = csv.reader(f, strict=True)
        header = next(records, [])
        if (
            len(header) < 2
            or header[0] != "time"
            or len(set(header)) != len(header)
            or not all(name.isprintable() and name.strip() for name in header)
        ):
            raise ValueError("expected a CSV header with time, then unique named axes")
        rows = []
        stamps = []
        stamp_text = []
        labels = list(axes) if axes is not None else header[1:]
        if (
            not labels
            or len(set(labels)) != len(labels)
            or any(v not in header[1:] for v in labels)
        ):
            raise ValueError("select distinct axis names from the CSV header")
        columns = [header.index(v) for v in labels]
        for line, row in enumerate(records, start=2):
            if len(row) != len(header):
                raise ValueError(f"CSV row {line} has the wrong number of entries")
            stamps.append(_timestamp(row[0]))
            stamp_text.append(row[0])
            rows.append([float(row[i]) for i in columns])
    if len(rows) < 2:
        raise ValueError("at least two rows of data are required")
    if any(a >= b for a, b in zip(stamps[:-1], stamps[1:], strict=True)):
        raise ValueError("supply increasing times")
    left, right = _window(stamps, start, stop)
    stamps = stamps[left:right]
    rows = rows[left:right]
    origin_text = str(Decimal(stamp_text[left]))
    # Subtract the origin before any binary rounding, even for Unix seconds.
    origin = stamps[0]
    delta = stamps[1] - origin
    uniform = all(b - a == delta for a, b in zip(stamps[:-1], stamps[1:], strict=True))
    grid = {"period": float(delta)} if uniform else {"times": [float(s - origin) for s in stamps]}
    source = dict(kind="csv", first_row=left, last_row=right - 1)
    return labels, origin_text, np.asarray(rows), grid, source


def _load_input(path, axes, start, stop, episode):
    if path.is_dir():
        from .dataset import read_episode

        parts = read_episode(path, episode, axes, start, stop)
    else:
        if episode is not None:
            raise ValueError("--episode needs a local LeRobot dataset directory")
        parts = _read_csv(path, axes, start, stop)
    parts[-1].update(start=start, stop=stop)
    return parts


def _from_csv(
    path: Path,
    tolerance: float,
    all_strides: bool,
    *,
    report=None,
    axes=None,
    start=None,
    stop=None,
    episode=None,
    **options,
):
    labels, origin, positions, grid, source = _load_input(path, axes, start, stop, episode)
    result = motion_requirements(
        positions, tolerance=tolerance, all_strides=all_strides, **grid, **options
    )
    summary = dict(
        axes=labels, time_origin=origin, period=grid.get("period"), source=source, **result
    )
    if report is not None:
        from .inspector import write_requirements

        times, _ = _grid(len(positions), grid.get("times"), grid.get("period"))
        write_requirements(report, summary, times, positions)
    return summary


def _handoff(rows, stamps, positions, plan, start, caps):
    """One necessary tracking error bound per axis, after the effective splice."""
    if not len(rows):
        return None
    q = np.asarray(positions, dtype=float)[rows]
    x = plan.sample(start)
    delta = q - x.q
    elapsed = (stamps[rows] - start)[:, None]
    # Integrate each derivative bound independently from the common state.
    # The three necessary intervals may overlap even when no solution exists.
    step = elapsed * x.v
    curvature = elapsed**2 * x.a / 2
    radii = np.stack([elapsed * caps[0], elapsed**2 * caps[1] / 2, elapsed**3 * caps[2] / 6])
    offsets = np.stack([delta, delta - step, delta - step - curvature])
    # Small roundoff allowance. This is a floating-point diagnostic.
    margin = 64 * np.finfo(float).eps * (1 + abs(q) + abs(x.q) + abs(step) + abs(curvature) + radii)
    gap = abs(offsets) - radii - margin
    if not np.isfinite(gap).all():
        raise ValueError("handoff bounds exceed numerical range")
    reference = plan.positions(stamps[rows])
    worst = []
    for axis in range(q.shape[1]):
        order, i = np.unravel_index(gap[:, :, axis].argmax(), gap.shape[:2])
        bound = gap[order, i, axis]
        worst.append(
            None
            if bound <= 0
            else {
                "minimum_error": float(bound),
                "limit": ("velocity", "acceleration", "jerk")[order],
                "row": int(rows[i]),
                "time": float(stamps[rows[i]]),
                "target": float(q[i, axis]),
                "reference": float(reference[i, axis]),
            }
        )
    return dict(
        start=start,
        rows=len(rows),
        q=x.q.tolist(),
        v=x.v.tolist(),
        a=x.a.tolist(),
        error_floor=worst,
    )
