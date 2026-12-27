"""Recheck the numeric claims embedded in a requirements report, without solving."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from .certificates import _NAMES, _caps, _clock_bound, _combine, _evaluate, _validate
from .construct import _extend, verify_curve
from .requirements import _grid, _load_input
from .spline import Limits, _array, _axes, _scalar


def _check(condition, label):
    if not condition:
        raise ValueError(f"report mismatch in {label}")


def _window_bound(q, t, period, tol, k, w):
    first, stride = w["first_row"], w["stride"]
    last = first + k * stride
    _check(
        type(first) is int and type(stride) is int and stride > 0 and 0 <= first < last < len(t),
        "window",
    )
    _check(
        last == w["last_row"] and w["start"] == t[first] and w["end"] == t[last], "window labels"
    )
    rows = range(first, last + 1, stride)
    knots = [i * F(period) if period is not None else F(t[i]) for i in rows]
    weights = [F(math.factorial(k)) / math.prod(v - u for u in knots if v != u) for v in knots]
    center = sum(a * F(q[i]) for a, i in zip(weights, rows, strict=True))
    lower = max(F(0), abs(center) - sum(map(abs, weights)) * F(tol))
    _check(0 <= F(w["minimum"]) <= lower, "window lower bound")


def _verify_terms(q, t, period, tol, caps, name, w, axis):
    i, _, quantity = _validate(w, q.shape[1], len(q))
    _check(i == axis and quantity == name, "witness labels")
    limit = caps[i] if name == "error" else None
    value, rows, target, costs = _evaluate(q[:, i], t, period, tol[i], limit, w)
    _check(w["minimum"] == value and rows == w["rows"], "witness")
    if caps is not None:
        expected = _clock_bound(name, target, costs, caps[i])
        _check((w["time_scale"], w["strict_lower"]) == expected, "witness time factor")


def _sample(t, period, curve, seconds):
    # de Boor at the requested *scaled* time. At interior knots the
    # right-hand derivative is selected. At the end use the final span.
    when = F(_scalar(seconds, "seconds"))
    end = F(curve["duration"])
    _check(0 <= when <= end, "sample time outside the checked cubic")
    orig = [F(period) * i if period is not None else F(v) for i, v in enumerate(t)]
    ticks = [v * end / orig[-1] for v in orig]
    span = min(len(t) - 2, bisect_right(ticks, when) - 1)
    knots = _extend(ticks)
    values = dict(time=seconds, q=[], v=[], a=[], jerk=[])
    for axis in zip(*curve["controls"], strict=True):
        c = list(map(F, axis))
        for order, label in enumerate(("q", "v", "a", "jerk")):
            if order:
                c = [
                    (4 - order) * (c[j + 1] - c[j]) / (knots[j + 4] - knots[j + order])
                    for j in range(len(c) - 1)
                ]
            degree = 3 - order
            work = c[span : span + degree + 1]
            for level in range(1, degree + 1):
                for j in range(degree, level - 1, -1):
                    u = knots[span + order + j]
                    v = knots[span + 4 + j - level]
                    work[j] = ((v - when) * work[j - 1] + (when - u) * work[j]) / (v - u)
            values[label].append(float(work[-1]))
    return values


def _read(path, against, at):
    html = path.read_text(encoding="utf-8")
    _, tag, rest = html.partition('<script type="application/json" id="data">')
    raw, close, _ = rest.partition("</script>")
    _check(tag and close, "embedded data")
    data = json.loads(raw)
    r = data["report"]
    q = _array(data["positions"], "positions").T
    n, d = q.shape
    axes = r["axes"]
    _check(
        n >= 2 and n == r["rows"] and d > 0 and len(axes) == d and len(set(axes)) == d,
        "target shape",
    )
    _check(all(isinstance(a, str) and a.strip() and a.isprintable() for a in axes), "axis names")
    period = r["period"]
    grid = dict(period=period) if period is not None else dict(times=data["times"])
    t, period = _grid(n, grid.get("times"), period)
    _check(t[0] == 0 and np.array_equal(t, data["times"]), "sample times")
    source = r["source"]
    _check(
        source["last_row"] - source["first_row"] + 1 == n and source["first_row"] >= 0,
        "source span",
    )
    if against is not None:
        labels, origin, values, clock, meta = _load_input(
            against, axes, source["start"], source["stop"], source.get("episode")
        )
        _check(
            meta == source
            and labels == axes
            and origin == r["time_origin"]
            and clock == grid
            and np.array_equal(values, q),
            "selected source data",
        )
    tol = _axes(r["tolerance"], d, "tolerance")
    _check(min(tol) >= 0, "tolerance")
    caps = limits = None
    if "caps" in r:
        limits = Limits(*_array(r["caps"], "caps").T)
        caps = _caps(limits, d)
        _check(np.array_equal(caps, r["caps"]), "caps")
    counts = dict(windows=0, terms=0)
    for k, name in enumerate(_NAMES, 1):
        windows = r[name]
        if n <= k:
            _check(windows is None, "window order")
            continue
        _check(len(windows) == d, "window count")
        for i, w in enumerate(windows):
            _window_bound(q[:, i], t, period, tol[i], k, w)
            counts["windows"] += 1
    groups = dict(r.get("refined", {}))
    _check(set(groups).issubset(_NAMES[: min(3, n - 1)]), "quantity")
    if caps is not None:
        groups["error"] = r["tracking_error"]
    for name, group in groups.items():
        _check(len(group) == d, "witness count")
        for i, w in enumerate(group):
            _verify_terms(q, t, period, tol, caps, name, w, i)
            counts["terms"] += len(w["terms"])
    summary = dict(
        axes=axes,
        rows=n,
        matched_source=against is not None,
        tolerance=tol.tolist(),
        checked=counts,
    )
    if caps is not None:
        summary["caps"] = caps.tolist()
        old = [(w["time_scale"], w["strict_lower"]) for key in _NAMES for w in r[key] or []]
        lower = _combine(r, r, t, period, caps)
        new = [(w["time_scale"], w["strict_lower"]) for key in _NAMES for w in r[key] or []]
        _check(lower == r["time_scale"] and old == new, "combined time factor")
        summary["time_scale"] = lower
    else:
        _check("time_scale" not in r and "tracking_error" not in r, "missing caps")
    if "curve" in r:
        curve = r["curve"]
        verified = verify_curve(q, curve, limits=limits, tolerance=tol, **grid)
        _check(all(curve[key] == v for key, v in verified.items()), "curve claims")
        summary["curve"] = verified
    if at:
        if "curve" not in r:
            raise ValueError("--at needs a report made with --bracket")
        summary["samples"] = [_sample(t, period, r["curve"], v) for v in at]
    return summary


def check_report(path, *, against=None, at=()):
    """Recheck numeric evidence in one HTML file. No script or optimizer runs.

    Provide a separate CSV or LeRobot directory as against to check that
    the embedded selected targets and clock match those source values.
    This does not authenticate the document, axis semantics or chosen caps.
    """
    try:
        return _read(Path(path), None if against is None else Path(against), at)
    except (
        IndexError,
        KeyError,
        AttributeError,
        ZeroDivisionError,
        TypeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise ValueError("invalid motion report data") from exc
