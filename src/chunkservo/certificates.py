"""Offline necessary tracking bounds. Search in floats, verify over rational numbers."""

from __future__ import annotations

import math
import struct
from collections import defaultdict
from fractions import Fraction as F

import numpy as np

from .requirements import _grid
from .spline import Limits, _array, _axes

_NAMES = ("velocity", "acceleration", "jerk")


def _caps(limits, axes):
    if not isinstance(limits, Limits) or limits.lower is not None or limits.upper is not None:
        raise ValueError("supply velocity, acceleration and jerk only in Limits")
    b = limits._resolve(axes)
    return np.column_stack((b.velocity, b.acceleration, b.jerk))


def _down(value):
    if value <= 0:
        return 0.0
    try:
        candidate = float(value)
    except OverflowError:
        return math.nextafter(math.inf, 0.0)
    return math.nextafter(candidate, 0.0) if F(candidate) > value else candidate


def _scale_floor(target, costs):
    """Largest binary64 s with B1*s+B2*s²+B3*s³ <= target.

    All three costs are nonnegative. Clear the denominators once and use
    integer comparisons even at the boundary, where rounded roots may lie
    on the wrong side of one. Positive IEEE 754 encodings sort by value.
    """
    if target <= 0 or not any(costs):
        return 0.0
    denom = math.lcm(*(v.denominator for v in [target, *costs]))
    r, a, b, c = (v.numerator * (denom // v.denominator) for v in [target, *costs])

    def real(bits):
        return struct.unpack(">d", struct.pack(">Q", bits))[0]

    lo, hi = 0, 0x7FF0000000000000  # positive zero up to, but excluding, infinity
    while hi - lo > 1:
        mid = (lo + hi) // 2
        p, q = real(mid).as_integer_ratio()
        if ((c * p + b * q) * p + a * q * q) * p <= r * q * q * q:
            lo = mid
        else:
            hi = mid
    return real(lo)


def _validate(witness, axes, rows):
    if not isinstance(witness, dict):
        raise ValueError("expected a witness object")
    axis, sub, name = (witness.get(k) for k in ("axis", "substeps", "quantity"))
    if type(axis) is not int or not 0 <= axis < axes or type(sub) is not int or sub < 1:
        raise ValueError("invalid witness axis or substeps")
    if name not in (*_NAMES, "error") or (name != "error" and sub != 1):
        raise ValueError("invalid witness quantity")
    if not isinstance(witness.get("terms"), list):
        raise ValueError("expected a list of terms")
    for term in witness["terms"]:
        if not isinstance(term, list) or len(term) != 3:
            raise ValueError("expected [order, start, weight]")
        k, i, a = term
        if (
            type(k) is not int
            or not 1 <= k <= 3
            or type(i) is not int
            or not 0 <= i <= (rows - 1) * sub - k
            or type(a) not in (int, float)
            or (type(a) is float and not math.isfinite(a))
            or (name != "error" and _NAMES[k - 1] != name)
        ):
            raise ValueError("invalid witness term")
    return axis, sub, name


def _evaluate(q, t, period, tolerance, caps, witness):
    """Evaluate any weights, including those from an inaccurate solver.

    Each term is k! times a divided difference, scaled by h**k.
    A common target error affects each position only once, after summing
    coefficients. Cancellation is essential to the bound.
    """
    sub = witness["substeps"]
    h = (F(period) if period is not None else F(t[1]) - F(t[0])) / sub

    def time(i):
        if period is not None:
            return i * h
        j, r = divmod(i, sub)
        a = F(t[j])
        return a if not r else a + (F(t[j + 1]) - a) * F(r, sub)

    beta = defaultdict(F)
    costs = [F(0), F(0), F(0)]
    for k, i, weight in witness["terms"]:
        a = F(weight)
        if period is not None:
            for j in range(k + 1):
                beta[i + j] += a * (-1) ** (k - j) * math.comb(k, j)
        else:
            knots = [time(i + j) for j in range(k + 1)]
            for j, s in enumerate(knots):
                denom = math.prod(s - z for z in knots if z != s)
                beta[i + j] += a * math.factorial(k) * h**k / denom
        costs[k - 1] += abs(a) * h**k * (F(caps[k - 1]) if caps is not None else 1)

    center, uncertainty = F(0), F(0)
    support = set()
    for i, b in beta.items():
        if not b:
            continue
        j = (i + sub // 2) // sub
        support.add(j)
        center += b * F(q[j])
        uncertainty += abs(b)
        if sub > 1:
            # No interpolation assumption. The unknown sample is within
            # V * elapsed time of the nearest target's true position.
            costs[0] += abs(b) * F(caps[0]) * abs(time(i) - time(j * sub))
    budget = sum(costs)
    target = abs(center) - F(tolerance) * uncertainty
    if caps is not None:
        lower = (abs(center) - budget) / uncertainty if uncertainty else 0
    else:
        lower = target / budget if budget else 0
    return _down(lower), sorted(support), target, costs


def _verify(positions, witness, times, period, tolerance, limits, stretch):
    q = _array(positions, "positions")
    if q.ndim != 2 or len(q) < 2 or q.shape[1] < 1:
        raise ValueError("expected at least two rows and one axis")
    t, period = _grid(len(q), times, period)
    axis, _, name = _validate(witness, q.shape[1], len(q))
    tol = _axes(tolerance, q.shape[1], "tolerance")
    if np.any(tol < 0):
        raise ValueError("tolerance cannot be negative")
    caps = _caps(limits, q.shape[1])[axis] if stretch or name == "error" else None
    lower, _, target, costs = _evaluate(
        q[:, axis], t, period, tol[axis], caps if name == "error" else None, witness
    )
    if stretch:
        return _witness_scale(name, target, costs, caps)
    return lower


def verify_bound(positions, witness, *, times=None, period=None, tolerance=0.0, limits=None):
    """Recompute a lower bound from its terms without SciPy.

    Supply the same target positions, clock and per-axis assumptions used for
    the search. The returned float is rounded down. Stored minimum and row
    labels are ignored. For an error witness the derivative caps are required.
    """
    return _verify(positions, witness, times, period, tolerance, limits, False)


def _witness_scale(name, target, costs, caps):
    return _clock_bound(name, target, costs, caps)[0]


def _clock_bound(name, target, costs, caps):
    """Return a downward rounded factor and whether equality is excluded."""
    if name != "error":
        costs = [v * F(c) for v, c in zip(costs, caps, strict=True)]
    floor = _scale_floor(target, costs)
    strict = any(costs) and target > sum(v * F(floor) ** k for k, v in enumerate(costs, 1))
    return floor, strict


def verify_time_scale(positions, witness, *, limits, times=None, period=None, tolerance=0.0):
    """Verify a lower bound on uniform time scaling without SciPy.

    Multiply all time intervals by the same positive factor. Any trajectory
    within the position tolerance and all three caps needs at least this
    factor. No statement is made about nonuniform retiming.
    """
    return _verify(positions, witness, times, period, tolerance, limits, True)


def _operators(sp, t, period, sub, orders):
    """Sparse divided differences on the observed grid and optional free nodes."""
    n = (len(t) - 1) * sub + 1
    grid = np.arange(n)
    source = (grid + sub // 2) // sub
    h = (period if period is not None else t[1] - t[0]) / sub
    if period is None:
        stamps = np.interp(grid / sub, np.arange(len(t)), t - t[0])
        widths = np.diff(stamps)
        if not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("rescale times before refinement")
        distance = np.abs(stamps - stamps[source * sub])
    else:
        distance = np.abs(grid - source * sub) * h
    matrix = sp.eye(n, format="csr")
    blocks = []
    for k in range(1, max(orders) + 1):
        w = np.ones(n - k) if period is not None else (k * h) / (stamps[k:] - stamps[:-k])
        matrix = sp.diags([-w, w], [0, 1], shape=(n - k, n - k + 1)) @ matrix
        if k in orders:
            blocks.append(matrix)
    return sp.vstack(blocks, format="csr"), source, distance, h


def _weights(sp, linprog, q, tol, caps, operators, orders):
    d, source, distance, h = operators
    m, n = d.shape
    # Center positions and scale typical deviations for the floating search.
    # The certificate is verified on the unscaled original values.
    scale = max(float(np.ptp(q)), float(tol) if caps is None else 0.0, 1e-12) / 1000
    y = (q[source] - q[0]) / scale
    rows = sp.vstack([d, -d])
    if caps is None:
        a = sp.hstack([rows, -np.ones((2 * m, 1))], format="csr")
        rhs = np.zeros(2 * m)
        bounds = [*zip(y - tol / scale, y + tol / scale, strict=True), (0, None)]
    else:
        # Minimize a common uniform position error. Free intermediate nodes
        # are constrained only by derivative limits and distance to a sample.
        budgets = np.repeat([caps[k - 1] * h**k / scale for k in orders], [n - k for k in orders])
        eye = sp.eye(n)
        a = sp.bmat(
            [[rows, sp.csr_matrix((2 * m, 1))], [sp.vstack([eye, -eye]), -np.ones((2 * n, 1))]],
            format="csr",
        )
        slack = distance * caps[0] / scale
        rhs = np.r_[budgets, budgets, y + slack, -y + slack]
        bounds = [(None, None)] * n + [(0, None)]
    for method in ("highs", "highs-ipm"):
        result = linprog(np.r_[np.zeros(n), 1.0], A_ub=a, b_ub=rhs, bounds=bounds, method=method)
        if result.success:
            break
    if not result.success:
        raise ValueError(f"bound search failed ({result.message}). Try rescaling the positions.")
    signed = result.ineqlin.marginals[:m] - result.ineqlin.marginals[m : 2 * m]
    if not np.isfinite(signed).all():
        raise ValueError("nonfinite search weights")
    peak = float(np.max(np.abs(signed)))
    terms = []
    offset = 0
    for k in orders:
        block = signed[offset : offset + n - k]
        for i in np.flatnonzero(np.abs(block) > peak * 1e-11):
            terms.append([k, int(i), float(block[i])])
        offset += n - k
    return terms


def _search(q, t, period, tol, refine, limits, substeps, windows):
    try:
        import scipy.sparse as sp
        from scipy.optimize import linprog
    except ImportError as exc:
        raise ValueError("install chunkservo[analysis] to use --refine or --limits") from exc
    caps = _caps(limits, q.shape[1]) if limits is not None else None

    def run(orders, sub, name):
        ops = _operators(sp, t, period, sub, orders)
        out = []
        for axis, y in enumerate(q.T):
            cap = caps[axis] if name == "error" else None
            terms = _weights(sp, linprog, y, tol[axis], cap, ops, orders)
            witness = dict(quantity=name, axis=axis, substeps=sub, terms=terms)
            value, rows, target, costs = _evaluate(y, t, period, tol[axis], cap, witness)
            if caps is not None:
                witness["time_scale"], witness["strict_lower"] = _clock_bound(
                    name, target, costs, caps[axis]
                )
            out.append(dict(minimum=value, rows=rows, **witness))
        return out

    results = {}
    orders = list(range(1, min(4, len(q))))
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            if refine:
                results["refined"] = {_NAMES[k - 1]: run([k], 1, _NAMES[k - 1]) for k in orders}
            if limits is not None:
                results["caps"] = caps.tolist()
                results["tracking_error"] = run(
                    list(range(1, min(4, (len(q) - 1) * substeps + 1))), substeps, "error"
                )
                results["time_scale"] = _combine(windows, results, t, period, caps)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("bound search exceeds numerical range, rescale inputs") from exc
    return results


def _combine(windows, results, t, period, caps):
    candidates = []
    for k, name in enumerate(_NAMES):
        for axis, w in enumerate(windows[name] or []):
            costs = [F(0)] * 3
            costs[k] = F(1)
            w["time_scale"], w["strict_lower"] = _clock_bound(
                name, F(w["minimum"]), costs, caps[axis]
            )
            candidates.append((w["time_scale"], w["strict_lower"], axis, "window", name))
        for w in results.get("refined", {}).get(name, []):
            candidates.append((w["time_scale"], w["strict_lower"], w["axis"], "refined", name))
    for w in results["tracking_error"]:
        candidates.append(
            (w["time_scale"], w["strict_lower"], w["axis"], "tracking_error", "error")
        )
    value, strict, axis, method, quantity = max(candidates, key=lambda c: c[:2])
    duration = F(period) * (len(t) - 1) if period is not None else F(t[-1]) - F(t[0])
    return dict(
        minimum=value,
        strict_lower=strict,
        conflict=value > 1 or (value == 1 and strict),
        axis=axis,
        method=method,
        quantity=quantity,
        minimum_duration=_down(F(value) * duration),
    )
