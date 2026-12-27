"""Sufficient duration from an explicit C² cubic B-spline on the target clock.

The LP is only a search. A separate rational check evaluates every tolerance
and the derivative extrema, including the interval interiors.
"""

from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np

from .certificates import _caps, _scale_floor
from .requirements import _grid
from .spline import _array, _axes


def _extend(t):
    """Three extra knots on each side. The first and last target are not clamped."""
    left, right = t[1] - t[0], t[-1] - t[-2]
    return [t[0] - k * left for k in (3, 2, 1)] + list(t) + [t[-1] + k * right for k in (1, 2, 3)]


def _basis(knots, n):
    # Values of the three nonzero cubic basis functions at knot i+3.
    data = []
    for i in range(n):
        a, b, c, d, e = knots[i + 1 : i + 6]
        left = (d - c) ** 2 / ((d - a) * (d - b))
        right = (c - b) ** 2 / ((d - b) * (e - b))
        data.append((left, 1 - left - right, right))
    return data


def _uniform(q, c, h):
    # All binary64 inputs share a power-of-two denominator. Use integer
    # differences before taking maxima, also when positions have a large offset.
    pairs = [float(x).as_integer_ratio() for x in [*q, *c]]
    denom = max(v for _, v in pairs)
    numbers = [a * (denom // b) for a, b in pairs]
    n = len(q)
    p = numbers[n:]
    error = max(abs(p[i] + 4 * p[i + 1] + p[i + 2] - 6 * numbers[i]) for i in range(n))
    speed = [p[i + 2] - p[i] for i in range(n)]  # numerator, denominator 2*denom*h
    acc = [p[i + 2] - 2 * p[i + 1] + p[i] for i in range(n)]
    jerk = [b - a for a, b in zip(acc[:-1], acc[1:], strict=True)]
    top, bottom = max(map(abs, speed)), 1
    for i, j in enumerate(jerk):
        # A velocity extremum inside a segment needs a sign change
        # in the linear acceleration. Evaluate at its exact zero.
        if acc[i] * acc[i + 1] < 0:
            a, b = abs(speed[i] * j - acc[i] ** 2), abs(j)
            if a * bottom > top * b:
                top, bottom = a, b
    return F(error, 6 * denom), [
        F(top, 2 * denom * bottom) / h,
        F(max(map(abs, acc)), denom) / h**2,
        F(max(map(abs, jerk)), denom) / h**3,
    ]


def _irregular(q, c, t):
    knots = _extend(t)
    coeff = list(map(F, c))
    error = F(0)
    for i, (a, b, d) in enumerate(_basis(knots, len(q))):
        value = a * coeff[i] + b * coeff[i + 1] + d * coeff[i + 2]
        error = max(error, abs(value - F(q[i])))
    derivatives = []
    for k in (1, 2, 3):
        coeff = [
            (4 - k) * (coeff[j + 1] - coeff[j]) / (knots[j + 4] - knots[j + k])
            for j in range(len(coeff) - 1)
        ]
        derivatives.append(coeff)
    v, acc, jerk = derivatives
    speeds = []
    for i, stamp in enumerate(t):
        left = stamp - knots[i + 2]
        right = knots[i + 4] - stamp
        speeds.append((right * v[i] + left * v[i + 1]) / (left + right))
    for i, j in enumerate(jerk):
        if acc[i] * acc[i + 1] < 0:
            speeds.append(speeds[i] - acc[i] ** 2 / (2 * j))
    return error, [max(map(abs, values)) for values in (speeds, acc, jerk)]


def _up(value):
    try:
        candidate = float(value)
    except OverflowError as exc:
        raise ValueError("upper bound outside numerical range") from exc
    candidate = math.nextafter(candidate, math.inf) if F(candidate) < value else candidate
    if not math.isfinite(candidate):
        raise ValueError("upper bound outside numerical range")
    return candidate


def _sufficient(peak, cap, k):
    # Smallest positive scale whose k-th power pays for this derivative.
    costs = [F(0)] * 3
    costs[k - 1] = cap
    s = _scale_floor(peak, costs)
    if F(s) ** k * cap < peak:
        s = math.nextafter(s, math.inf)
    if not math.isfinite(s):
        raise ValueError("required scale outside numerical range")
    return s


def verify_curve(positions, curve, *, limits, tolerance, times=None, period=None):
    """Check a candidate with no optimizer or SciPy dependency.

    Only the supplied positions, clock, limits, tolerance and controls are
    used. Recompute a sufficient uniform time factor. A smaller claimed
    duration in the input is ignored. The duration rounds upward to a
    representable number of seconds. No endpoint derivatives are imposed.
    """
    q = _array(positions, "positions")
    if q.ndim != 2 or len(q) < 2 or q.shape[1] < 1:
        raise ValueError("expected at least two rows and one axis")
    t, period = _grid(len(q), times, period)
    tol = _axes(tolerance, q.shape[1], "tolerance")
    if np.any(tol < 0):
        raise ValueError("tolerance cannot be negative")
    caps = _caps(limits, q.shape[1])
    if not isinstance(curve, dict) or curve.get("kind") != "cubic_bspline":
        raise ValueError("expected a cubic_bspline curve")
    c = _array(curve.get("controls"), "controls")
    if c.shape != (len(q) + 2, q.shape[1]):
        raise ValueError("expected two more control rows than targets and one column per axis")
    exact_times = list(map(F, t)) if period is None else None
    duration = exact_times[-1] - exact_times[0] if period is None else (len(q) - 1) * F(period)
    errors = []
    derivatives = []
    factor = 0.0
    for axis, values in enumerate(q.T):
        if period is not None:
            error, peaks = _uniform(values, c[:, axis], F(period))
        else:
            error, peaks = _irregular(values, c[:, axis], exact_times)
        if error > F(tol[axis]):
            raise ValueError(f"curve exceeds the sample tolerance on axis {axis}")
        for k, peak in enumerate(peaks, 1):
            factor = max(factor, _sufficient(peak, F(caps[axis, k - 1]), k))
        errors.append(_up(error))
        derivatives.append(peaks)
    # Constant curves work on every positive clock. Return the input clock.
    factor = factor or 1.0
    s = F(factor)
    scaled = []
    for axis, peaks in enumerate(derivatives):
        bounds = [_up(x / s**k) for k, x in enumerate(peaks, 1)]
        if any(b > cap for b, cap in zip(bounds, caps[axis], strict=True)):
            raise ValueError("curve verification failed")
        scaled.append(bounds)
    return dict(time_scale=factor, duration=_up(s * duration), error=errors, peaks=scaled)


def checked_spline(positions, curve, *, limits, tolerance, times=None, period=None):
    """Return a SciPy BSpline on the independently checked clock for offline replay.

    Time starts at zero. The scaled sample times are `spline.t[3:-3]`.
    Outside the interval the spline returns NaN. Its floating-point evaluations
    approximate the exact curve checked by verify_curve. Endpoints are free.
    """
    check = verify_curve(
        positions, curve, limits=limits, tolerance=tolerance, times=times, period=period
    )
    try:
        from scipy.interpolate import BSpline
    except ImportError as exc:
        raise ValueError("install chunkservo[analysis] for spline evaluation") from exc
    t, period = _grid(len(positions), times, period)
    end = F(check["duration"])
    if period is None:
        ticks = [(F(v) - F(t[0])) * end / (F(t[-1]) - F(t[0])) for v in t]
    else:
        ticks = [i * end / (len(t) - 1) for i in range(len(t))]
    try:
        knots = np.asarray(_extend(ticks), dtype=float)
    except OverflowError as exc:
        raise ValueError("scaled knots outside numerical range") from exc
    if not np.isfinite(knots).all() or not (np.diff(knots) > 0).all():
        raise ValueError("scaled knots outside numerical range")
    return BSpline(knots, np.asarray(curve["controls"], dtype=float).copy(), 3, extrapolate=False)


def _matrices(sp, t, period):
    n = len(t)
    if period is not None:
        h = period
        knots = np.arange(n + 6, dtype=float)
    else:
        h = t[1] - t[0]
        knots = np.asarray(_extend((t - t[0]) / h))
    weights = np.array(_basis(knots, n))
    positions = sp.diags(weights.T, [0, 1, 2], shape=(n, n + 2), format="csr")
    matrix = sp.eye(n + 2, format="csr")
    blocks = []
    for k in (1, 2, 3):
        m = n + 2 - k
        w = (4 - k) / (knots[4 : 4 + m] - knots[k : k + m])
        matrix = sp.diags([-w, w], [0, 1], shape=(m, m + 1), format="csr") @ matrix
        blocks.append(matrix)
    return positions, sp.vstack(blocks, format="csr"), h


def _linear_fit(sp, solver, rows, target, extra, slack):
    # u >= -1/3 already follows from the two jerk inequalities.
    n = rows.shape[1]
    cost = np.r_[np.zeros(n - 1), 1.0]
    rhs = np.r_[target + slack, -target + slack, np.ones(2 * extra)]
    settings = solver.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.direct_solve_method = "qdldl"
    model = solver.DefaultSolver(
        sp.csc_matrix((n, n)),
        cost,
        rows.tocsc(),
        rhs,
        [solver.NonnegativeConeT(len(rhs))],
        settings,
    )
    result = model.solve()
    if result.status not in (solver.SolverStatus.Solved, solver.SolverStatus.AlmostSolved):
        return None
    return np.asarray(result.x[:-1])


def _axis(sp, solver, matrices, y, tol, caps, guess, uniform):
    positions, d, h = matrices
    n = len(y)
    middle = float(y.min()) * 0.5 + float(y.max()) * 0.5
    if all(abs(F(middle) - F(v)) <= F(tol) for v in y):
        return np.full(n + 2, middle), "constant"
    if tol <= 0:
        raise ValueError("use positive position tolerance for --bracket")
    if (n == 2 or uniform) and abs(F(y[-1]) - F(y[0])) > 2 * F(tol):
        # Try a line joining the two closest endpoints of disjoint bands.
        # Use a common binary grid so all controls lie on one line,
        # including when the required travel is extremely small.
        sign = 1 if y[-1] > y[0] else -1
        left = F(y[0]) + sign * F(tol)
        right = F(y[-1]) - sign * F(tol)
        gap = abs(left - right)
        scale = float(max(abs(left), abs(right)) + 2 * gap)
        unit = F(math.ulp(scale))
        x = math.floor(sign * left / unit) * unit
        step = math.ceil((sign * right - x) / ((n - 1) * unit)) * unit
        if all(abs(sign * (x + i * step) - F(v)) <= F(tol) for i, v in enumerate(y)):
            line = [sign * (x + i * step) for i in range(-1, n + 1)]
            if all(F(float(p)) == p for p in line):
                return np.array(line, dtype=float), "affine"
    # For a uniform clock multiplier g*(1+u), order k gets a budget
    # proportional to g**k*(1+u)**k. The tangent 1+k*u is conservative.
    # Minimize u, then optionally re-center once. A fit only supplies
    # control positions. Its actual clock is certified independently.
    target = (y - middle) / tol
    orders = np.repeat([1, 2, 3], [n + 1, n, n - 1])
    scale = guess
    best, upper = None, math.inf
    for _ in range(2):
        unit = h * scale
        budgets = np.repeat(
            [cap * unit**k / tol for k, cap in enumerate(caps, 1)], [n + 1, n, n - 1]
        )
        if not np.isfinite(budgets).all() or np.any(budgets <= 0):
            raise ValueError("rescale data for the cubic fit")
        norm = sp.diags(1 / budgets) @ d
        column = -orders[:, None]
        rows = sp.bmat(
            [[positions, None], [-positions, None], [norm, column], [-norm, column]], format="csr"
        )
        candidate = None
        for slack in (0.999999, 0.999):
            answer = _linear_fit(sp, solver, rows, target, d.shape[0], slack)
            if answer is None:
                continue
            c = middle + answer * tol
            if np.isfinite(c).all() and np.max(abs(positions @ c - y)) <= tol:
                candidate = c
                break
        if candidate is None:
            break
        needed = scale * float(np.max(np.abs(norm @ ((candidate - middle) / tol)) ** (1 / orders)))
        if needed < upper:
            best, upper = candidate, needed
        if upper <= guess * 1.01:
            break
        scale = upper
    if best is not None:
        return best, "tangent"
    # A valid interpolating fallback with zero acceleration at both ends.
    # This is subject to the very same rational verification.
    natural = sp.vstack([d[n + 1, :], positions, d[2 * n, :]], format="csc")
    c = sp.linalg.spsolve(natural, np.r_[0.0, y, 0.0])
    if not np.isfinite(c).all():
        raise ValueError("cubic search inconclusive. Rescale the data or increase tolerance")
    return c, "natural"


def _fit_curve(q, t, period, tol, limits, lower):
    import scipy.sparse as sp

    try:
        import clarabel
    except ImportError as exc:
        raise ValueError("install chunkservo[analysis] for --bracket") from exc

    caps = _caps(limits, q.shape[1])
    guess = lower if lower > 0 else 1.0
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            matrices = _matrices(sp, t, period)
            candidates = [
                _axis(sp, clarabel, matrices, y, tol[j], caps[j], guess, period is not None)
                for j, y in enumerate(q.T)
            ]
            c = np.column_stack([v[0] for v in candidates])
            curve = dict(kind="cubic_bspline", controls=c.tolist(), fit=[v[1] for v in candidates])
            grid = dict(times=t) if period is None else dict(period=period)
            certificate = verify_curve(q, curve, **grid, limits=limits, tolerance=tol)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("cubic fit outside numerical range") from exc
    if certificate["time_scale"] < lower:
        raise ValueError("inconsistent time bounds. Check the scale and input data")
    return dict(**curve, **certificate)
