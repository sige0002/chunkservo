"""A small, strictly convex position QP per axis, one common clock."""

from __future__ import annotations

from functools import lru_cache

import daqp
import numpy as np

from .spline import Vector, _Bounds


@lru_cache(maxsize=48)
def _operators(n: int, smoothness: float) -> tuple[Vector, ...]:
    """Build the time-invariant QP, eliminating fixed and repeated controls."""
    # P = K @ [inherited[0:3], free[0:n-2]]. Last three rows are identical.
    k = np.eye(n + 1)[np.minimum(np.arange(n + 3), n)]
    # Values at the knots, including both ends.
    m = (k[:-2] + 4 * k[1:-1] + k[2:]) / 6
    d3 = np.diff(k, 3, axis=0)
    h = m.T @ m + smoothness * (d3.T @ d3)
    # Omit fixed-only rows and trailing zero rows. Each row is a forward
    # difference of order 1, 2 or 3 in the dimensionless control vector.
    d = np.vstack([np.diff(k, r, axis=0)[3 - r : n] for r in (1, 2, 3)])
    return tuple(
        np.ascontiguousarray(t) for t in (h[3:, 3:], h[3:, :3], m[:, 3:].T, d[:, 3:], d[:, :3])
    )


def _fit(
    inherited: Vector,
    targets: Vector,
    h: float,
    bounds: _Bounds,
    smoothness: float,
    endpoint: bool = False,
    tolerance: Vector | None = None,
) -> Vector | None:
    """Return *new* controls after the three inherited points. None rejects all axes."""
    n, dof = len(targets) - 1, targets.shape[1]
    hess, cross, track, rows, fixed = _operators(n, smoothness)
    # Translate by the splice's third control, then normalize each joint using
    # the smallest permitted change to keep the tightest derivative bound O(1).
    span = np.stack((h * bounds.velocity, h * h * bounds.acceleration, h**3 * bounds.jerk))
    if not np.isfinite(span).all() or np.any(span <= 0):
        return None
    scale = span.min(axis=0)
    base = inherited[-1]
    anchor = (inherited - base) / scale
    goal = (targets - base) / scale
    if not np.isfinite(goal).all() or not np.isfinite(anchor).all() or abs(goal).max() > 1e9:
        return None
    linear = (cross @ anchor - track @ goal).T.copy()
    # Leave a small relative margin for the solver and conversion back to user units.
    radius = np.repeat((1.0 - 1e-5) * span / scale, [n - 2, n - 1, n], axis=0)
    offset = fixed @ anchor
    rhs = np.empty((2, dof, n - 2 + len(rows)))
    rhs[0, :, : n - 2] = ((bounds.lower - base) / scale)[:, None]
    rhs[1, :, : n - 2] = ((bounds.upper - base) / scale)[:, None]
    rhs[0, :, n - 2 :] = (-radius - offset).T
    rhs[1, :, n - 2 :] = (radius - offset).T
    np.clip(rhs, -1e24, 1e24, out=rhs)
    if not np.isfinite(linear).all() or not np.isfinite(rhs).all():
        return None
    result = np.empty((n, dof))
    pinned = np.zeros(dof, dtype=bool)
    soft = None
    if endpoint:
        # The last free control is repeated three times and equals q(rest_at).
        # DAQP marks a simple equality with the active + immutable bits.
        sense = np.zeros(rhs.shape[2], dtype=np.int32)
        sense[n - 3] = 5
    for axis in range(dof):
        if endpoint:
            pos = targets[-1, axis]
            lo, hi = rhs[:, axis].copy()
            target = goal[-1, axis]
            if bounds.lower[axis] <= pos <= bounds.upper[axis]:
                lo[n - 3] = hi[n - 3] = target
                x, _, flag, _ = daqp.solve(
                    hess,
                    linear[axis],
                    rows,
                    hi,
                    lo,
                    sense,
                    primal_tol=1e-9,
                    dual_tol=1e-9,
                    iter_limit=1000,
                )
                if flag == 1 and np.isfinite(x).all() and abs(x[-1] - target) <= 1e-7:
                    result[:-2, axis] = x
                    pinned[axis] = True
                    continue
            # A feasible tolerance band may exist even when the center does not.
            if tolerance is not None and tolerance[axis] > 0.0:
                radius_end = tolerance[axis] / scale[axis]
                # Leave roundoff slack for the independent check in user units.
                r = radius_end * (1.0 - 1e-10)
                lo[n - 3] = max(rhs[0, axis, n - 3], target - r)
                hi[n - 3] = min(rhs[1, axis, n - 3], target + r)
                if lo[n - 3] < hi[n - 3]:
                    x, _, flag, _ = daqp.solve(
                        hess,
                        linear[axis],
                        rows,
                        hi,
                        lo,
                        primal_tol=1e-9,
                        dual_tol=1e-9,
                        iter_limit=1000,
                    )
                    if flag == 1 and np.isfinite(x).all():
                        result[:-2, axis] = x
                        continue
            # When the hard target cannot be used, prioritize reducing its
            # residual. The finite penalty is not a reachability proof.
            if soft is None:
                soft = hess.copy()
                soft[-1, -1] += 4096
            penalized = linear[axis].copy()
            penalized[-1] -= 4096 * target
            x, _, flag, _ = daqp.solve(
                soft,
                penalized,
                rows,
                rhs[1, axis],
                rhs[0, axis],
                primal_tol=1e-9,
                dual_tol=1e-9,
                iter_limit=1000,
            )
            if flag == 1 and np.isfinite(x).all():
                result[:-2, axis] = x
                continue
        # Fall back only on this axis. Report the error even if the caller
        # subsequently rejects the whole packet for missing its budget.
        x, _, flag, _ = daqp.solve(
            hess,
            linear[axis],
            rows,
            rhs[1, axis],
            rhs[0, axis],
            primal_tol=1e-9,
            dual_tol=1e-9,
            iter_limit=1000,
        )
        if flag != 1 or not np.isfinite(x).all():
            return None
        result[:-2, axis] = x
    result[-2:] = result[-3]
    result = result * scale + base
    result[-3:, pinned] = targets[-1, pinned]
    # Restore active position bounds after roundoff. The caller rechecks all
    # derivative bounds on the exact array that will be handed to the sampler.
    return np.clip(result, bounds.lower, bounds.upper)


def _resample(t: Vector, q: Vector, knots: Vector, initial: Vector) -> Vector:
    """Resample retained waypoints on the uniform grid without reviving old rows."""
    if t[0] > knots[0]:
        t = np.r_[knots[0], t]
        q = np.vstack((initial, q))
    # Hold the final retained target through the terminal knot.
    return np.column_stack([np.interp(knots, t, col) for col in q.T])
