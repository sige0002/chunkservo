"""Improve a proposed queue splice using only positions on one tick grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import daqp
import numpy as np
from numpy.typing import DTypeLike, NDArray

from .actions import _columns, _index, _matrix, decode_actions
from .spline import Vector, _readonly

# Bound dense QP workspace even if a caller passes an entire rollout.
_BLOCK = 32
_PRIMAL_TOL = 1e-10
_ROUNDING = 64 * np.finfo(float).eps
Positions = Vector | NDArray[np.float32]


@dataclass(frozen=True, slots=True, eq=False)
class HandoffStats:
    """One column per selected axis. Differences are in position units per tick^k."""

    peaks: Vector
    peak_rows: NDArray[np.int64]
    rmse: Vector
    rms_d3: Vector | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Handoff:
    """The full unconsumed suffix and measurements around the editable prefix."""

    commands: Positions
    baseline: Positions
    targets: Positions
    axes: tuple[int, ...]
    steps: int
    skipped: int
    history_rows: int
    before: HandoffStats
    after: HandoffStats
    fallback_axes: tuple[int, ...]


def _differences(path: Vector, past: int, n: int) -> list[Vector]:
    # Keep exactly the stencils that touch a free row, including both seams.
    # Difference of order k at index i uses rows i to i+k inclusive.
    return [
        np.diff(path, k, axis=0)[max(0, past - k) : past + n] for k in range(1, min(4, len(path)))
    ]


def _rms(values: Vector, scale: Vector) -> Vector:
    # Normalize before squaring to handle large but otherwise finite inputs.
    mean_square = np.mean((values / np.where(scale > 0, scale, 1)) ** 2, axis=0)
    return _readonly(scale * np.sqrt(mean_square))


def _stats(path: Vector, goal: Vector, past: int, n: int) -> HandoffStats:
    diff = _differences(path, past, n)
    peaks = np.stack([abs(d).max(axis=0) for d in diff])
    # Report the last row of the maximizing stencil, relative to first unsent.
    rows = np.stack([abs(d).argmax(axis=0) + max(0, k - past) for k, d in enumerate(diff, 1)])
    rows.setflags(write=False)
    error = abs(path[past : past + n] - goal[:n])
    rmse = _rms(error, error.max(axis=0))
    rms_d3 = _rms(diff[2], peaks[2]) if len(diff) == 3 else None
    return HandoffStats(_readonly(peaks), rows, rmse, rms_d3)


def _lower_d3(path: Vector, original: Vector) -> NDArray[np.bool_]:
    """Compare squared sums with a common power-of-two scale per axis."""
    # Up to three samples precede and follow the prefix, so every order-three
    # stencil here touches the editable part of the path.
    current = np.diff(path, 3, axis=0)
    peak = np.maximum(abs(current).max(axis=0), abs(original).max(axis=0))
    exponent = np.frexp(peak)[1]
    a, b = np.ldexp(original, -exponent), np.ldexp(current, -exponent)
    # If the commands changed, require a measurable decrease. An unchanged
    # large peak can otherwise mask an increase elsewhere in the sum.
    before, after = (np.sum(x * x, axis=0) for x in (a, b))
    return after < before * (1 - _ROUNDING)


def _retreat(q: Vector, base: Vector, dtype: np.dtype, units: int) -> Vector:
    """Move a rejected, rounded column a small distance toward the original."""
    if units == 1:
        return np.nextafter(q, base, dtype=dtype).astype(float)
    # Retreat along the correction ray by a few rounding units, measured at
    # the largest changed coordinate. Stay between the two stored positions.
    change = base - q
    length = abs(change).max(axis=0)
    peak = np.where(change != 0, np.maximum(abs(q), abs(base)), 0).max(axis=0)
    distance = np.minimum(length, peak * (units * np.finfo(dtype).eps))
    fraction = distance / np.where(length > 0, length, 1)
    return np.clip(q + change * fraction, np.minimum(q, base), np.maximum(q, base))


@lru_cache(maxsize=64)
def _design(past: int, n: int, future: int) -> tuple[Vector, Vector, Vector]:
    select = np.eye(past + n + future)[:, past : past + n]
    operators = _differences(select, past, n)
    lengths = [len(d) for d in operators]
    # Variables are per-tick corrections followed by the three peak fractions.
    peaks = np.repeat(-np.eye(len(lengths)), lengths, axis=0)
    hessian = np.diag(np.r_[np.full(n, 2 / n), np.full(len(lengths), 1e-3)])
    return np.vstack(operators), peaks, hessian


def _block(path: Vector, goal: Vector, past: int, limit_rms_d3: bool) -> NDArray[np.bool_]:
    """Modify a small block in place, keeping the original on numerical failure."""
    n = len(goal)
    base = path[past : past + n]
    gap = goal - base
    scale = abs(gap).max(axis=0)
    changed = scale > 0
    if not changed.any():
        return changed
    diff = _differences(path, past, n)
    orders = len(diff)
    caps = np.stack([abs(d).max(axis=0) for d in diff])
    operator, peaks, hessian = _design(past, n, len(path) - n - past)
    offsets = np.vstack(diff)
    lengths = [len(d) for d in diff]
    fallback = np.zeros(len(scale), dtype=bool)

    for j in np.flatnonzero(changed):
        s = scale[j]
        # Very small or zero caps can make the scaled problem singular.
        if caps[:, j].min() <= s * 1e-6 or caps[:, j].max() * 1e-6 >= s:
            fallback[j] = True
            continue
        d = gap[:, j] / s
        bound = np.repeat(caps[:, j], lengths)
        normalized = operator * (s / bound)[:, None]
        a = np.block([[normalized, peaks], [-normalized, peaks]])
        b = offsets[:, j] / bound
        f = np.r_[-2 * d / n, np.ones(orders)]
        matrix = hessian
        if limit_rms_d3 and orders == 3:
            # Add the ratio of proposed to original third-difference energy.
            # Copy the shared design before adding this axis-specific term.
            m = lengths[2]
            op, ref = normalized[-m:], b[-m:]
            weight = 2 / (ref @ ref)
            matrix = hessian.copy()
            matrix[:n, :n] += weight * (op.T @ op)
            f[:n] += weight * (op.T @ ref)
        lower = np.r_[np.minimum(d, 0), np.zeros(orders), np.full(len(a), -1e20)]
        upper = np.r_[np.maximum(d, 0), np.ones(orders), -b, b]
        # Leave room for rounding where possible. A tight peak may be forced
        # by a fixed point, so retry that case on the closed feasible set.
        for margin in (1e-7, 0.0):
            upper[n : n + orders] = 1 - margin
            z, _, flag, _ = daqp.solve(
                matrix, f, a, upper, lower, primal_tol=_PRIMAL_TOL, dual_tol=1e-10, iter_limit=1000
            )
            if flag == 1 and np.isfinite(z).all():
                lo, hi = np.minimum(base[:, j], goal[:, j]), np.maximum(base[:, j], goal[:, j])
                correction = z[:n]
                if limit_rms_d3 and orders == 3:
                    # A solver residual on a fixed tick can push a tight
                    # stencil over its cap. Snap tiny corrections to zero
                    # and leave the same fractional margin on the others.
                    correction = np.where(
                        abs(correction) <= _PRIMAL_TOL, 0, correction * (1 - _PRIMAL_TOL)
                    )
                    # Along the correction ray, the squared sum changes by
                    # t * (slope + t * norm). Keep t=1 whenever possible.
                    direction = op @ correction
                    slope, norm = 2 * (ref @ direction), direction @ direction
                    if slope + norm > 0:
                        t = -slope / norm * (1 - 1e-7) if slope < 0 else 0.0
                        correction = correction * t
                        fallback[j] = t == 0
                base[:, j] = np.clip(base[:, j] + correction * s, lo, hi)
                break
        else:
            fallback[j] = True
    return fallback


def _positions(values: Vector, dtype: np.dtype) -> Positions:
    return np.frombuffer(values.astype(dtype, copy=False).tobytes(), dtype=dtype).reshape(
        values.shape
    )


def _refine(
    history: object,
    baseline: Vector,
    targets: Vector,
    cols: tuple[int, ...],
    skipped: int,
    dtype: DTypeLike,
    limit_rms_d3: bool,
) -> Handoff:
    if type(limit_rms_d3) is not bool:
        raise ValueError("limit_rms_d3 must be a boolean")
    sent = _matrix(history, "history", vector=True)[-3:]
    n, width = baseline.shape
    if sent.shape[1] != width or targets.shape[1] != width or len(targets) < n:
        raise ValueError("match column counts and supply at least one target per baseline row")
    try:
        precision = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("dtype must be float32 or float64") from exc
    if precision not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be float32 or float64")
    if precision == np.float32:
        try:
            with np.errstate(over="raise", invalid="raise"):
                sent = sent.astype(precision).astype(float)
                baseline = baseline.astype(precision).astype(float)
                targets = targets.astype(precision).astype(float)
        except FloatingPointError as exc:
            raise ValueError("positions outside the requested float32 range") from exc
    past = len(sent)
    original = targets.copy()
    original[:n] = baseline
    commands = original.copy()
    goal = targets[:n, cols]
    path = np.vstack((sent[:, cols], original[: n + 3, cols]))
    fallback = np.zeros(len(cols), dtype=bool)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            before = _stats(path, goal, past, n)
            original_d3 = np.diff(path, 3, axis=0) if limit_rms_d3 and len(path) >= 4 else None
            for start in range(0, n, _BLOCK):
                end = min(start + _BLOCK, n)
                left = min(3, past + start)
                part = path[past + start - left : past + end + 3]
                fallback |= _block(part, goal[start:end], left, limit_rms_d3)
            # Check the numbers that will actually be returned, in original
            # units. Never rely on a solver residual as an acceptance test.
            editable = path[past : past + n]
            proposal = baseline[:, cols]
            candidate = None
            # A single rounding unit can cost an entire axis. In the optional
            # mode try a bounded number of smaller edits before reverting.
            retries = (1, 8, 64, None) if original_d3 is not None else (None,)
            for units in retries:
                if precision == np.float32:
                    editable[:] = editable.astype(precision)
                after = _stats(path, goal, past, n)
                reject = (after.peaks > before.peaks).any(axis=0) | (after.rmse > before.rmse)
                if original_d3 is not None:
                    changed = (editable != proposal).any(axis=0)
                    reject |= changed & ~_lower_d3(path, original_d3)
                    # Subtracting nearly linear positions can lose most of
                    # the signal. Require room at the position scale too.
                    magnitude = np.maximum(abs(path).max(axis=0), abs(proposal).max(axis=0))
                    reject |= changed & (before.rms_d3 - after.rms_d3 <= _ROUNDING * magnitude)
                if units is None or not reject.any():
                    break
                if candidate is None:
                    candidate = editable.copy()
                editable[:, reject] = _retreat(
                    candidate[:, reject], proposal[:, reject], precision, units
                )
            if candidate is not None:
                # A retreat of one queue unit may undo the whole edit.
                fallback |= (candidate != proposal).any(axis=0) & (editable == proposal).all(axis=0)
            if reject.any():
                editable[:, reject] = proposal[:, reject]
                fallback |= reject
                after = _stats(path, goal, past, n)
    except FloatingPointError as exc:
        raise ValueError("positions or differences outside the supported numeric range") from exc
    commands[:n, cols] = path[past : past + n]
    return Handoff(
        _positions(commands, precision),
        _positions(original, precision),
        _positions(targets, precision),
        cols,
        n,
        skipped,
        past,
        before,
        after,
        tuple(col for col, failed in zip(cols, fallback, strict=True) if failed),
    )


def refine_handoff(
    history: object,
    baseline: object,
    targets: object,
    *,
    axes: Sequence[int] | np.ndarray | None = None,
    dtype: DTypeLike = np.float64,
    limit_rms_d3: bool = False,
) -> Handoff:
    """Improve an existing position blend on a uniform, already aligned tick grid.

    history ends with the last committed position. baseline contains only
    the editable prefix of your existing blend. targets starts at the next
    tick and may extend past that prefix. Later targets are copied exactly.
    Pass all three in absolute coordinates. Unselected axes keep the baseline.
    Use dtype=np.float32 to recheck after rounding to a float32 queue.
    Set limit_rms_d3=True to also limit each axis's sum of squared third
    differences to its original value across the handoff.
    """
    current = _matrix(baseline, "baseline")
    incoming = _matrix(targets, "targets")
    cols = _columns(axes, current.shape[1]) if axes is not None else tuple(range(current.shape[1]))
    return _refine(history, current, incoming, cols, 0, dtype, limit_rms_d3)


def handoff(
    history: object,
    queued: object,
    actions: object,
    *,
    skip: int = 0,
    steps: int = 5,
    axes: Sequence[int] | np.ndarray | None = None,
    mode: str = "absolute",
    anchor: object | None = None,
    blend: str = "linear",
    dtype: DTypeLike = np.float64,
    limit_rms_d3: bool = False,
) -> Handoff:
    """Decode, align and blend two overlapping position chunks.

    history is one or more absolute rows ending at the last committed tick.
    queued is the old absolute suffix beginning at the next tick. actions
    is a new denormalized chunk. Its row skip is due on that same next tick.
    Use axes to select continuous coordinates. All others pass through from
    the incoming packet. Choose linear, equal or quintic as the comparison.
    Use dtype=np.float32 to recheck after rounding to a float32 queue.
    Set limit_rms_d3=True to also cap RMS third differences per axis.
    """
    old = _matrix(queued, "queued")
    cols = _columns(axes, old.shape[1]) if axes is not None else tuple(range(old.shape[1]))
    incoming = decode_actions(actions, mode=mode, anchor=anchor, axes=cols)
    if old.shape[1] != incoming.shape[1]:
        raise ValueError("queued and incoming actions must have matching widths")
    if not _index(skip) or not 0 <= skip < len(incoming):
        raise ValueError("skip must leave a nonempty incoming chunk")
    if not _index(steps) or steps < 1:
        raise ValueError("steps must be a positive integer")
    targets = incoming[int(skip) :]
    n = min(int(steps), len(old), len(targets))
    w = np.arange(1, n + 1, dtype=float)[:, None] / (n + 1)
    if not isinstance(blend, str):
        raise ValueError("blend must be linear, equal or quintic")
    if blend == "equal":
        w.fill(0.5)
    elif blend == "quintic":
        w = w**3 * (10 + w * (-15 + 6 * w))
    elif blend != "linear":
        raise ValueError("blend must be linear, equal or quintic")
    baseline = targets[:n].copy()
    with np.errstate(over="ignore", invalid="ignore"):
        baseline[:, cols] = (1 - w) * old[:n, cols] + w * targets[:n, cols]
    if not np.isfinite(baseline).all():
        raise ValueError("blend outside the supported numeric range")
    # Keep identical predictions bit-exact even if a weighted sum rounds.
    baseline[:, cols] = np.clip(
        baseline[:, cols],
        np.minimum(old[:n, cols], targets[:n, cols]),
        np.maximum(old[:n, cols], targets[:n, cols]),
    )
    return _refine(history, baseline, targets, cols, int(skip), dtype, limit_rms_d3)
