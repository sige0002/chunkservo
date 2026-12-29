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
Positions = Vector | NDArray[np.float32]


@dataclass(frozen=True, slots=True, eq=False)
class HandoffStats:
    """One column per selected axis. Differences are in position units per tick^k."""

    peaks: Vector
    peak_rows: NDArray[np.int64]
    rmse: Vector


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


def _stats(path: Vector, goal: Vector, past: int, n: int) -> HandoffStats:
    diff = _differences(path, past, n)
    peaks = np.stack([abs(d).max(axis=0) for d in diff])
    # Report the last row of the maximizing stencil, relative to first unsent.
    rows = np.stack([abs(d).argmax(axis=0) + max(0, k - past) for k, d in enumerate(diff, 1)])
    rows.setflags(write=False)
    error = abs(path[past : past + n] - goal[:n])
    scale = error.max(axis=0)
    # Normalize before squaring to handle large but otherwise finite inputs.
    rmse = scale * np.sqrt(np.mean((error / np.where(scale > 0, scale, 1)) ** 2, axis=0))
    return HandoffStats(_readonly(peaks), rows, _readonly(rmse))


@lru_cache(maxsize=64)
def _design(past: int, n: int, future: int) -> tuple[Vector, Vector, Vector]:
    select = np.eye(past + n + future)[:, past : past + n]
    operators = _differences(select, past, n)
    lengths = [len(d) for d in operators]
    # Variables are per-tick corrections followed by the three peak fractions.
    peaks = np.repeat(-np.eye(len(lengths)), lengths, axis=0)
    hessian = np.diag(np.r_[np.full(n, 2 / n), np.full(len(lengths), 1e-3)])
    return np.vstack(operators), peaks, hessian


def _block(path: Vector, goal: Vector, past: int) -> NDArray[np.bool_]:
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
        lower = np.r_[np.minimum(d, 0), np.zeros(orders), np.full(len(a), -1e20)]
        upper = np.r_[np.maximum(d, 0), np.ones(orders), -b, b]
        # Leave room for rounding where possible. A tight peak may be forced
        # by a fixed point, so retry that case on the closed feasible set.
        for margin in (1e-7, 0.0):
            upper[n : n + orders] = 1 - margin
            z, _, flag, _ = daqp.solve(
                hessian, f, a, upper, lower, primal_tol=1e-10, dual_tol=1e-10, iter_limit=1000
            )
            if flag == 1 and np.isfinite(z).all():
                lo, hi = np.minimum(base[:, j], goal[:, j]), np.maximum(base[:, j], goal[:, j])
                base[:, j] = np.clip(base[:, j] + z[:n] * s, lo, hi)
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
) -> Handoff:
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
            for start in range(0, n, _BLOCK):
                end = min(start + _BLOCK, n)
                left = min(3, past + start)
                part = path[past + start - left : past + end + 3]
                fallback |= _block(part, goal[start:end], left)
            # Check the numbers that will actually be returned, in original
            # units. Never rely on a solver residual as an acceptance test.
            if precision == np.float32:
                path[past : past + n] = path[past : past + n].astype(precision)
            after = _stats(path, goal, past, n)
            reject = (after.peaks > before.peaks).any(axis=0) | (after.rmse > before.rmse)
            if reject.any():
                path[past : past + n, reject] = baseline[:, cols][:, reject]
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
) -> Handoff:
    """Improve an existing position blend on a uniform, already aligned tick grid.

    history ends with the last committed position. baseline contains only
    the editable prefix of your existing blend. targets starts at the next
    tick and may extend past that prefix. Later targets are copied exactly.
    Pass all three in absolute coordinates. Unselected axes keep the baseline.
    Use dtype=np.float32 to recheck after rounding to a float32 queue.
    """
    current = _matrix(baseline, "baseline")
    incoming = _matrix(targets, "targets")
    cols = _columns(axes, current.shape[1]) if axes is not None else tuple(range(current.shape[1]))
    return _refine(history, current, incoming, cols, 0, dtype)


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
) -> Handoff:
    """Decode, align and blend two overlapping position chunks.

    history is one or more absolute rows ending at the last committed tick.
    queued is the old absolute suffix beginning at the next tick. actions
    is a new denormalized chunk. Its row skip is due on that same next tick.
    Use axes to select continuous coordinates. All others pass through from
    the incoming packet. Choose linear, equal or quintic as the comparison.
    Use dtype=np.float32 to recheck after rounding to a float32 queue.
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
    return _refine(history, baseline, targets, cols, int(skip), dtype)
