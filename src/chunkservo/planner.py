"""Packet admission and two-phase, all-axis plan replacement."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from ._fit import _fit, _resample
from .spline import (
    Limits,
    Plan,
    Reference,
    Vector,
    _array,
    _axes,
    _Grid,
    _readonly,
    _scalar,
)


@dataclass(frozen=True, slots=True, eq=False)
class _Snapshot:
    plan: Plan
    observed_at: float
    committed_at: float


@dataclass(frozen=True, slots=True, eq=False)
class Candidate:
    """Unpublished plan. A missing preview indicates a rejected packet."""

    reason: str
    observed_at: float
    received_at: float
    splice: float
    skipped: int
    used: int
    peak_error: Vector | None
    preview: Plan | None
    _parent: _Snapshot = field(repr=False)
    endpoint_error: Vector | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Update:
    """Admission result. rest_at always refers to the active plan, even on rejection."""

    accepted: bool
    reason: str
    splice: float
    rest_at: float
    skipped: int
    used: int
    peak_error: Vector | None
    endpoint_error: Vector | None = None


def _after(t: float, boundary: float) -> bool:
    """Distinguish a missed publication from the rounding of e.g. 6*0.025."""
    slack = min(1e-12, 4 * max(math.ulp(t), math.ulp(boundary)))
    return t - boundary > slack


def _timestamps(
    n: int, observed: float, period: float | None, first_at: float | None, times: ArrayLike | None
) -> Vector:
    if times is None:
        if period is None or _scalar(period, "period") <= 0.0:
            raise ValueError("provide positive period or a vector of absolute times")
        start = observed if first_at is None else _scalar(first_at, "first_at")
        # Align a 20 Hz row at 600 ms with knot 24 on a 40 Hz grid.
        rate = 1.0 / float(period)
        if not math.isfinite(rate):
            raise ValueError("period is too small")
        t = start + np.arange(n, dtype=np.float64) / rate
    else:
        if period is not None or first_at is not None:
            raise ValueError("times cannot be mixed with period or first_at")
        t = _array(times, "times")
    if t.shape != (n,) or not np.isfinite(t).all() or np.any(t[1:] <= t[:-1]) or t[0] < observed:
        raise ValueError("expected increasing times, one per row and none before observed_at")
    return t


class Planner:
    """Produce reference plans from time-stamped chunks of absolute joint positions.

    Only the latest accepted plan is active. The initial plan holds q0 at rest.
    Plan on an inference worker with prepare, then call commit before its splice.
    For deterministic simulations, submit does both at the given logical time.
    With terminal="target" request the last row at rest, prioritizing the
    residual on axes where the equality solve fails. Set
    max_endpoint_error to reject packets that miss a per-axis budget.
    """

    def __init__(
        self,
        q0: ArrayLike,
        limits: Limits,
        *,
        start_time: float = 0.0,
        knot_dt: float = 0.025,
        horizon: float = 0.6,
        max_age: float = 0.25,
        smoothness: float = 64.0,
        max_error: ArrayLike | None = None,
        terminal: str = "free",
        max_endpoint_error: ArrayLike | None = None,
    ) -> None:
        q = _array(q0, "q0")
        if q.ndim != 1 or not len(q):
            raise ValueError("q0 must be a nonempty axis vector")
        self._dof = len(q)
        self._bounds = limits._resolve(self._dof)
        if np.any((q < self._bounds.lower) | (q > self._bounds.upper)):
            raise ValueError("q0 violates position limits")
        h = _scalar(knot_dt, "knot_dt")
        first = _scalar(start_time, "start_time")
        self._horizon = _scalar(horizon, "horizon")
        self._age = _scalar(max_age, "max_age")
        self._smooth = _scalar(smoothness, "smoothness")
        if not 1e-6 <= h <= 60 or not 3.0 - 1e-12 <= self._horizon / h <= 128.0 + 1e-12:
            raise ValueError("require 3 to 128 knot intervals per horizon, 1e-6 <= knot_dt <= 60")
        if self._age < 0.0 or not 0.0 <= self._smooth <= 1e5:
            raise ValueError("require nonnegative max_age and smoothness between 0 and 100000")
        self._error = (
            None if max_error is None else _axes(max_error, self._dof, "max_error", positive=True)
        )
        if not isinstance(terminal, str) or terminal not in ("free", "target"):
            raise ValueError("terminal must be 'free' or 'target'")
        self._target = terminal == "target"
        self._terminal_error = None
        if max_endpoint_error is not None:
            if not self._target:
                raise ValueError("max_endpoint_error requires terminal='target'")
            self._terminal_error = _axes(max_endpoint_error, self._dof, "max_endpoint_error")
            if np.any(self._terminal_error < 0.0):
                raise ValueError("max_endpoint_error must be nonnegative")
        self._grid = _Grid(first, h)
        self._grid.index(first)
        self._lock = threading.Lock()
        initial = Plan(first, h, 0, _readonly(np.tile(q, (3, 1))))
        self._state = _Snapshot(initial, -math.inf, first)

    @property
    def plan(self) -> Plan:
        """Take a stable reference. The lock never spans a solve or a sample."""
        with self._lock:
            return self._state.plan

    def sample(self, t: float) -> Reference:
        """Evaluate the current plan, including its terminal hold."""
        return self.plan.sample(t)

    def request_by(self, *, latency: float, lead: float = 0.0, overlap: float = 0.0) -> float:
        """Advisory latest time to capture the next observation, reserving one knot.

        latency covers observation to arrival. lead covers solving and handoff.
        overlap is extra time to keep in the old plan. A past result means now.
        """
        latency = _scalar(latency, "latency")
        lead = _scalar(lead, "lead")
        overlap = _scalar(overlap, "overlap")
        if min(latency, lead, overlap) < 0.0:
            raise ValueError("latency, lead and overlap must be nonnegative")
        elapsed = latency + lead + self._grid.dt
        if elapsed > self._age or elapsed + 3 * self._grid.dt > self._horizon:
            raise ValueError("latency and lead leave insufficient age or horizon budget")
        return self.plan.rest_at - elapsed - overlap

    def prepare(
        self,
        positions: ArrayLike,
        *,
        observed_at: float,
        now: float,
        period: float | None = None,
        first_at: float | None = None,
        times: ArrayLike | None = None,
        lead: float = 0.0,
    ) -> Candidate:
        """Solve without publishing. lead reserves time for solving and dispatch."""
        now = _scalar(now, "now")
        observed = _scalar(observed_at, "observed_at")
        lead = _scalar(lead, "lead")
        if lead < 0 or observed > now:
            raise ValueError("lead must be nonnegative and observed_at cannot be in the future")
        q = _array(positions, "positions")
        if q.ndim != 2 or not len(q) or q.shape[1] != self._dof:
            raise ValueError(f"expected positions with shape (rows, {self._dof})")
        t = _timestamps(len(q), observed, period, first_at, times)
        with self._lock:
            prev = self._state
        old = prev.plan
        grid = self._grid
        base = math.floor(grid.index(now))
        if grid.time(base) > now:
            base -= 1
        join = math.ceil(grid.index(now + lead))
        if not _after(now + lead, grid.time(join - 1)):
            join -= 1
        elif _after(now + lead, grid.time(join)):
            join += 1
        splice = grid.time(join)
        skipped = int(np.searchsorted(t, splice))
        if period is not None and skipped and not _after(splice, t[skipped - 1]):
            # Snap the nominal row clock at the splice. Explicit row
            # timestamps are measurements and keep their exact ordering.
            if skipped == len(t) or t[skipped] > splice:
                skipped -= 1
                t[skipped] = splice
        used = 0
        residual = None

        def result(reason: str, plan: Plan | None = None, error: Vector | None = None) -> Candidate:
            return Candidate(
                reason, observed, now, splice, skipped, used, error, plan, prev, residual
            )

        if now < prev.committed_at or base < old.first:
            return result("time_reversal")
        if observed <= prev.observed_at:
            return result("out_of_order")
        if _after(splice, observed + self._age):
            return result("stale")
        if skipped == len(q):
            return result("expired")
        deadline = min(t[-1], observed + self._horizon)
        if self._target:
            if _after(t[-1], deadline):
                return result("endpoint_after_horizon")
            # Respect the actual timestamp, including a row nominally equal
            # to observed + horizon computed along a different float path.
            deadline = t[-1]
        end = math.floor(grid.index(deadline))
        if grid.time(end) > deadline:
            end -= 1
        n = end - join
        if n < 3:
            return result("short_horizon")
        if n > 128 or join - base > 130:
            return result("time_precision")
        stop = int(np.searchsorted(t, grid.time(end), side="right"))
        if period is not None and stop < len(t) and not _after(t[stop], grid.time(end)):
            if not stop or t[stop - 1] < grid.time(end):
                t[stop] = grid.time(end)
                stop += 1
        if self._target:
            # The hold starts on or before the last row. A final off-grid
            # command must still be compared against the true endpoint.
            stop = len(t)
        used = stop - skipped
        if not used:
            return result("no_waypoints")
        times_in = t[skipped:stop]
        rows = q[skipped:stop]
        # Copy the active spline from the current interval to the join.
        # The first three controls at the join fix q, v and a identically.
        idx = np.minimum(np.arange(base - old.first, join - old.first + 3), len(old.controls) - 1)
        prefix = old.controls[idx]
        knots = grid.origin + np.arange(join, end + 1) / (1.0 / grid.dt)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            goals = _resample(times_in, rows, knots, old.sample(splice).q)
            if self._target:
                goals[-1] = rows[-1]
            if not np.isfinite(goals).all():
                return result("numerics")
            tail = _fit(
                prefix[-3:],
                goals,
                grid.dt,
                self._bounds,
                self._smooth,
                self._target,
                self._terminal_error,
            )
            if tail is None:
                return result("solve_failed")
            plan = Plan(grid.origin, grid.dt, base, _readonly(np.vstack((prefix, tail))))
            if not np.isfinite(plan.controls).all() or not plan.envelope()._within(self._bounds):
                return result("envelope_failed")
            peak = _readonly(abs(plan.positions(times_in) - rows).max(axis=0))
            if not np.isfinite(peak).all():
                return result("numerics")
            residual = _readonly(abs(plan.controls[-1] - rows[-1]))
            if not np.isfinite(residual).all():
                return result("numerics")
            if self._terminal_error is not None and np.any(residual > self._terminal_error):
                return result("endpoint_error", error=peak)
            if self._error is not None and np.any(peak > self._error):
                return result("tracking_error", error=peak)
        return result("ready", plan, peak)

    def commit(self, candidate: Candidate, *, now: float) -> Update:
        """Publish all joints at once, or leave the previous plan unchanged."""
        now = _scalar(now, "now")
        c = candidate
        with self._lock:
            if c._parent is not self._state:
                reason = "superseded"
            elif now < c.received_at:
                reason = "time_reversal"
            elif c.preview is None:
                reason = c.reason
            elif _after(now, c.splice):
                reason = "late_commit"
            else:
                self._state = _Snapshot(c.preview, c.observed_at, now)
                reason = "accepted"
            return Update(
                reason == "accepted",
                reason,
                c.splice,
                self._state.plan.rest_at,
                c.skipped,
                c.used,
                c.peak_error,
                c.endpoint_error,
            )

    def submit(
        self,
        positions: ArrayLike,
        *,
        observed_at: float,
        now: float,
        period: float | None = None,
        first_at: float | None = None,
        times: ArrayLike | None = None,
        lead: float = 0.0,
    ) -> Update:
        """Convenience for replay with zero solve time on the supplied clock."""
        c = self.prepare(
            positions,
            observed_at=observed_at,
            now=now,
            period=period,
            first_at=first_at,
            times=times,
            lead=lead,
        )
        return self.commit(c, now=now)
