"""Uniform cubic splines with a zero-velocity, zero-acceleration terminal hold."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def _readonly(values: Vector) -> Vector:
    # A frozen dataclass alone would still expose a writable numpy buffer.
    return np.frombuffer(values.tobytes(), dtype=np.float64).reshape(values.shape)


def _scalar(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the supported numeric range") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number")
    return x


def _array(values: ArrayLike, name: str) -> Vector:
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be numeric")
    else:
        # Validate before casting. [True, 1.] would otherwise become [1., 1.].
        raw = np.asarray(values, dtype=object)
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in raw.flat):
            raise ValueError(f"{name} must be numeric")
    try:
        a = np.array(values, dtype=np.float64, copy=True)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the supported numeric range") from exc
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _axes(values: ArrayLike, dof: int, name: str, *, positive: bool = False) -> Vector:
    a = _array(values, name)
    if a.ndim == 0:
        a = np.full(dof, a.item())
    if a.shape != (dof,):
        raise ValueError(f"{name} must be scalar or have {dof} entries")
    if positive and np.any(a <= 0):
        raise ValueError(f"{name} must be positive")
    return _readonly(a)


@dataclass(frozen=True, slots=True)
class Limits:
    """Axis-aligned continuous reference limits in joint units and seconds.

    Each parameter can be scalar or one value per axis. Omit either position
    bound to leave that side unconstrained. Supply unwrapped rotary positions.
    """

    velocity: ArrayLike
    acceleration: ArrayLike
    jerk: ArrayLike
    lower: ArrayLike | None = None
    upper: ArrayLike | None = None

    def _resolve(self, dof: int) -> _Bounds:
        limits = _Bounds(
            _axes(self.velocity, dof, "velocity", positive=True),
            _axes(self.acceleration, dof, "acceleration", positive=True),
            _axes(self.jerk, dof, "jerk", positive=True),
            _readonly(np.full(dof, -np.inf))
            if self.lower is None
            else _axes(self.lower, dof, "lower"),
            _readonly(np.full(dof, np.inf))
            if self.upper is None
            else _axes(self.upper, dof, "upper"),
        )
        if np.any(limits.lower >= limits.upper):
            raise ValueError("lower must be strictly below upper")
        return limits


@dataclass(frozen=True, slots=True, eq=False)
class _Bounds:
    velocity: Vector
    acceleration: Vector
    jerk: Vector
    lower: Vector
    upper: Vector


@dataclass(frozen=True, slots=True, eq=False)
class Envelope:
    """Conservative whole-plan bounds, including any prefix awaiting handoff."""

    lower: Vector
    upper: Vector
    velocity: Vector
    acceleration: Vector
    jerk: Vector

    def _within(self, bounds: _Bounds) -> bool:
        return bool(
            np.all(self.lower >= bounds.lower)
            and np.all(self.upper <= bounds.upper)
            and np.all(self.velocity <= bounds.velocity)
            and np.all(self.acceleration <= bounds.acceleration)
            and np.all(self.jerk <= bounds.jerk)
        )


@dataclass(frozen=True, slots=True, eq=False)
class Reference:
    """A point on the commanded curve. 'holding' marks its terminal constant tail."""

    q: Vector
    v: Vector
    a: Vector
    jerk: Vector
    holding: bool


@dataclass(frozen=True, slots=True)
class _Grid:
    origin: float
    dt: float

    def time(self, i: int) -> float:
        # Integer-Hz grids such as 40 Hz should hit 600 ms at knot 24.
        return self.origin + i / (1.0 / self.dt)

    def index(self, t: float) -> float:
        z = (t - self.origin) / self.dt
        # Disambiguate knots computed along different floating-point paths.
        if not math.isfinite(z) or abs(z) > 2**42 or math.ulp(t) > self.dt * 1e-5:
            raise ValueError("time is too far from the grid origin, use relative seconds")
        nearest = round(z)
        return float(nearest) if t == self.time(nearest) else z


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """Immutable snapshot for readers. Obtain one from Planner.plan.

    The contiguous (knots + 3, axes) controls and the three preceding scalars
    are all a native sampler needs. Repeated final controls make rest explicit.
    """

    origin: float
    knot_dt: float
    first: int
    controls: Vector

    @property
    def start(self) -> float:
        return _Grid(self.origin, self.knot_dt).time(self.first)

    @property
    def rest_at(self) -> float:
        return _Grid(self.origin, self.knot_dt).time(self.first + len(self.controls) - 3)

    @property
    def dof(self) -> int:
        return self.controls.shape[1]

    def envelope(self) -> Envelope:
        """Bound derivatives via convex hulls, without sampling at servo ticks."""
        a = self.controls
        peaks = []
        for order in range(1, 4):
            a = np.diff(a, axis=0)
            peaks.append(abs(a).max(axis=0, initial=0.0) / self.knot_dt**order)
        return Envelope(self.controls.min(axis=0), self.controls.max(axis=0), *peaks)

    def sample(self, t: float) -> Reference:
        """Evaluate q,v,a and right-hand jerk. Times are seconds on the planning clock."""
        t = _scalar(t, "t")
        if t < self.start:
            raise ValueError("sample precedes this plan")
        p = self.controls
        if t >= self.rest_at:
            zero = np.zeros(self.dof)
            return Reference(p[-1], zero, zero.copy(), zero.copy(), True)
        h = self.knot_dt
        z = _Grid(self.origin, h).index(t) - self.first
        i = min(max(0, math.floor(z)), len(p) - 4)
        u = min(1.0, max(0.0, z - i))
        # Stable local differences avoid subtracting large absolute positions.
        x, y, z1, z2 = p[i : i + 4]
        d = y - x
        e = z1 - y
        f = z2 - z1
        dd = e - d
        j = (f - e) - dd
        q = y + dd / 6 + u * (0.5 * (d + e) + u * (0.5 * dd + u * j / 6))
        v = (0.5 * (d + e) + u * (dd + 0.5 * u * j)) / h
        a = (dd + u * j) / (h * h)
        return Reference(q, v, a, j / (h * h * h), False)

    def positions(self, times: ArrayLike) -> Vector:
        """Vectorized positions for error reports and offline analysis."""
        t = _array(times, "times")
        if t.ndim != 1 or np.any(t < self.start):
            raise ValueError("times must be a vector at or after plan start")
        p = self.controls
        if len(p) == 3:
            return np.repeat(p[-1:], len(t), axis=0)
        z = (np.minimum(t, self.rest_at) - self.origin) / self.knot_dt - self.first
        i = np.clip(np.floor(z).astype(np.int64), 0, len(p) - 4)
        u = np.clip(z - i, 0, 1)[:, None]
        x, y, w, b = p[i], p[i + 1], p[i + 2], p[i + 3]
        d, e, f = y - x, w - y, b - w
        dd = e - d
        q = y + dd / 6 + u * (0.5 * (d + e) + u * (0.5 * dd + u * ((f - e) - dd) / 6))
        q[t >= self.rest_at] = p[-1]
        return q
