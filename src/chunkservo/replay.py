"""Deterministic packet replay. All timestamps come from the input."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .planner import Planner, _timestamps
from .spline import Limits, _Grid, _scalar


def demo() -> dict:
    """Two correlated joints, delayed inference and a gap in the stream."""
    schedule = [
        # observation, arrival, modelled solve and dispatch, revision
        (0.0, 0.048, 0.003, 0.0),
        (0.2, 0.262, 0.005, 0.042),
        (0.4, 0.491, 0.002, -0.028),
        (0.3, 0.536, 0.003, 0.095),  # arrived after a newer observation
        (0.6, 0.686, 0.004, 0.011),
        (0.8, 0.893, 0.006, 0.075),
        (1.0, 1.062, 0.074, -0.075),  # solver missed its splice
        (1.2, 1.515, 0.004, 0.025),  # already stale
        (1.7, 1.755, 0.002, -0.19),
        (1.9, 2.005, 0.005, 0.085),
        (2.1, 2.150, 0.006, -0.065),
        (2.3, 2.336, 0.005, -0.030),
        (2.5, 2.605, 0.002, 0.065),
        (2.7, 2.769, 0.006, 0.016),
    ]
    chunks = []
    for obs, now, delay, shift in schedule:
        t = obs + 0.05 * np.arange(14)
        q = np.column_stack(
            (0.36 * np.sin(4.75 * t) + shift, 0.25 * np.sin(5.8 * t) - 0.75 * shift)
        )
        chunks.append(
            dict(
                observed_at=obs,
                now=now,
                ready_at=round(now + delay, 6),
                lead=0.012,
                period=0.05,
                positions=q.round(6).tolist(),
            )
        )
    return dict(
        q0=[0.0, 0.0],
        axes=["Left wrist", "Right wrist"],
        hz=125,
        limits=dict(velocity=2.0, acceleration=11.0, jerk=140.0, lower=-0.65, upper=0.65),
        planner=dict(knot_dt=0.025, horizon=0.65, max_age=0.22),
        chunks=chunks,
    )


def _fields(obj, allowed, required, name):
    if not isinstance(obj, dict) or set(obj) - set(allowed) or set(required) - set(obj):
        raise ValueError(f"invalid {name} fields, require {required}, allow {allowed}")


def _simulate(config: dict):
    """Process packet arrivals and publication decisions in clock order."""
    _fields(
        config,
        ["q0", "limits", "axes", "hz", "planner", "chunks"],
        ["q0", "limits", "chunks"],
        "trace",
    )
    _fields(
        config["limits"],
        ["velocity", "acceleration", "jerk", "lower", "upper"],
        ["velocity", "acceleration", "jerk"],
        "limits",
    )
    options = config.get("planner", {})
    _fields(
        options,
        [
            "start_time",
            "knot_dt",
            "horizon",
            "max_age",
            "smoothness",
            "max_error",
            "terminal",
            "max_endpoint_error",
        ],
        [],
        "planner",
    )
    hz = _scalar(config.get("hz", 125), "hz")
    if not 0.0 < hz <= 100000:
        raise ValueError("hz must be positive and at most 100000")
    limits = Limits(**config["limits"])
    planner = Planner(config["q0"], limits, **options)
    initial = planner.plan
    dof = initial.dof
    axes = config.get("axes", [f"Axis {i + 1}" for i in range(dof)])
    if (
        not isinstance(axes, list)
        or len(axes) != dof
        or not all(isinstance(a, str) and a for a in axes)
    ):
        raise ValueError("axes must be one non-empty name per joint")
    if len(set(axes)) != dof:
        raise ValueError("axis names must be unique")
    chunks = config["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a nonempty list")
    timeline = []
    for i, row in enumerate(chunks):
        _fields(
            row,
            ["positions", "observed_at", "now", "ready_at", "period", "first_at", "times", "lead"],
            ["positions", "observed_at", "now"],
            f"chunk {i}",
        )
        now = _scalar(row["now"], "now")
        ready = _scalar(row.get("ready_at", now), "ready_at")
        if now < initial.start or ready < now:
            raise ValueError(f"chunk {i} requires start_time <= now <= ready_at")
        # Equal-time events use file order. A packet precedes its own commit.
        timeline.extend([(now, i, False), (ready, i, True)])
    pending = {}
    history = []
    updates = []
    for t, i, commit in sorted(timeline):
        row = chunks[i]
        if not commit:
            pending[i] = planner.prepare(**{k: v for k, v in row.items() if k != "ready_at"})
            continue
        proposal = pending.pop(i)
        update = planner.commit(proposal, now=t)
        record = asdict(update)
        record.update(
            packet=i, observed_at=proposal.observed_at, received_at=proposal.received_at, ready_at=t
        )
        if update.peak_error is not None:
            record["peak_error"] = update.peak_error.tolist()
        if update.endpoint_error is not None:
            record["endpoint_error"] = update.endpoint_error.tolist()
        updates.append(record)
        if update.accepted:
            history.append((t, planner.plan, i))
    return initial, history, updates, axes, hz, limits, chunks, planner._age


def _window_times(start, stop, step, width):
    start, stop, step = (
        _scalar(v, k) for v, k in ((start, "start"), (stop, "stop"), (step, "step"))
    )
    if stop < start or step <= 0 or step <= max(math.ulp(start), math.ulp(stop)):
        raise ValueError("require stop >= start and a positive, representable step")
    size = (stop - start) / step
    if not math.isfinite(size) or (size + 1) * width > 1_000_000:
        raise ValueError("too many samples, shorten the window or increase the step")
    n = math.floor(size + min(1e-8, 4 * math.ulp(size)))
    return (min(stop, start + i * step) for i in range(n + 1))


class Timeline:
    """Solve once, then inspect the active reference at any planning-clock time.

    Equal-time decisions follow trace order. Only accepted commits replace
    the active plan. This offline object retains each accepted snapshot.
    """

    def __init__(self, config: dict):
        initial, history, updates, axes, hz, limits, chunks, self.max_age = _simulate(config)
        self.axes = list(axes)
        self.hz = hz
        self.start = initial.start
        self.updates = updates
        self._decisions = [u["ready_at"] for u in updates]
        self._times = [self.start]
        self._plans = [initial]
        self._commits = [None]
        self._targets = [None]
        accepted = {u["packet"]: u for u in updates if u["accepted"]}
        for ready, plan, i in history:
            row = chunks[i]
            y = np.array(row["positions"], dtype=float, copy=True)
            x = _timestamps(
                len(y), row["observed_at"], row.get("period"), row.get("first_at"), row.get("times")
            )
            self._times.append(ready)
            self._plans.append(plan)
            self._commits.append(accepted[i])
            self._targets.append((x.copy(), y))
        self.rest_at = self._plans[-1].rest_at
        self.end = max(self.rest_at, self._decisions[-1])
        budget = limits._resolve(initial.dof)
        self.caps = np.array([budget.velocity, budget.acceleration, budget.jerk])

    def _read(self, t):
        i = bisect_right(self._times, t) - 1
        if i < 0:
            raise ValueError("query precedes the start of the trace")
        ref = self._plans[i].sample(t)
        target = self._targets[i]
        if target is None:
            return ref, ref.q, i
        x, y = target
        return ref, np.array([np.interp(t, x, axis) for axis in y.T]), i

    def at(self, time: float) -> dict:
        """Exact spline sample. The terminal hold continues past the final event."""
        t = _scalar(time, "time")
        ref, raw, i = self._read(t)
        u = self._commits[i]
        j = bisect_right(self._decisions, t) - 1
        last = self.updates[j] if j >= 0 else None
        splice = u["splice"] if u else None
        if not u:
            phase = "initial_hold"
        elif t < splice:
            phase = "prefix"
        else:
            phase = "hold" if ref.holding else "tracking"
        return {
            "time": t,
            "packet": u["packet"] if u else None,
            "ready_at": u["ready_at"] if u else None,
            "observed_at": u["observed_at"] if u else None,
            "age": t - u["observed_at"] if u else None,
            "splice": splice,
            "rest_at": self._plans[i].rest_at,
            "phase": phase,
            "last_decision": {k: last[k] for k in ("packet", "ready_at", "reason")}
            if last
            else None,
            "holding": ref.holding,
            "q": ref.q.tolist(),
            "v": ref.v.tolist(),
            "a": ref.a.tolist(),
            "jerk": ref.jerk.tolist(),
            "raw": raw.tolist() if u else None,
        }

    def window(self, start: float, stop: float, step: float) -> list[dict]:
        """Regular samples in [start, stop], including stop if on the grid."""
        return [self.at(t) for t in _window_times(start, stop, step, len(self.axes))]

    def _segments(self):
        """Partition at accepted publications and active knots only."""
        parts = []
        for i, (start, plan) in enumerate(zip(self._times, self._plans, strict=True)):
            next_commit = self._times[i + 1] if i + 1 < len(self._times) else math.inf
            if start == next_commit:
                continue
            grid = _Grid(plan.origin, plan.knot_dt)
            knots = (
                grid.time(k) for k in range(plan.first + 1, plan.first + len(plan.controls) - 2)
            )
            for t in (start, *(k for k in knots if start < k < next_commit)):
                if (len(parts) + 1) * plan.dof > 1_000_000:
                    raise ValueError("too many spline segments for the browser, use a time query")
                ref = plan.sample(t)
                parts.append(
                    dict(
                        time=t,
                        q=ref.q.tolist(),
                        v=ref.v.tolist(),
                        a=ref.a.tolist(),
                        jerk=ref.jerk.tolist(),
                        holding=ref.holding,
                        packet=self._commits[i]["packet"] if i else None,
                    )
                )
        return parts


def _continuous(parts, caps, end):
    """Exact extrema of each active cubic piece, including one-sided limits."""
    duration = np.diff([p["time"] for p in parts] + [end])[:, None]
    v, a, j = (np.array([p[key] for p in parts]) for key in ("v", "a", "jerk"))
    stationary = np.clip(np.divide(-a, j, out=np.zeros_like(j), where=j != 0), 0, duration)

    def velocity(t):
        return np.abs(v + t * (a + 0.5 * t * j))

    vmax = np.maximum.reduce([np.abs(v), velocity(duration), velocity(stationary)])
    amax = np.maximum(np.abs(a), np.abs(a + duration * j))
    peaks = np.array([x.max(axis=0) for x in (vmax, amax, np.abs(j))])
    ratios = (peaks / caps).max(axis=1)
    return dict(
        start=parts[0]["time"],
        end=end,
        peak_velocity_fraction=float(ratios[0]),
        peak_acceleration_fraction=float(ratios[1]),
        peak_jerk_fraction=float(ratios[2]),
    )


def replay(config: dict) -> dict:
    """Run the logical receive / ready timeline. Return JSON-compatible results."""
    trace = Timeline(config)
    updates, axes, hz, caps = trace.updates, trace.axes, trace.hz, trace.caps
    dof = len(axes)
    size = (trace.end + 0.2 - trace.start) * hz
    if not math.isfinite(size) or size > 200000 or (size + 2) * dof > 1000000:
        raise ValueError("replay too large for the browser report, shorten it or reduce hz")
    ticks = trace.start + np.arange(math.ceil(size) + 1) / hz
    if np.any(ticks[1:] <= ticks[:-1]):
        raise ValueError("insufficient clock precision, use relative seconds")
    q, raw, v, a, j = (np.zeros((len(ticks), dof)) for _ in range(5))
    holding = np.zeros(len(ticks), dtype=bool)
    for tick, now in enumerate(ticks):
        s, raw[tick], _ = trace._read(now)
        q[tick], v[tick], a[tick], j[tick], holding[tick] = s.q, s.v, s.a, s.jerk, s.holding
    segments = trace._segments()
    n_accepted = len(trace._plans) - 1
    ratios = np.max(np.stack([np.max(abs(z), axis=0) for z in (v, a, j)]) / caps, axis=1)
    return {
        "summary": dict(
            packets=len(updates),
            accepted=n_accepted,
            rejected=len(updates) - n_accepted,
            skipped=sum(u["skipped"] for u in updates if u["accepted"]),
            final_rest_at=trace.rest_at,
            continuous=_continuous(segments, caps, trace.end),
            ticks=len(ticks),
            hz=hz,
            peak_velocity_fraction=float(ratios[0]),
            peak_acceleration_fraction=float(ratios[1]),
            peak_jerk_fraction=float(ratios[2]),
        ),
        "updates": updates,
        "segments": segments,
        "axes": axes,
        "limits": caps.tolist(),
        "time": ticks.tolist(),
        "q": q.tolist(),
        "raw": raw.tolist(),
        "v": v.tolist(),
        "a": a.tolist(),
        "jerk": j.tolist(),
        "holding": holding.tolist(),
    }


def _json(value: object) -> str:
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(f"unsupported trace value {type(x).__name__}")

    return json.dumps(value, allow_nan=False, indent=2, default=convert) + "\n"


def write_report(report: dict, path: Path, *, source: dict | None = None) -> None:
    """Write a new report. Never replace input data or previous results."""
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    data = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    files = {
        "summary.json": _json(report["summary"]),
        "updates.json": _json(report["updates"]),
        "report.html": template.replace("%%DATA%%", data),
    }
    if source is not None:
        files["trace.json"] = _json(source)
    path.mkdir(parents=True, exist_ok=True)
    for name in [*files, "reference.csv"]:
        if (path / name).exists():
            raise FileExistsError(f"{path / name} exists, use a new output directory")
    for name, content in files.items():
        with (path / name).open("x", encoding="utf-8") as f:
            f.write(content)
    fields = ("q", "v", "a", "jerk", "raw")
    with (path / "reference.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time", "holding"]
            + [f"{key}_{k}" for key in fields for k in range(len(report["axes"]))]
        )
        for k, t in enumerate(report["time"]):
            writer.writerow(
                [t, int(report["holding"][k])] + [v for key in fields for v in report[key][k]]
            )
