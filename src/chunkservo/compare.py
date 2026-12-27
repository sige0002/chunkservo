"""Replay one observation stream with different arrival and publication times."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Iterable
from copy import deepcopy
from fractions import Fraction
from numbers import Integral
from pathlib import Path

import numpy as np

from .planner import _after, _timestamps
from .replay import Timeline, _json, _window_times
from .requirements import _handoff
from .spline import _scalar


def _offset(t: float, seconds: Fraction) -> float:
    """Preserve decimal clock ties such as 0.1 s plus 200 ms and 0.3 s."""
    if not seconds:
        return t
    value = float(Fraction(str(float(t))) + seconds)
    if not math.isfinite(value) or value == t:
        raise ValueError("delay exceeds clock precision, use relative seconds")
    return value


def _shift(trace, packets, arrival_ms, publish_ms):
    shifted = deepcopy(trace)
    rows = shifted["chunks"]
    selected = list(range(len(rows))) if packets is None else list(packets)
    if not selected or any(
        isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(rows)
        for i in selected
    ):
        raise ValueError("packets must be nonempty, zero-based packet numbers from this trace")
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate packet selection")
    arrival = Fraction(str(arrival_ms)) / 1000
    publish = Fraction(str(publish_ms)) / 1000
    for i in selected:
        row = rows[i] = dict(rows[i])
        now, ready = row["now"], row.get("ready_at", row["now"])
        row["now"] = _offset(now, arrival)
        row["ready_at"] = _offset(ready, arrival + publish)
        if row["now"] < row["observed_at"] or row["ready_at"] < row["now"]:
            raise ValueError(f"packet {i} requires observed_at <= now <= ready_at after the shift")
        if not publish and ready > now and row["ready_at"] == row["now"]:
            raise ValueError(f"packet {i} loses publication duration at this clock precision")
    return shifted, sorted(map(int, selected))


class _Coverage:
    """Disjoint [splice, rest) intervals actually retained after all replacements."""

    def __init__(self, clock: Timeline) -> None:
        # Publishing a plan preserves its predecessor through the new splice.
        # If the lead shrinks, a scheduled predecessor may never take over.
        starts, spans = [], []
        for u in clock.updates:
            if not u["accepted"]:
                continue
            start = max(u["ready_at"], u["splice"])
            while starts and starts[-1] >= start:
                starts.pop()
                spans.pop()
            starts.append(start)
            spans.append((start, u["rest_at"], u["packet"]))
        self.starts = starts
        self.spans = [
            (a, min(b, next_start), i)
            for (a, b, i), next_start in zip(spans, starts[1:] + [math.inf], strict=False)
        ]

    def at(self, t: float) -> int | None:
        i = bisect_right(self.starts, t) - 1
        if i >= 0 and t < self.spans[i][1]:
            return self.spans[i][2]
        return None

    def summary(self, clock, updates):
        return {
            "accepted": sum(u["accepted"] for u in updates),
            "with_rows": sum(u["rows_at_ready"] > 0 for u in updates),
            "rejected_with_rows": [
                u["packet"] for u in updates if not u["accepted"] and u["rows_at_ready"] > 0
            ],
            "covered_s": math.fsum(b - a for a, b, _ in self.spans),
            "first_splice": self.starts[0] if self.starts else None,
            "internal_gaps": [
                [previous[1], current[0]]
                for previous, current in zip(self.spans, self.spans[1:], strict=False)
                if previous[1] < current[0]
            ],
            "final_rest_at": clock.rest_at,
        }


def _only(a, b):
    """Covered by a, uncovered by b, including differences during startup."""
    edges = sorted({t for run in (a, b) for s, e, _ in run.spans for t in (s, e)})
    intervals = []
    for start, end in zip(edges, edges[1:], strict=False):
        if a.at(start) is not None and b.at(start) is None:
            if intervals and intervals[-1][1] == start:
                intervals[-1][1] = end
            else:
                intervals.append([start, end])
    return {"seconds": math.fsum(e - s for s, e in intervals), "intervals": intervals}


def _records(clock, chunks, coverage):
    """Attach the simple timestamp-only check independently of planner admission."""
    updates = sorted(clock.updates, key=lambda u: u["packet"])
    plans = {u["packet"]: plan for u, plan in zip(clock._commits, clock._plans, strict=True) if u}
    active = {i: (s, e) for s, e, i in coverage.spans}
    out = []
    for row, update in zip(chunks, updates, strict=True):
        stamps = _timestamps(
            len(row["positions"]),
            row["observed_at"],
            row.get("period"),
            row.get("first_at"),
            row.get("times"),
        )
        ready = update["ready_at"]
        elapsed = int(np.searchsorted(stamps, ready))
        nominal = row.get("period") is not None
        if nominal and elapsed and not _after(ready, stamps[elapsed - 1]):
            elapsed -= 1
        remaining = len(stamps) - elapsed
        tracking = None
        packet = update["packet"]
        if packet in active:
            start, stop = active[packet]
            # Omit the splice itself. Continuity fixes that position exactly.
            rows = np.flatnonzero((stamps > start) & (stamps < stop))
            if nominal:
                if len(rows) and not _after(stamps[rows[0]], start):
                    rows = rows[1:]
                if len(rows) and not _after(stop, stamps[rows[-1]]):
                    rows = rows[:-1]
            tracking = _handoff(rows, stamps, row["positions"], plans[packet], start, clock.caps)
        out.append(
            dict(
                update,
                rows_at_ready=remaining,
                handoff=tracking,
                age_margin_s=clock.max_age - (update["splice"] - update["observed_at"]),
                publication_margin_s=update["splice"] - ready,
            )
        )
    return out


def _coefficients(parts, start, dt):
    """Transform active cubics onto common subintervals parametrized by 0 <= u <= 1."""
    t = np.array([p["time"] for p in parts])
    idx = np.searchsorted(t, start, side="right") - 1
    offset = (start - t[idx])[:, None]
    q, v, a, j = (np.array([p[k] for p in parts])[idx] for k in ("q", "v", "a", "jerk"))
    return np.array(
        [
            q + offset * (v + offset * (a / 2 + offset * j / 6)),
            (v + offset * (a + offset * j / 2)) * dt,
            (a + offset * j) * dt * dt / 2,
            j * dt * dt * dt / 6,
        ]
    )


def _position_difference(before, after, end):
    """Per-axis peak and time-weighted RMS, including motion between servo ticks."""
    ts = np.union1d([p["time"] for p in before], [p["time"] for p in after] + [end])
    if len(ts) == 1:
        return [{"peak": 0.0, "at": end, "rms": 0.0} for _ in before[0]["q"]]
    start = ts[:-1]
    dt = np.diff(ts)[:, None]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q, v, a, j = _coefficients(after, start, dt) - _coefficients(before, start, dt)

        def position(u):
            return q + u * (v + u * (a + u * j))

        # Stable quadratic roots of the derivative. Clamp roots outside the
        # piece to an endpoint and include both endpoints unconditionally.
        scale = np.maximum.reduce([abs(j), abs(a), abs(v)])
        scale[scale == 0] = 1
        A, B, C = 3 * (j / scale), 2 * (a / scale), v / scale
        discriminant = B * B - 4 * A * C
        h = -0.5 * (B + np.copysign(np.sqrt(np.maximum(0, discriminant)), B))
        peak = abs(q)
        where = np.zeros_like(q)
        for root in (h / A, C / h, 1.0):
            u = (
                1.0
                if np.isscalar(root)
                else np.where((discriminant >= 0) & (root > 0) & (root < 1), root, 0.0)
            )
            value = abs(position(u))
            where = np.where(value > peak, u, where)
            peak = np.maximum(peak, value)
        # Four Gauss-Legendre nodes integrate the squared cubic exactly.
        nodes, weights = np.polynomial.legendre.leggauss(4)
        scale = peak.max(axis=0)
        scale[scale == 0] = 1
        integral = sum(
            w / 2 * (position((x + 1) / 2) / scale) ** 2
            for x, w in zip(nodes, weights, strict=True)
        )
        rms = scale * np.sqrt((integral * (dt / (end - ts[0]))).sum(axis=0))
    if not np.isfinite(peak).all() or not np.isfinite(rms).all():
        raise ValueError("position difference exceeds numerical range")
    return [
        {
            "peak": float(peak[k, axis]),
            "at": float(start[k] + where[k, axis] * dt[k, 0]),
            "rms": float(rms[axis]),
        }
        for axis, k in enumerate(peak.argmax(axis=0))
    ]


class DelayComparison:
    """Compare one recorded trace with the same packets on a different schedule.

    arrival_ms moves receive and publication together. publish_ms changes
    publication alone. Signed shifts apply to every packet unless zero-based
    packet numbers are supplied. The policy and observations stay fixed.
    """

    def __init__(
        self,
        trace: dict,
        *,
        arrival_ms: float = 0,
        publish_ms: float = 0,
        packets: Iterable[int] | None = None,
    ):
        arrival_ms = _scalar(arrival_ms, "arrival_ms")
        publish_ms = _scalar(publish_ms, "publish_ms")
        # Validate the unmodified trace first. A delay must never make an
        # invalid recording appear valid.
        self.recorded = Timeline(trace)
        self.shifted_trace, selection = _shift(trace, packets, arrival_ms, publish_ms)
        self.shifted = Timeline(self.shifted_trace)
        self.axes = self.recorded.axes
        self._base = _Coverage(self.recorded)
        self._new = _Coverage(self.shifted)
        self._before = self.recorded._segments()
        self._after = self.shifted._segments()
        old = _records(self.recorded, trace["chunks"], self._base)
        new = _records(self.shifted, self.shifted_trace["chunks"], self._new)
        self.decisions = [
            {"packet": a["packet"], "recorded": a, "shifted": b}
            for a, b in zip(old, new, strict=True)
        ]
        end = max(self.recorded.end, self.shifted.end)
        self.summary = {
            "arrival_ms": arrival_ms,
            "publish_ms": publish_ms,
            "selected": selection,
            "packets": len(old),
            "start": self.recorded.start,
            "end": end,
            "recorded": self._base.summary(self.recorded, old),
            "shifted": self._new.summary(self.shifted, new),
            "new_rejections": [
                a["packet"]
                for a, b in zip(old, new, strict=True)
                if a["accepted"] and not b["accepted"]
            ],
            "new_acceptances": [
                a["packet"]
                for a, b in zip(old, new, strict=True)
                if not a["accepted"] and b["accepted"]
            ],
            "lost_coverage": _only(self._base, self._new),
            "gained_coverage": _only(self._new, self._base),
            "axes": self.axes,
            "limits": self.recorded.caps.tolist(),
            "position_difference": _position_difference(self._before, self._after, end),
        }

    def at(self, time: float) -> dict:
        """Inspect both schedules on the same clock, including copied prefixes."""
        a, b = self.recorded.at(time), self.shifted.at(time)
        t = a["time"]
        return {
            "time": t,
            "recorded": dict(a, coverage_packet=self._base.at(t)),
            "shifted": dict(b, coverage_packet=self._new.at(t)),
            "delta_q": [y - x for x, y in zip(a["q"], b["q"], strict=True)],
        }

    def window(self, start: float, stop: float, step: float) -> list[dict]:
        """Query both schedules on a shared regular time grid in seconds."""
        return [self.at(t) for t in _window_times(start, stop, step, 2 * len(self.axes))]

    def write(self, path: str | Path) -> None:
        """Save a local, self-contained report and a replayable shifted JSON trace."""
        path = Path(path)
        template = Path(__file__).with_name("compare.html").read_text(encoding="utf-8")
        data = {
            "summary": self.summary,
            "decisions": self.decisions,
            "recorded": {"segments": self._before, "coverage": self._base.spans},
            "shifted": {"segments": self._after, "coverage": self._new.spans},
        }
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        files = {
            "summary.json": _json(self.summary),
            "packets.json": _json(self.decisions),
            "shifted.json": _json(self.shifted_trace),
            "report.html": template.replace("%%DATA%%", payload),
        }
        path.mkdir(parents=True, exist_ok=True)
        for name in files:
            if (path / name).exists() or (path / name).is_symlink():
                raise FileExistsError(f"{path / name} exists, use a new output directory")
        for name, content in files.items():
            with (path / name).open("x", encoding="utf-8") as f:
                f.write(content)
