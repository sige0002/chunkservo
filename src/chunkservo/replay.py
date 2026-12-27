"""Deterministic packet replay. All timestamps come from the input."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .planner import Planner, _timestamps
from .spline import Limits, _scalar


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


def replay(config: dict) -> dict:
    """Run the logical receive / ready timeline. Return JSON-compatible results."""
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
    end = max(planner.plan.rest_at, updates[-1]["ready_at"]) + 0.2
    size = (end - initial.start) * hz
    if not math.isfinite(size) or size > 200000 or (size + 2) * dof > 1000000:
        raise ValueError("replay too large for the browser report, shorten it or reduce hz")
    ticks = initial.start + np.arange(math.ceil(size) + 1) / hz
    if np.any(ticks[1:] <= ticks[:-1]):
        raise ValueError("insufficient clock precision, use relative seconds")
    q, raw, v, a, j = (np.zeros((len(ticks), dof)) for _ in range(5))
    holding = np.zeros(len(ticks), dtype=bool)
    active = initial
    k = 0
    raw_curve = None
    for tick, now in enumerate(ticks):
        while k < len(history) and history[k][0] <= now:
            _, active, i = history[k]
            row = chunks[i]
            y = np.asarray(row["positions"], dtype=float)
            t = _timestamps(
                len(y), row["observed_at"], row.get("period"), row.get("first_at"), row.get("times")
            )
            raw_curve = (t, y)
            k += 1
        s = active.sample(now)
        q[tick], v[tick], a[tick], j[tick], holding[tick] = s.q, s.v, s.a, s.jerk, s.holding
        if raw_curve is None:
            raw[tick] = s.q
        else:
            x, y = raw_curve
            raw[tick] = [np.interp(now, x, axis) for axis in y.T]
    budget = limits._resolve(dof)
    caps = np.array([budget.velocity, budget.acceleration, budget.jerk])
    ratios = np.max(np.stack([np.max(abs(z), axis=0) for z in (v, a, j)]) / caps, axis=1)
    return {
        "summary": dict(
            packets=len(chunks),
            accepted=len(history),
            rejected=len(chunks) - len(history),
            skipped=sum(u["skipped"] for u in updates if u["accepted"]),
            final_rest_at=planner.plan.rest_at,
            ticks=len(ticks),
            hz=hz,
            peak_velocity_fraction=float(ratios[0]),
            peak_acceleration_fraction=float(ratios[1]),
            peak_jerk_fraction=float(ratios[2]),
        ),
        "updates": updates,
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
    return json.dumps(value, allow_nan=False, indent=2) + "\n"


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
