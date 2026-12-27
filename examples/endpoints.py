"""Measure endpoint and path accuracy on the same held-out Mobile ALOHA replay."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import aloha
import numpy as np
import ruckig
from aloha import (
    ACCELERATION,
    HORIZON,
    JERK,
    RATE,
    TICKS,
    TUNING,
    VELOCITY,
    Replay,
    Trial,
    follow,
    read,
    spline,
    stats,
    trial,
)


def aimed(
    data: Trial,
    *,
    mode: str,
    lead: int = 12,
    radius: int = 5,
    rate: int = RATE,
    horizon: int = HORIZON,
    scale: float = 1.0,
) -> Replay:
    """Ruckig with an explicit endpoint. Use only current packet targets.

    Direct: solve to the final position at each arrival.
    Guard: try a tick of preview tracking, keeping a feasible point-to-point
    trajectory to the final position from that tick as the backup. Use the
    time-optimal trajectory if even the direct request would be late.
    """
    n = data.reference.shape[1]
    inp = ruckig.InputParameter(n)
    inp.max_velocity = [scale * VELOCITY] * n
    inp.max_acceleration = [scale * ACCELERATION] * n
    inp.max_jerk = [scale * JERK] * n
    inp.synchronization = (
        ruckig.Synchronization.Time if mode == "timed" else ruckig.Synchronization.No
    )
    motion = ruckig.Ruckig(n, 1 / rate)
    active, probe = ruckig.Trajectory(n), ruckig.Trajectory(n)
    state = np.zeros((len(data.reference), 3, n))
    state[0, 0] = data.reference[0]
    start = None

    def calculate(initial, target, output):
        inp.current_position, inp.current_velocity, inp.current_acceleration = initial
        inp.target_position = target
        flag = motion.calculate(inp, output)
        if flag not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f"Ruckig returned {flag}")

    for tick in range(len(data.reference) - 1):
        end = int(data.expiry[tick])
        if tick in data.packets:
            if mode == "timed":
                inp.minimum_duration = (end - tick) / rate
            calculate(state[tick].tolist(), data.reference[end].tolist(), active)
            start = tick
        if mode == "guard" and end > tick:
            aim = min(tick + lead, end)
            part = data.reference[max(end - horizon, aim - radius) : min(end, aim + radius) + 1]
            calculate(state[tick].tolist(), part.mean(axis=0).tolist(), probe)
            next_state = probe.at_time(min(1 / rate, probe.duration))
            calculate(next_state, data.reference[end].tolist(), probe)
            if probe.duration <= (end - tick - 1) / rate + 1e-12:
                start = tick + 1
                active, probe = probe, active
        if start is None:
            state[tick + 1] = state[tick]
        else:
            state[tick + 1] = active.at_time(min((tick + 1 - start) / rate, active.duration))
    return Replay(state, Counter())


def measure(data: Trial, result: Replay):
    x = result.state
    where = np.flatnonzero((data.expiry == TICKS) & (TICKS != 0))
    errors = np.abs(np.rad2deg(x[where, 0] - data.reference[where]))
    held = np.abs(x[where, 1:]).max(axis=(1, 2)) <= 1e-6
    return dict(
        square=stats(data, result)[:3],
        held=held.tolist(),
        err_deg=errors.max(axis=1).tolist(),
        rejected=dict(result.rejected),
    )


def one(args):
    i, log, name = args
    data = trial(i, log)
    if name == "filtered":
        output = follow(data, 12, True, radius=5)
    elif name == "plain":
        output = follow(data, 12, False)
    elif name.startswith("free"):
        output = spline(data, 64)
    elif name.startswith("target"):
        output = spline(data, float(name.split("-")[1]), terminal="target")
    elif name.startswith("axis-"):
        _, lead, radius = name.split("-")
        parts = [
            aimed(
                Trial(data.reference[:, j : j + 1], data.packets, data.expiry, log[:, j : j + 1]),
                mode="guard",
                lead=int(lead),
                radius=int(radius),
            ).state
            for j in range(data.reference.shape[1])
        ]
        output = Replay(np.concatenate(parts, axis=2), Counter())
    elif name.startswith("guard"):
        _, lead, radius = name.split("-")
        output = aimed(data, mode="guard", lead=int(lead), radius=int(radius))
    else:
        output = aimed(data, mode=name)
    return name, i, measure(data, output)


def summarize(rows):
    rows = list(rows.values())
    e = np.array([x["err_deg"] for x in rows])
    held = np.array([x["held"] for x in rows])
    rmse, live, jerk = np.sqrt(np.mean([x["square"] for x in rows], axis=0))
    return dict(
        count=e.size,
        at_rest=int(held.sum()),
        success=int(((e <= 0.1) & held).sum()),
        success_001=int(((e <= 0.01) & held).sum()),
        success_1=int(((e <= 1.0) & held).sum()),
        p95_deg=float(np.quantile(e, 0.95)),
        worst_deg=float(e.max()),
        full_mrad=rmse * 1000,
        live_mrad=live * 1000,
        jerk=jerk,
        rejected=sum(sum(x["rejected"].values()) for x in rows),
    )


SOURCES = {
    "cabinet": (aloha.REVISION, aloha.SIZE, aloha.DIGEST, 85, 1500),
    "chair": (
        "95a969f868bd2179b36dc7a2721697cd49455530",
        7485926,
        "f86a4af1cb5dcb6e22f6988875e2312254b460b5fa2c111ceced76261861468b",
        55,
        2000,
    ),
    "elevator": (
        "015f899eb28089c3b9d0328345875e89157471f5",
        2408188,
        "4bebe07543d1aeb6cf3afb1d21b432a3aef59d1714db4a3070660b283a5937b7",
        20,
        2250,
    ),
    "shrimp": (
        "6e828202059d2cc204b61ff968c232d202127a34",
        4349211,
        "17506c513d4fa19534c66ed3facef5ffb6b1841b9b260ad8722cc41f8378a2c0",
        18,
        3750,
    ),
    "coffee": (
        "b144896feb1f37398a862927b22cd3abdf005a6b",
        3328560,
        "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1",
        50,
        1100,
    ),
}


def setup(task):
    # The original harness binds its clock arrays at module import. Reset them
    # in every process to cover each complete episode on the same 125 Hz clock.
    global TICKS
    revision, size, digest, _, length = SOURCES[task]
    prefix = "static" if task == "coffee" else "mobile"
    repo = f"lerobot/aloha_{prefix}_{task}"
    aloha.URL = (
        f"https://huggingface.co/datasets/{repo}/resolve/{revision}/data/chunk-000/file-000.parquet"
    )
    aloha.SIZE, aloha.DIGEST, aloha.LENGTH = size, digest, length
    aloha.TICKS = TICKS = np.arange((length - 1) * RATE // aloha.FPS + 1)
    aloha.TIME = TICKS / RATE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--json", type=Path)
    p.add_argument("--task", choices=SOURCES, default="cabinet")
    p.add_argument("--axis", action="store_true", help="tune independent-axis guard only")
    args = p.parse_args()
    setup(args.task)
    logs = read(args.parquet, n=SOURCES[args.task][3])
    if args.tune and args.task != "cabinet":
        p.error("tuning uses cabinet only")
    if args.tune:
        names = [
            f"guard-{lead}-{radius}"
            for lead in (0, 6, 9, 12, 15, 18, 25)
            for radius in (0, 5, 10, 15)
        ]
        names += [f"target-{w}" for w in (0, 16, 64, 256, 1024)]
        if args.axis:
            names = [x.replace("guard-", "axis-") for x in names if x.startswith("guard-")]
        episodes = range(TUNING)
    else:
        names = [
            "plain",
            "filtered",
            "fastest",
            "timed",
            "guard-15-15",
            "axis-9-0",
            "axis-9-5",
            "free",
            "target-64",
        ]
        episodes = range(TUNING if args.task == "cabinet" else 0, len(logs))
    outputs = {name: {} for name in names}
    with ProcessPoolExecutor(args.jobs, initializer=setup, initargs=(args.task,)) as worker:
        for name, i, result in worker.map(
            one, ((i, logs[i], name) for name in names for i in episodes)
        ):
            outputs[name][i] = result
            if len(outputs[name]) == len(episodes):
                s = summarize(outputs[name])
                print(name, {k: round(float(v), 4) for k, v in s.items()}, flush=True)
    if args.json:
        args.json.write_text(
            json.dumps(outputs, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
