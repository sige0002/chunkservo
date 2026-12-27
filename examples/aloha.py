"""Offline 125 Hz replay of Mobile ALOHA cabinet joint targets.

Actions come from the public log. Inference timing, outages and limits are
simulated. The forecast in each packet is exactly the recorded action sequence.
See docs/aloha.md. The input never leaves the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import ruckig

from chunkservo import Limits, Planner

SOURCE = "lerobot/aloha_mobile_cabinet"
REVISION = "7a752b39f7e69de7e38aee485a6bab07528a061a"
URL = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/data/chunk-000/file-000.parquet"
SIZE = 9040158
DIGEST = "a3409d3282b2cf9a94d32b301756fbd15dca5862cc1c32973c7316dd8853c57a"
# Zero-based gripper indices 6 and 13 have different scaling.
AXES = [*range(6), *range(7, 13)]
RATE = 125
FPS = 50
LENGTH = 1500
INTERVAL = 25  # 200 ms
HORIZON = 75  # 600 ms
MISSING = {25, 26, 27, 90, 91, 92}
TUNING = 15
VELOCITY, ACCELERATION, JERK = 2.0, 12.0, 160.0
LIMITS = Limits(VELOCITY, ACCELERATION, JERK)
TICKS = np.arange((LENGTH - 1) * RATE // FPS + 1)
TIME = TICKS / RATE
SEED = 21447


def read(source: Path | None, *, n: int = 85):
    with tempfile.TemporaryDirectory() as tmp:
        if source is None:
            source = Path(tmp) / "input.parquet"
            with urllib.request.urlopen(URL, timeout=60) as response:
                source.write_bytes(response.read(SIZE + 1))
        if (
            source.stat().st_size != SIZE
            or hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST
        ):
            raise ValueError("expected the pinned ALOHA table, check SHA-256")
        table = pq.read_table(
            source, columns=["episode_index", "frame_index", "timestamp", "action"]
        )
    ep = table["episode_index"].to_numpy()
    frames = table["frame_index"].to_numpy()
    np.testing.assert_array_equal(ep, np.repeat(np.arange(n), LENGTH))
    np.testing.assert_array_equal(frames, np.tile(np.arange(LENGTH), n))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), frames / FPS, atol=2e-6)
    return np.array(table["action"].to_pylist(), float)[:, AXES].reshape(n, LENGTH, -1)


@dataclass
class Trial:
    reference: np.ndarray
    packets: dict[int, int]  # arrival tick -> first action tick
    expiry: np.ndarray  # last timestamp available at each servo tick
    source: np.ndarray


def trial(episode: int, q: np.ndarray) -> Trial:
    rng = np.random.default_rng(SEED + episode)
    reference = np.column_stack([np.interp(TIME, np.arange(LENGTH) / FPS, axis) for axis in q.T])
    packets = {}
    expiry = np.zeros(len(TIME), int)
    for packet, obs in enumerate(range(0, len(TIME) - HORIZON, INTERVAL)):
        latency = int(rng.integers(4, 19))
        if packet in MISSING:
            continue
        packets[obs + latency] = obs
        expiry[obs + latency :] = obs + HORIZON
    return Trial(reference, packets, expiry, q)


@dataclass
class Replay:
    # Reference positions, velocities and accelerations at 125 Hz
    state: np.ndarray
    rejected: Counter


def spline(data: Trial, weight: float, *, terminal: str = "free") -> Replay:
    p = Planner(data.reference[0], LIMITS, knot_dt=0.02, smoothness=weight, terminal=terminal)
    state = np.zeros((len(TIME), 3, len(AXES)))
    refused = Counter()
    for tick, t in enumerate(TIME):
        if tick in data.packets:
            obs = data.packets[tick]
            i = obs * FPS // RATE
            update = p.submit(
                data.source[i : i + 31],
                times=np.arange(i, i + 31) / FPS,
                observed_at=obs / RATE,
                now=float(t),
            )
            if not update.accepted:
                refused[update.reason] += 1
        step = p.sample(float(t))
        state[tick] = [step.q, step.v, step.a]
    return Replay(state, refused)


def follow(data: Trial, lead_ticks: int, deadline: bool, radius: int = 0) -> Replay:
    """Ruckig position target plus an optional, custom time-to-rest check.

    With a deadline, test a one-tick advance followed by a velocity-mode
    stop. If the stop would finish late, keep following the last backup.
    """
    n = len(AXES)
    inp = ruckig.InputParameter(n)
    inp.max_velocity = [VELOCITY] * n
    inp.max_acceleration = [ACCELERATION] * n
    inp.max_jerk = [JERK] * n
    inp.synchronization = ruckig.Synchronization.No
    motion = ruckig.Ruckig(n, 1 / RATE)
    active, other = ruckig.Trajectory(n), ruckig.Trajectory(n)
    brake = ruckig.InputParameter(n)
    brake.max_velocity = inp.max_velocity
    brake.max_acceleration = inp.max_acceleration
    brake.max_jerk = inp.max_jerk
    brake.synchronization = ruckig.Synchronization.No
    brake.control_interface = ruckig.ControlInterface.Velocity
    candidate = ruckig.Trajectory(n)
    state = np.zeros((len(TIME), 3, n))
    state[0, 0] = data.reference[0]
    start = None
    refused = Counter()
    # A symmetric box filter can use the preview already sent in each packet.
    # Each calculation below is restricted to the latest packet.
    for tick in range(len(TIME) - 1):
        end = int(data.expiry[tick])
        if end > tick:
            inp.current_position, inp.current_velocity, inp.current_acceleration = state[
                tick
            ].tolist()
            # The forecast is an exact slice of the log, so this lookup
            # uses only the linear interpolation inside the latest packet.
            aim = min(tick + lead_ticks, end)
            if radius:
                start_idx = max(end - HORIZON, aim - radius)
                last_idx = min(end, aim + radius)
                inp.target_position = data.reference[start_idx : last_idx + 1].mean(axis=0).tolist()
            else:
                inp.target_position = data.reference[aim].tolist()
            status = motion.calculate(inp, other)
            if status not in (ruckig.Result.Working, ruckig.Result.Finished):
                raise RuntimeError(f"Ruckig calculation failed at tick {tick}: {status}")
            if not deadline:
                start = tick
                active, other = other, active
            else:
                q, v, a = other.at_time(min(1 / RATE, other.duration))
                brake.current_position, brake.current_velocity, brake.current_acceleration = q, v, a
                status = motion.calculate(brake, candidate)
                if status not in (ruckig.Result.Working, ruckig.Result.Finished):
                    raise RuntimeError(f"Ruckig backup failed at tick {tick}: {status}")
                if candidate.duration <= (end - tick - 1) / RATE + 1e-12:
                    start = tick + 1
                    active, candidate = candidate, active
                else:
                    refused["missed_horizon"] += 1
        if start is None:
            state[tick + 1] = state[tick]
        else:
            state[tick + 1] = active.at_time(min((tick + 1 - start) / RATE, active.duration))
    return Replay(state, refused)


def stats(data: Trial, run: Replay):
    x = run.state
    if not np.isfinite(x).all():
        raise ValueError("non-finite state")
    # Finite differences of acceleration are tick-averaged jerk.
    jerk = np.diff(x[:, 2], axis=0) * RATE
    if (
        np.abs(x[:, 1]).max() > VELOCITY + 1e-6
        or np.abs(x[:, 2]).max() > ACCELERATION + 1e-6
        or np.abs(jerk).max() > JERK + 1e-5
    ):
        raise ValueError("sampled limit violated")
    active = (data.expiry > TICKS) & (data.expiry != 0)
    deadlines = np.flatnonzero((data.expiry == TICKS) & (TICKS != 0))
    assert len(deadlines) == 3
    moving = np.max(np.abs(x[deadlines, 1:]), axis=(1, 2)) > 1e-6
    return (
        float(np.mean((x[:, 0] - data.reference) ** 2)),
        float(np.mean((x[active, 0] - data.reference[active]) ** 2)),
        float(np.mean(jerk**2)),
        int(moving.sum()),
        len(moving),
        sum(run.rejected.values()),
    )


def replay(name: str, param: float | tuple[int, int], data: Trial) -> Replay:
    if name == "chunkservo":
        return spline(data, param)
    if name == "ruckig-smooth":
        lead, radius = param
        return follow(data, lead, True, radius=radius)
    return follow(data, int(param), name == "ruckig-deadline")


def evaluate(name, param, trials):
    rows = np.array([stats(d, replay(name, param, d)) for d in trials])
    rms = np.sqrt(rows[:, :3].mean(axis=0))
    return (*rms, *rows[:, 3:].sum(axis=0).astype(int)), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="local copy of the pinned first table")
    args = parser.parse_args()
    data = [trial(i, q) for i, q in enumerate(read(args.parquet))]
    print(f"{len(data)} episodes, {len(data[0].packets)} packets per episode")
    leads = (0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25)
    cases = {
        "chunkservo": (0, 1, 8, 64, 256, 1024),
        "ruckig": leads,
        "ruckig-deadline": leads,
        "ruckig-smooth": [(k, r) for k in leads for r in (5, 10, 15)],
    }
    score, default_rows = evaluate("chunkservo", 64, data[TUNING:])
    print(
        f"fixed chunkservo 64  full={score[0]:.7f} live={score[1]:.7f} jerk={score[2]:.4f} "
        f"moving={score[3]}/{score[4]} rejected={score[5]}",
        flush=True,
    )
    for name, values in cases.items():
        candidates = []
        for v in values:
            score, _ = evaluate(name, v, data[:TUNING])
            # Choose by complete-log reference RMSE, including outages.
            candidates.append((score[0], v))
            print(f"tune {name} {v}  {score[0]:.7f}", flush=True)
        _, best = min(candidates)
        results, test_rows = evaluate(name, best, data[TUNING:])
        full, live, jerk, late, deadlines, refused = results
        wins = np.sum(default_rows[:, :3] < test_rows[:, :3], axis=0)
        print(
            f"test {name} {best}  full={full:.7f} live={live:.7f} jerk={jerk:.4f} "
            f"moving={late}/{deadlines} rejected={refused} default_wins={wins.tolist()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
