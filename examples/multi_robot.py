"""Public joint-position replays with fixed controller settings and simulated timing.

Download three pinned, verified LeRobot tables in memory by default. Use --local DIR for an offline run. Only aggregate scores are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from aloha import ACCELERATION, JERK, SEED, VELOCITY, Replay, Trial
from endpoints import aimed

from chunkservo import Limits, Planner, joint_positions

# 150 Hz aligns exactly with both 30 and 50 Hz action clocks.
RATE, HORIZON, INTERVAL = 150, 90, 30


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    digest: str
    axes: tuple[str, ...]
    indices: tuple[int, ...]
    fps: int
    scale: float


SOURCES = (
    Source(
        "openarm",
        "anvil-robotics/openarm-pick-and-place-ikea-red-block",
        "1e79c38034872b73e29fc033654d0bb21705a879",
        "e039432c69a0fabfee5c8f068d9ea32e9ed85d7bd1e1a9dfe4a05c9ea7743453",
        tuple(f"right_joint{k}" for k in range(1, 8)),
        tuple(range(1, 8)),
        50,
        1.0,
    ),
    Source(
        "so101",
        "lerobot/svla_so101_pickplace",
        "f641879e22172be7e8161d5e6c1503c2d2feb657",
        "579ad57e2454359fa9f2c0e83525991bd2e0305b7b2914d0b1181da3c6ad9949",
        (
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
        ),
        tuple(range(5)),
        30,
        100.0,
    ),
    Source(
        "sim",
        "enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot",
        "c37b77992de5004bf0f6f582cbe2e369fc8f9fe4",
        "e03742cc5ca55a429a2d16f8ed6d97872311b704e27468ddf7d16f1340d8cf3e",
        tuple(f"{arm}_joint{k}.pos" for arm in ("left", "right") for k in range(1, 8)),
        (*range(8, 15), *range(7)),
        30,
        1.0,
    ),
)


def read(source: Source, local: Path | None):
    def fetch(suffix, remote, limit):
        if local is not None:
            return (local / f"{source.name}.{suffix}").read_bytes()
        url = f"https://huggingface.co/datasets/{source.repo}/resolve/{source.revision}/{remote}"
        with urllib.request.urlopen(url, timeout=90) as f:
            return f.read(limit + 1)

    info = json.loads(fetch("json", "meta/info.json", 100_000))
    raw = fetch("parquet", "data/chunk-000/file-000.parquet", 10_000_000)
    if hashlib.sha256(raw).hexdigest() != source.digest:
        raise ValueError(f"incorrect table checksum for {source.name}")
    names = info["features"]["action"]["names"]
    if info["fps"] != source.fps or tuple(names[i] for i in source.indices) != source.axes:
        raise ValueError("unexpected action layout or frequency")
    table = pq.read_table(
        pa.BufferReader(raw), columns=["action", "episode_index", "frame_index", "timestamp"]
    )
    q = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    ep = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    lengths = np.bincount(ep)
    if (
        len(lengths) != info["total_episodes"]
        or len(q) != info["total_frames"]
        or np.any(lengths <= 0)
    ):
        raise ValueError("expected all episodes in one complete table")
    np.testing.assert_array_equal(ep, np.repeat(np.arange(len(lengths)), lengths))
    np.testing.assert_array_equal(frame, np.concatenate([np.arange(n) for n in lengths]))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), frame / source.fps, rtol=0, atol=2e-6)
    return names, np.split(q, np.cumsum(lengths)[:-1])


def packets(source, episode, raw, names, seed):
    stride = RATE // source.fps
    # Manual column selection is the independent reference for the adapter.
    q = raw[:, source.indices].astype(float)
    ticks = np.arange((len(q) - 1) * stride + 1)
    ref = np.column_stack([np.interp(ticks, np.arange(len(q)) * stride, axis) for axis in q.T])
    expiry = np.zeros(len(ticks), dtype=int)
    arrivals, chunks = {}, {}
    rng = np.random.default_rng(seed + episode)
    requests = range(0, len(ticks) - HORIZON, INTERVAL)
    for k, obs in enumerate(requests):
        arrival = obs + int(rng.integers(5, 22))
        if abs(k - len(requests) // 2) <= 1:
            continue
        window = slice(obs // stride, (obs + HORIZON) // stride + 1)
        rows = raw[window]
        if source.name == "so101":
            selected = joint_positions(rows[None], axes=source.indices, width=6)
        else:
            key = "actions" if source.name == "openarm" else "action"
            payload = {key: rows if key == "actions" else rows[None]}
            selected = joint_positions(payload, key=key, names=names, axes=source.axes)
        np.testing.assert_array_equal(selected, q[window])
        arrivals[arrival] = obs
        expiry[arrival:] = obs + HORIZON
        chunks[arrival] = selected
    return Trial(ref, arrivals, expiry, q), chunks


def spline(source, data, chunks, mode):
    s = source.scale
    limits = Limits(VELOCITY * s, ACCELERATION * s, JERK * s)
    planner = Planner(
        data.source[0],
        limits,
        knot_dt=0.02,
        terminal="free" if mode == "free" else "target",
        max_endpoint_error=0.002 * s if mode == "strict" else None,
    )
    state = np.empty((len(data.reference), 3, len(source.axes)))
    rejected = Counter()
    for tick in range(len(state)):
        if tick in chunks:
            obs = data.packets[tick]
            update = planner.submit(
                chunks[tick],
                observed_at=obs / RATE,
                now=tick / RATE,
                times=np.arange(obs, obs + HORIZON + 1, RATE // source.fps) / RATE,
            )
            if not update.accepted:
                rejected[update.reason] += 1
        sample = planner.sample(tick / RATE)
        state[tick] = [sample.q, sample.v, sample.a]
    return Replay(state, rejected)


def guard(source, data, independent):
    def run(d):
        # Round previously selected 125 Hz preview and filter durations to 150 Hz.
        lead, radius = (11, 6) if independent else (18, 18)
        return aimed(
            d,
            mode="guard",
            lead=lead,
            radius=radius,
            rate=RATE,
            horizon=HORIZON,
            scale=source.scale,
        )

    if not independent:
        return run(data)
    axes = [
        run(
            Trial(
                data.reference[:, i : i + 1], data.packets, data.expiry, data.source[:, i : i + 1]
            )
        ).state
        for i in range(len(source.axes))
    ]
    return Replay(np.concatenate(axes, axis=2), Counter())


def measure(data, result, scale):
    state = result.state
    jerk = RATE * np.diff(state[:, 2], axis=0)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite trajectory")
    for values, cap in ((state[:, 1], VELOCITY), (state[:, 2], ACCELERATION), (jerk, JERK)):
        if np.max(np.abs(values)) > (cap + 1e-5) * scale:
            raise ValueError("sampled reference exceeds limits")
    error = state[:, 0] - data.reference
    deadlines = np.flatnonzero((data.expiry > 0) & (data.expiry == np.arange(len(state))))
    if len(deadlines) != 2:
        raise ValueError("expected two expiry events per episode")
    held = np.max(np.abs(state[deadlines, 1:]), axis=(1, 2)) <= scale * 1e-6
    endpoint = np.max(np.abs(error[deadlines]), axis=1)
    return (
        float(np.mean(error**2)),
        float(np.mean(jerk**2)),
        int(held.sum()),
        int((held & (endpoint <= 0.002 * scale)).sum()),
        float(endpoint.max()),
        result.rejected,
    )


def one(args):
    source, i, episode, names, seed = args
    data, chunks = packets(source, i, episode, names, seed)
    scores = {}
    for mode in ("shared", "independent", "free", "target", "strict"):
        if mode in ("shared", "independent"):
            output = guard(source, data, mode == "independent")
        else:
            output = spline(source, data, chunks, mode)
        scores[mode] = measure(data, output, source.scale)
    return len(chunks), scores


def summarize(outputs):
    summary = {}
    for mode in outputs[0][1]:
        scores = [row[mode] for _, row in outputs]
        mse, msj, held, success, worst, rejected = zip(*scores, strict=True)
        summary[mode] = dict(
            rmse=float(np.sqrt(np.mean(mse))),
            rms_jerk=float(np.sqrt(np.mean(msj))),
            held=sum(held),
            success=sum(success),
            worst=max(worst),
            rejected=dict(sum(rejected, Counter())),
        )
    comparisons = []
    for _, row in outputs:
        target = row["target"]
        backup = row["independent"]
        comparisons.append([target[0] < backup[0], target[1] < backup[1]])
    return dict(
        episodes=len(outputs),
        target_vs_independent=dict(
            lower_rmse=sum(x for x, _ in comparisons),
            lower_jerk=sum(y for _, y in comparisons),
            lower_both=sum(x and y for x, y in comparisons),
        ),
        deadlines=2 * len(outputs),
        packets=sum(n for n, _ in outputs),
        methods=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", type=Path, help="directory of pinned NAME.json and NAME.parquet files"
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED, help="seed for packet arrival times")
    args = parser.parse_args()
    if args.jobs < 1 or args.seed < 0:
        parser.error("provide a positive worker count and a nonnegative seed")
    result = {"seed": args.seed}
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for source in SOURCES:
            names, episodes = read(source, args.local)
            result[source.name] = summarize(
                list(
                    pool.map(
                        one, ((source, i, e, names, args.seed) for i, e in enumerate(episodes))
                    )
                )
            )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
