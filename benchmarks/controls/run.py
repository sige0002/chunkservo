"""Summarize matched ALOHA outcomes, or run four ACT execution controls."""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "docs" / "rollouts"
TRIALS = HERE / "trials.jsonl"
SEEDS = range(20, 40)
STRIDES = (25, 90)
METHODS = ("clip", "ruckig", "aligned", "blend")
CAPS = {"velocity": 2, "acceleration": 12, "jerk": 160}
DELAY = 5
HZ = 50


def bounds(commands):
    # Freeze the original row spacings for comparison with the 300-tick holdout.
    # Evaluate their uniform-clock formula directly, independent of CLI defaults.
    import numpy as np

    q = np.asarray(commands)
    span = len(q) - 1
    strides = {1 << k for k in range(span.bit_length())}
    strides.update(span // k for k in (1, 2, 3) if k <= span)
    peaks = dict.fromkeys(CAPS, 0.0)
    for stride in strides:
        diff = q
        for k, name in enumerate(CAPS, 1):
            if len(diff) <= stride:
                break
            diff = diff[stride:] - diff[:-stride]
            lower = (float(abs(diff).max()) - 0.01 * 2**k) * (HZ / stride) ** k
            peaks[name] = max(peaks[name], lower)
    return peaks


class Preview:
    """Run independent-axis, point-to-point Ruckig one preview step at a time."""

    def __init__(self, q):
        import ruckig

        n = len(q)
        self.motion = ruckig.Ruckig(n, 1 / HZ)
        self.traj = ruckig.Trajectory(n)
        self.inp = inp = ruckig.InputParameter(n)
        inp.synchronization = ruckig.Synchronization.No
        inp.max_velocity = [CAPS["velocity"]] * n
        inp.max_acceleration = [CAPS["acceleration"]] * n
        inp.max_jerk = [CAPS["jerk"]] * n
        inp.current_position = q.tolist()

    def step(self, actions, i, arms):
        import numpy as np
        import ruckig

        inp = self.inp
        # Emit the inherited reference now. Calculate the next tick from this packet.
        q = actions[i].copy()
        q[arms] = inp.current_position
        aim = min(i + 4, len(actions) - 1)
        inp.target_position = actions[aim - 2 : aim + 3, arms].mean(axis=0).tolist()
        result = self.motion.calculate(inp, self.traj)
        if result not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f"Ruckig returned {result}")
        old = np.array(inp.current_acceleration)
        state = self.traj.at_time(min(1 / HZ, self.traj.duration))
        inp.current_position, inp.current_velocity, inp.current_acceleration = state
        peaks = [
            np.max(np.abs(state[1])),
            np.max(np.abs(state[2])),
            np.max(abs(state[2] - old)) * HZ,
        ]
        if any(not value <= cap + 1e-6 for value, cap in zip(peaks, CAPS.values(), strict=True)):
            raise RuntimeError("Preview exceeded a sampled limit")
        return q


def episode(policy, env, camera, seed, stride, method):
    import numpy as np
    from act_record import ARMS
    from lerobot.inference.contracts import (
        ActionChunk,
        ActionProvenance,
        ExecutionMode,
        ObservationSnapshot,
    )
    from lerobot.inference.execution import ChunkRuntime

    camera.keep_top = True
    obs, _ = env.reset(seed=seed)
    policy.policy.reset()
    q0 = obs["agent_pos"].copy()
    commands = [q0[ARMS].astype(float)]
    measured = [commands[0].copy()]
    highest = 0
    out = dict(seed=seed, stride=stride, method=method, delay_ticks=DELAY)
    preview = Preview(commands[0]) if method == "ruckig" else None
    runtime = None
    tick = 0
    if method in ("aligned", "blend"):
        blending = method == "blend"
        runtime = ChunkRuntime(
            mode=ExecutionMode.CHUNK,
            action_interval=1 / HZ,
            refill_seconds=2,
            max_observation_age_s=5,
            action_timeout_s=2,
            startup_timeout_s=2,
            chunk_merge="aligned",
            blend_steps=5 if blending else 0,
            blend_weight=0.5,
            blend_indices=tuple(ARMS) if blending else (),
            clock=lambda: tick / HZ,
        )
        runtime.activate()
        out.update(trimmed=[], blended=[])

    for tick in range(400):
        if tick % stride == 0:
            if runtime is not None:
                # ACT consumes the image and state directly. Only the timestamp
                # and cursor are needed to schedule its reply locally.
                stamp = ObservationSnapshot({}, tick / HZ, "transfer", observation_id=str(tick))
                request = runtime.begin(runtime.anchor_observation(stamp))
                if request is None:
                    raise RuntimeError(runtime.failure or "Request unavailable")
            pending = policy(obs["pixels"]["top"], obs["agent_pos"])
        if tick % stride == DELAY:
            if runtime is not None:
                source = ActionProvenance((tick - DELAY) / HZ, "transfer")
                reply = ActionChunk(None, pending, source, 100)
                if not runtime.accept(request, reply, task_version=0):
                    raise RuntimeError(runtime.failure or str(runtime.last_accept))
                out["trimmed"].append(runtime.last_accept["trimmed_actions"])
                out["blended"].append(runtime.last_accept["blended_steps"])
            else:
                actions = pending.numpy().astype(float)
        if runtime is not None:
            item = runtime.pop()
            if runtime.failure or (item is None) != (tick < DELAY):
                raise RuntimeError(runtime.failure or "Unexpected queue state")
            q = q0.copy() if item is None else item[0].numpy().astype(float)
        elif tick < DELAY:
            q = q0.copy()
        else:
            i = (tick - DELAY) % stride + DELAY
            if preview is not None:
                q = preview.step(actions, i, ARMS)
            else:
                q = actions[i].copy()
                previous = commands[-1]
                q[ARMS] = previous + np.clip(q[ARMS] - previous, -0.04, 0.04)
        commands.append(q[ARMS].copy())
        camera.keep_top = (tick + 1) % stride == 0
        obs, reward, done, truncated, info = env.step(q)
        measured.append(obs["agent_pos"][ARMS].copy())
        highest = max(highest, int(reward))
        if tick == 299 or done or truncated:
            metrics = dict(
                steps=tick + 1,
                success=bool(info["is_success"]),
                peak_reward=highest,
                max_command_step_rad=float(abs(np.diff(commands, axis=0)).max()),
                max_observed_step_rad=float(abs(np.diff(measured, axis=0)).max()),
            )
            if tick <= 299:
                out.update(required_peaks=bounds(commands[1:]), first_300=metrics)
        if done or truncated:
            break
    if runtime is not None:
        runtime.deactivate()
    return dict(out, **metrics)


def simulate(cache, dest, seeds):
    import gymnasium as gym
    from act_record import Policy
    from act_rollout import ENV, Camera

    with dest.open("x", encoding="utf-8") as stream:
        policy = Policy(cache)
        env = gym.make(
            ENV, max_episode_steps=400, obs_type="pixels_agent_pos", disable_env_checker=True
        )
        camera = Camera(env, False)
        try:
            for args in product(seeds, STRIDES, METHODS):
                row = episode(policy, env, camera, *args)
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True
                )
                print(*args, row["steps"], row["success"], flush=True)
        finally:
            env.close()
            camera.close()


def read_trials(path, seeds=SEEDS):
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["seed"], row["stride"], row["method"])
        if (
            key in results
            or row["delay_ticks"] != DELAY
            or row["stride"] not in STRIDES
            or row["method"] not in METHODS
        ):
            raise ValueError(f"Duplicate or unexpected delay for {key}")
        first = row["first_300"]
        for sample, limit in ((first, 300), (row, 400)):
            if (
                type(sample["steps"]) is not int
                or type(sample["success"]) is not bool
                or sample["peak_reward"] not in range(5)
                or sample["success"] != (sample["peak_reward"] == 4)
                or not 0 < sample["steps"] <= limit
                or (not sample["success"] and sample["steps"] != limit)
            ):
                raise ValueError(f"Invalid {limit}-tick outcome for {key}")
        if (
            first["steps"] != min(row["steps"], 300)
            or first["peak_reward"] > row["peak_reward"]
            or (first["success"] and row["steps"] > 300)
            or (row["steps"] <= 300 and any(row[k] != v for k, v in first.items()))
        ):
            raise ValueError(f"Invalid prefix for {key}")
        for name in ("max_command_step_rad", "max_observed_step_rad"):
            if not 0 <= first[name] <= row[name] < math.inf:
                raise ValueError(f"Invalid step measurement for {key}")
        peaks = row["required_peaks"]
        if peaks.keys() != CAPS.keys() or not all(0 <= x < math.inf for x in peaks.values()):
            raise ValueError(f"Invalid derivative bound for {key}")
        if row["method"] in ("aligned", "blend"):
            later = len(range(DELAY, row["steps"], row["stride"])) - 1
            blend = 5 if row["method"] == "blend" else 0
            if row["trimmed"] != [0] + [DELAY] * later or row["blended"] != [0] + [blend] * later:
                raise ValueError(f"Unexpected runtime behavior for {key}")
        results[key] = row
    if set(results) != set(product(seeds, STRIDES, METHODS)):
        raise ValueError(f"Incomplete or unexpected control groups in {path}")
    return results


def verify(rows):
    reference = read_trials(TRIALS)
    for key, row in rows.items():
        recorded = reference[key]
        if row.keys() != recorded.keys() or any(
            row[k] != recorded[k] for k in row if k != "required_peaks"
        ):
            raise ValueError(f"Rollout differs from the recording for {key}")
        for k, peak in row["required_peaks"].items():
            expected = recorded["required_peaks"][k]
            if not math.isclose(peak, expected, rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError(f"Different {k} bound for {key}")
    print(f"Matched {len(rows)} control rollouts.")


def references(directory, seeds):
    from rollout_summary import read

    groups = {(k, DELAY) for k in ("queue", "spline", "queue_90", "spline_90", "no_penalty")}
    short = read(directory / "holdout.jsonl", SEEDS, groups, 300)
    long = read(directory / "extended.jsonl", SEEDS, groups, 400)
    for seed, stride, method in product(seeds, STRIDES, ("queue", "spline")):
        key = (method if stride == 25 else method + "_90", DELAY)
        first, row = short[key][seed], long[key][seed]
        if any(v != first[k] for k, v in row["first_300"].items()):
            raise ValueError(f"Reference prefix mismatch for {key} seed {seed}")
        yield (seed, stride, method), dict(row, required_peaks=first["required_peaks"])


def summarize(rows, seeds):
    print(f"Seeds per group = {len(seeds)}. Step medians in mrad and counts above caps use 6 s.")
    print("stride method success_6s success_8s command observed above_V above_A above_J")
    for stride, name in product(STRIDES, ("queue", "spline", *METHODS)):
        group = [rows[i, stride, name] for i in seeds]
        short = [r["first_300"] for r in group]
        peaks = [
            f"{1000 * median(x[k] for x in short):.2f}"
            for k in ("max_command_step_rad", "max_observed_step_rad")
        ]
        above = [
            sum(x["required_peaks"][k] > limit + 1e-6 for x in group) for k, limit in CAPS.items()
        ]
        print(
            stride,
            name,
            sum(x["success"] for x in short),
            sum(x["success"] for x in group),
            *peaks,
            *above,
        )
    print("Matched seeds where only one succeeded. All other seeds agreed.")
    print("stride method deadline spline_only other_only")
    for stride, name, deadline in product(STRIDES, ("queue", *METHODS), (6, 8)):
        winners = [[], []]
        for seed in seeds:
            a, b = rows[seed, stride, "spline"], rows[seed, stride, name]
            if deadline == 6:
                a, b = a["first_300"], b["first_300"]
            if a["success"] != b["success"]:
                winners[int(b["success"])].append(seed)
        print(stride, name, deadline, *winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trials", type=Path, help="Summarize an existing controls JSONL")
    source.add_argument("--out", type=Path, help="Run the controls and write a new JSONL")
    parser.add_argument("--base", type=Path, default=BASE, help="Holdout and extended directory")
    parser.add_argument("--cache", type=Path, help="ACT checkpoint cache for simulation")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds starting at 20")
    parser.add_argument("--verify", action="store_true", help="Check against bundled control rows")
    args = parser.parse_args()
    if not 1 <= args.seeds <= len(SEEDS):
        parser.error("--seeds must be between 1 and 20")
    if (args.out is None) != (args.cache is None):
        parser.error("Use --out and --cache together")
    seeds = SEEDS[: args.seeds]
    sys.path.insert(0, str(HERE.parent))
    reference = dict(references(args.base, seeds))
    if args.out is not None:
        simulate(args.cache, args.out, seeds)
    if args.out or args.trials:
        rows = read_trials(args.out or args.trials, seeds)
    else:
        if args.verify:
            parser.error("--verify requires --trials or --out")
        rows = read_trials(TRIALS)
    if args.verify:
        verify(rows)
    summarize(rows | reference, seeds)


if __name__ == "__main__":
    main()
