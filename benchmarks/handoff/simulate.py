"""Closed-loop ACT test using the installed LeRobot aligned blend on ALOHA."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np
from lerobot.inference.contracts import (
    ActionChunk,
    ActionProvenance,
    ExecutionMode,
    ObservationSnapshot,
)
from lerobot.inference.execution import ChunkRuntime

from chunkservo import refine_handoff

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from act_record import ARMS, FPS, Policy  # noqa: E402
from act_rollout import ENV, Camera  # noqa: E402

DELAY = 5


def episode(policy, env, camera, seed, stride, refine):
    camera.keep_top = True
    obs, _ = env.reset(seed=seed)
    policy.policy.reset()
    q0 = obs["agent_pos"].copy()
    commands, measured = [q0], [q0]
    tick = corrections = 0
    change = None
    runtime = ChunkRuntime(
        mode=ExecutionMode.CHUNK,
        action_interval=1 / FPS,
        refill_seconds=2,
        max_observation_age_s=5,
        action_timeout_s=2,
        startup_timeout_s=2,
        chunk_merge="aligned",
        blend_steps=5,
        blend_weight=0.5,
        blend_indices=tuple(ARMS),
        clock=lambda: tick / FPS,
    )
    runtime.activate()
    for tick in range(300):
        if tick % stride == 0:
            stamp = ObservationSnapshot({}, tick / FPS, "transfer", observation_id=str(tick))
            request = runtime.begin(runtime.anchor_observation(stamp))
            if request is None:
                raise RuntimeError(runtime.failure or "request unavailable")
            pending = policy(obs["pixels"]["top"], obs["agent_pos"])
        if tick % stride == DELAY:
            previous = runtime.queue.snapshot().canonical_actions
            source = ActionProvenance((tick - DELAY) / FPS, "transfer")
            reply = ActionChunk(None, pending, source, 100)
            if not runtime.accept(request, reply, task_version=0):
                raise RuntimeError(runtime.failure or str(runtime.last_accept))
            trim = runtime.last_accept["trimmed_actions"]
            n = runtime.last_accept["blended_steps"]
            if (trim, n) != ((0, 0) if tick == DELAY else (5, 5)):
                raise RuntimeError("unexpected queue alignment")
            if n:
                original = runtime.queue.snapshot().canonical_actions.numpy()[:n]
                expected = pending[trim : trim + n].numpy().copy()
                expected[:, ARMS] = 0.5 * (expected[:, ARMS] + previous.numpy()[:n, ARMS])
                np.testing.assert_equal(original, expected)
                if refine:
                    change = refine_handoff(
                        np.array(commands[-3:]), original, pending[trim:], axes=ARMS
                    )
                    corrections += int(np.any(change.commands != change.baseline))
        item = runtime.pop()
        if runtime.failure or (item is None) != (tick < DELAY):
            raise RuntimeError(runtime.failure or "unexpected queue state")
        q = q0.copy() if item is None else item[0].numpy().astype(float)
        # Splices end before the next query. All pending rows at that query
        # are unchanged in LeRobot, so no runtime or cursor mutation is needed.
        if change is not None:
            row = (tick - DELAY) % stride
            np.testing.assert_equal(q, change.baseline[row])
            q = change.commands[row].copy()
        commands.append(q)
        camera.keep_top = (tick + 1) % stride == 0
        obs, _, done, truncated, info = env.step(q)
        measured.append(obs["agent_pos"].copy())
        if done or truncated:
            break
    runtime.deactivate()

    def peaks(rows):
        return [float(abs(np.diff(np.asarray(rows)[:, ARMS], k, axis=0)).max()) for k in (1, 2, 3)]

    return dict(
        seed=seed,
        stride=stride,
        refine=refine,
        success=bool(info["is_success"]),
        ticks=tick + 1,
        corrections=corrections,
        command=peaks(commands),
        observed=peaks(measured),
    )


def run(cache, out):
    policy = Policy(cache)
    env = gym.make(
        ENV, max_episode_steps=300, obs_type="pixels_agent_pos", disable_env_checker=True
    )
    camera = Camera(env, False)
    try:
        with out.open("x", encoding="utf-8") as f:
            for case in product(range(20, 40), (25, 90), (False, True)):
                row = episode(policy, env, camera, *case)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(*case, row["success"], flush=True)
    finally:
        env.close()
        camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.cache, args.out)
