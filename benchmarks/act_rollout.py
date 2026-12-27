"""Closed-loop ALOHA stress test, independent of the fixed-packet delay replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gym_aloha  # noqa: F401  # register the environment
import gymnasium as gym
import numpy as np
from act_record import ARMS, FPS, LIMITS, OPTIONS, STRIDE, Policy
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig

from chunkservo import Limits, Planner, motion_requirements
from chunkservo.requirements import _handoff

ENV = "gym_aloha/AlohaTransferCube-v0"


def episode(env, policy, seed, method, delay, camera, audit):
    stride = 100 if method == "full_chunk" else 90 if method.endswith("_90") else STRIDE
    use_planner = method.startswith("spline") or method == "no_penalty"
    if stride + delay > 100:
        raise ValueError("stride and delay would exhaust the action queue")
    witnesses = []
    camera.keep_top = True
    obs, _ = env.reset(seed=seed)
    policy.policy.reset()
    queue = ActionQueue(RTCConfig(enabled=True))
    q0 = obs["agent_pos"].copy()
    planner = Planner(
        q0[ARMS], Limits(**LIMITS), smoothness=0 if method == "no_penalty" else 64, **OPTIONS
    )
    caps = np.repeat(
        np.array([[LIMITS[name]] for name in ("velocity", "acceleration", "jerk")]),
        len(ARMS),
        axis=1,
    )
    command = [q0[ARMS]]
    measured = [q0[ARMS]]
    highest = rejected = 0
    first_300 = None
    for step in range(env.spec.max_episode_steps):
        # Explicit simulated ticks. CPU inference and rendering do not advance physics.
        if step % stride == 0:
            pending = policy(obs["pixels"]["top"], obs["agent_pos"])
        if step % stride == delay:
            # Only queue management is used. ACT has no RTC inpainting here.
            queue.merge(pending, pending, real_delay=delay)
            if use_planner:
                update = planner.submit(
                    pending.numpy()[:, ARMS],
                    observed_at=(step - delay) / FPS,
                    now=step / FPS,
                    period=1 / FPS,
                )
                rejected += int(not update.accepted)
                if audit and update.accepted:
                    if update.splice != step / FPS:
                        raise AssertionError("expected the handoff on the current tick")
                    target = pending.numpy()[delay + 1 : delay + 2, ARMS]
                    bounds = _handoff(
                        np.array([0]),
                        np.array([(step + 1) / FPS]),
                        target,
                        planner.plan,
                        update.splice,
                        caps,
                    )
                    floor = np.array(
                        [x["minimum_error"] if x else 0 for x in bounds["error_floor"]]
                    )
                    witnesses.append((step + 1, float(floor.max())))
        target = queue.get()
        if target is None and step >= delay:
            raise RuntimeError("unplanned queue exhaustion")
        action = q0.copy() if target is None else target.numpy().astype(float)
        if use_planner:
            # Grippers always come directly from the same queue strategy.
            action[ARMS] = planner.sample(step / FPS).q
        command.append(action[ARMS])
        camera.keep_top = (step + 1) % stride == 0
        obs, reward, done, truncated, info = env.step(action)
        measured.append(obs["agent_pos"][ARMS])
        highest = max(highest, int(reward))
        if step == 299 or (done and step < 299):
            first_300 = dict(
                steps=step + 1,
                success=bool(info["is_success"]),
                peak_reward=highest,
                max_command_step_rad=float(abs(np.diff(command, axis=0)).max()),
                max_observed_step_rad=float(abs(np.diff(measured, axis=0)).max()),
            )
        if done or truncated:
            break
    steps = np.diff(command, axis=0)
    result = dict(
        seed=seed,
        method=method,
        delay_ticks=delay,
        success=bool(info["is_success"]),
        peak_reward=highest,
        steps=step + 1,
        rejected=rejected,
        max_command_step_rad=float(abs(steps).max()),
        rms_command_step_rad=float(np.sqrt(np.mean(steps**2))),
        max_observed_step_rad=float(abs(np.diff(measured, axis=0)).max()),
    )

    if env.spec.max_episode_steps == 400:
        result["first_300"] = first_300
    if audit:
        # Use only commands actually sent. The initial pose is not a command.
        needs = motion_requirements(command[1:], period=1 / FPS, tolerance=0.01)
        result["required_peaks"] = {
            name: max(w["minimum"] for w in needs[name])
            for name in ("velocity", "acceleration", "jerk")
        }
        floors = [x for t, x in witnesses if t < len(steps)]
        result["first_step_floor_rad"] = floors
    return result


class Camera:
    """Avoid rendering unused views. --full-render keeps the stock renderer."""

    def __init__(self, env, full_render):
        self.physics = env.unwrapped._env.physics
        self.original = self.physics.render
        self.blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.keep_top = True
        if not full_render:
            self.physics.render = self.render

    def render(self, *args, **kwargs):
        if self.keep_top and kwargs.get("camera_id") == "top":
            return self.original(*args, **kwargs)
        return self.blank

    def close(self):
        self.physics.render = self.original
        self.physics.free()


def run(args):
    policy = Policy(args.cache)
    env = gym.make(
        ENV, max_episode_steps=args.steps, obs_type="pixels_agent_pos", disable_env_checker=True
    )
    camera = Camera(env, args.full_render)
    try:
        with args.out.open("x", encoding="utf-8") as out:
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                for method in args.methods:
                    for delay in [0] if method == "full_chunk" else args.delays:
                        result = episode(env, policy, seed, method, delay, camera, args.audit)
                        print(json.dumps(result, allow_nan=False), file=out, flush=True)
                        print(seed, method, delay, result["peak_reward"], flush=True)
    finally:
        env.close()
        camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=[300, 400], default=300)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--delays", type=int, nargs="+", choices=range(STRIDE), default=[0, 5, 10])
    choices = ["full_chunk", "queue", "spline"]
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=choices + ["no_penalty", "queue_90", "spline_90"],
        default=choices,
    )
    parser.add_argument("--full-render", action="store_true")
    run(parser.parse_args())
