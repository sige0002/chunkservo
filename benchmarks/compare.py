"""Offline, seeded, matched action-chunk replay. No policy or hardware required."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import ruckig
import vla_governor as vg
from scipy.interpolate import make_interp_spline
from scipy.signal import savgol_filter

from chunkservo import Limits, Planner

HZ = 125
DT = 1 / HZ
N = 6
POLICY_DT = 0.05
UPDATE = 25
LAST = 625
HORIZON = 0.6
STOP = LAST + round(HORIZON * HZ)
CLOCK = np.arange(STOP + 31) / HZ
VEL, ACC, JERK = 2.0, 12.0, 160.0
POS = 1.5
LIMITS = Limits(VEL, ACC, JERK, -POS, POS)
TRAIN = (43, 71, 129)
TEST = tuple(range(3001, 3021))
KINDS = ("clean", "revised", "lost")
LEADS = (0.0, 0.016, 0.032, 0.048, 0.064, 0.080, 0.096, 0.112, 0.128, 0.16, 0.2, 0.24, 0.32)


@dataclass(frozen=True)
class Packet:
    observed: float
    times: np.ndarray
    positions: np.ndarray
    velocity: np.ndarray

    def lerp(self, t: np.ndarray, *, slope: bool = False) -> np.ndarray:
        values = self.velocity if slope else self.positions
        return np.column_stack(
            [np.interp(t, self.times, row, right=0.0 if slope else None) for row in values.T]
        )


@dataclass(frozen=True)
class Trial:
    packets: dict[int, Packet]
    true: np.ndarray
    latest: np.ndarray


def generate(seed: int, kind: str) -> Trial:
    """Draw smooth, unobserved underlying commands and noisy delivered chunks."""
    rng = np.random.default_rng(seed)
    freq = rng.uniform(1.8, 4.5, N)
    phase = rng.uniform(-np.pi, np.pi, N)
    gain = rng.uniform(0.18, 0.36, N)

    def target(t):
        t = t[:, None]
        z = np.clip((t - 0.15) / 0.9, 0.0, 1.0)
        ramp = z**3 * (10 + z * (-15 + 6 * z))
        return ramp * (gain * np.sin(freq * t + phase) + 0.035 * np.sin((freq + 3.0) * t - phase))

    packets = {}
    for tick in range(0, LAST + 1, UPDATE):
        obs = tick / HZ
        delay = int(rng.integers(4, 18))
        times = obs + np.arange(13) * POLICY_DT
        q = target(times)
        bias = rng.normal(0.0, 0.017, (1, N))
        noise = rng.normal(0.0, 0.004, q.shape)
        if kind != "clean":
            q = np.round((q + bias + noise) / 0.008) * 0.008
        if kind == "lost" and tick // UPDATE in (5, 6, 7, 14, 15, 16):
            continue
        # Slope estimates for Ruckig are available to any planner from the packet.
        v = savgol_filter(q, 5, 2, deriv=1, delta=POLICY_DT, axis=0)
        packets[tick + delay] = Packet(obs, times, q, v)
    latest = np.zeros((len(CLOCK), N))
    prev = 0
    for tick, packet in packets.items():
        latest[tick + 1 :] = packet.lerp(CLOCK[tick + 1 :])
        assert tick > prev
        prev = tick
    return Trial(packets, target(CLOCK), latest)


def run_ours(trial: Trial, smoothness: float = 64.0) -> np.ndarray:
    q = np.zeros_like(trial.true)
    planner = Planner(q[0], LIMITS, smoothness=smoothness)
    for tick, packet in trial.packets.items():
        u = planner.submit(
            packet.positions, observed_at=packet.observed, now=CLOCK[tick], times=packet.times
        )
        if not u.accepted:
            raise RuntimeError(f"rejected packet at {tick}: {u}")
        q[tick + 1 :] = planner.plan.positions(CLOCK[tick + 1 :])
    return q


def run_ruckig(trial: Trial, mode: str, lead: float, window: int = 0) -> np.ndarray:
    """Actual Ruckig Community. Duration mode also uses time synchronization."""
    q = np.zeros_like(trial.true)
    inp = ruckig.InputParameter(N)
    inp.max_velocity = [VEL] * N
    inp.max_acceleration = [ACC] * N
    inp.max_jerk = [JERK] * N
    inp.synchronization = ruckig.Synchronization.No
    if mode == "velocity":
        inp.control_interface = ruckig.ControlInterface.Velocity
    if mode == "duration":
        inp.minimum_duration = max(DT, lead)
        inp.synchronization = ruckig.Synchronization.Time
    out = ruckig.OutputParameter(N)
    engine = ruckig.Ruckig(N, DT)
    # For the custom deadline adapter, keep a feasible velocity-to-zero
    # trajectory and take the next tracking step only if it leaves time to stop.
    stop = ruckig.InputParameter(N)
    stop.max_velocity = [VEL] * N
    stop.max_acceleration = [ACC] * N
    stop.max_jerk = [JERK] * N
    stop.synchronization = ruckig.Synchronization.No
    stop.control_interface = ruckig.ControlInterface.Velocity
    backup = None
    deadline = 0.0
    ref = np.zeros_like(trial.true)
    v = np.zeros_like(trial.true)
    for tick in range(len(CLOCK) - 1):
        if tick in trial.packets:
            packet = trial.packets[tick]
            if window:
                packet = replace(
                    packet, positions=savgol_filter(packet.positions, window, 2, axis=0)
                )
            deadline = packet.times[-1]
            ahead = CLOCK[tick:] + lead
            ref[tick:] = packet.lerp(ahead)
            v[tick:] = np.clip(packet.lerp(ahead, slope=True), -VEL, VEL)
        if mode == "velocity":
            cmd = np.clip((ref[tick] - q[tick]) / max(DT, lead), -VEL, VEL)
            inp.target_velocity = cmd.tolist()
        else:
            inp.target_position = ref[tick].tolist()
            if mode in ("duration", "slope"):
                inp.target_velocity = v[tick].tolist()
        status = engine.update(inp, out)
        if status not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(status)
        if mode == "deadline" and deadline:
            out.pass_to_input(stop)
            path = ruckig.Trajectory(N)
            status = engine.calculate(stop, path)
            if status not in (ruckig.Result.Working, ruckig.Result.Finished):
                raise RuntimeError(status)
            if path.duration <= deadline - CLOCK[tick + 1] + 1e-10:
                backup = (CLOCK[tick + 1], path)
            else:
                assert backup is not None
                t0, hold = backup
                now = min(CLOCK[tick + 1] - t0, hold.duration)
                inp.current_position, inp.current_velocity, inp.current_acceleration = hold.at_time(
                    now
                )
                q[tick + 1] = inp.current_position
                continue
        out.pass_to_input(inp)
        q[tick + 1] = out.new_position
    return q


def run_governor(trial: Trial, stitch: int, filtering: str, lead: float = 0.0) -> np.ndarray:
    """Actual vla-governor. No collision cage for this kinematic comparison."""
    q = np.zeros_like(trial.true)
    limits = vg.JointLimits.uniform(
        N, pos_min=-POS, pos_max=POS, max_vel=VEL, max_acc=ACC, max_jerk=JERK
    )
    cfg = vg.GovernorConfig(
        dt=DT, stitch_horizon=stitch, tremor_filter=filtering, enable_collision_cage=False
    )
    gov = vg.VLAGovernor(vg.get_arm_preset("so101-6dof"), config=cfg, limits_override=limits)
    gov.reset(q[0].tolist())
    for tick in range(len(CLOCK) - 1):
        if tick in trial.packets:
            p = trial.packets[tick]
            # Already time-aligned. vla-governor uses one dt, so upsample the
            # remaining chunk to 125 Hz on receipt and do not drop it twice.
            end = round(p.times[-1] * HZ)
            gov.ingest_chunk(p.lerp(CLOCK[tick + 1 : end + 1] + lead).tolist())
        q[tick + 1] = gov.step()
    return q


def run_spline(trial: Trial, skip: float) -> np.ndarray:
    """C² quintic interpolation, clamped to rest at the last waypoint."""
    q = np.zeros_like(trial.true)
    spline = None
    prev_end = 0.0
    zero = np.zeros(N)
    for tick, p in trial.packets.items():
        now = CLOCK[tick]
        v = a = zero
        if spline is not None and now < prev_end:
            v = spline(now, nu=1)
            a = spline(now, nu=2)
        keep = p.times > now + skip
        t = np.r_[now, p.times[keep]]
        x = np.vstack([q[tick], p.positions[keep]])
        spline = make_interp_spline(t, x, k=5, bc_type=([(1, v), (2, a)], [(1, zero), (2, zero)]))
        prev_end = t[-1]
        q[tick + 1 :] = spline(np.minimum(CLOCK[tick + 1 :], prev_end))
    return q


def measure(trial: Trial, q: np.ndarray) -> dict:
    if not np.isfinite(q).all():
        raise ValueError("non-finite output")
    # The common output surface is a sequence of positions. These finite
    # differences detect some violations, not all intersample extrema.
    derivatives = [np.diff(q, k, axis=0) / DT**k for k in (1, 2, 3)]
    ratio = np.maximum.reduce(
        [np.max(abs(q[3:]), axis=1) / POS]
        + [
            np.max(abs(d[len(d) - len(q) + 3 :]), axis=1) / lim
            for d, lim in zip(derivatives, (VEL, ACC, JERK), strict=True)
        ]
    )

    def rms(a):
        return float(np.sqrt(np.mean(a * a)))

    return {
        "latent_mrad": 1000 * rms((q - trial.true)[: STOP + 1]),
        "latest_mrad": 1000 * rms((q - trial.latest)[: STOP + 1]),
        "rms_jerk": rms(derivatives[-1]),
        "max_ratio": float(np.max(ratio)),
        "violating_ticks": int(np.count_nonzero(ratio > 1.00001)),
        "moved_after_deadline": int(np.max(abs(q[STOP:] - q[STOP])) > 1e-8),
        "post_deadline_mrad": 1000 * float(np.max(abs(q[STOP:] - q[STOP]))),
    }


def assess(trials, fn, config):
    stats = [measure(trial, fn(trial, *config)) for trial in trials]

    def aggregate(k):
        vals = [row[k] for row in stats]
        if k in ("max_ratio", "post_deadline_mrad"):
            return max(vals)
        if k in ("violating_ticks", "moved_after_deadline"):
            return sum(vals)
        return float(np.sqrt(np.mean(np.square(vals))))

    return {key: round(aggregate(key), 8) for key in stats[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train = [generate(seed, kind) for seed in TRAIN for kind in KINDS]
    test = {kind: [generate(seed, kind) for seed in TEST] for kind in KINDS}
    tests = list(itertools.chain.from_iterable(test.values()))
    methods = [
        ("latest linear", lambda trial: trial.latest, [()]),
        ("quintic C2", run_spline, [(d,) for d in (0.016, 0.04, 0.08, 0.12, 0.16, 0.2, 0.25)]),
        (
            "vla-governor",
            run_governor,
            list(
                itertools.product(
                    (0, 5, 15, 25, 40, 60, 72), ("none", "savgol"), (0.0, 0.08, 0.16, 0.24, 0.32)
                )
            ),
        ),
        *[
            (
                f"Ruckig {mode}",
                run_ruckig,
                [
                    (mode, lead, w)
                    for lead in LEADS
                    for w in ((0, 5, 9) if mode in ("position", "deadline") else (0,))
                ],
            )
            for mode in ("position", "velocity", "slope", "duration", "deadline")
        ],
        ("chunkservo default", run_ours, [(64.0,)]),
        (
            "chunkservo tuned",
            run_ours,
            [(scale,) for scale in (0.0, 4.0, 16.0, 64.0, 128.0, 256.0, 1024.0)],
        ),
    ]
    doc = {
        "versions": {p: version(p) for p in ("daqp", "numpy", "scipy", "ruckig", "vla-governor")},
        "python": platform.python_version(),
        "machine": platform.machine(),
        "train": TRAIN,
        "test": TEST,
        "trials": len(tests),
        "results": {},
    }
    for label, fn, grid in methods:
        choices = [dict(setting=config, calibration=assess(train, fn, config)) for config in grid]
        best = min(choices, key=lambda row: row["calibration"]["latent_mrad"])["setting"]
        overall = assess(tests, fn, best)
        per_kind = {kind: assess(trials, fn, best) for kind, trials in test.items()}
        print(label, best, overall, flush=True)
        doc["results"][label] = dict(setting=best, overall=overall, per_kind=per_kind, grid=choices)
    if args.output:
        args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
