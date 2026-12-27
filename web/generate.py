"""Build the browser replay from synthetic inputs, Chunkservo and Ruckig."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from chunkservo import Limits, Planner

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))
from aloha import ACCELERATION, JERK, VELOCITY, Trial  # noqa: E402
from endpoints import aimed  # noqa: E402

HZ = 150
HORIZON = 90
END = 150
SIZE = 211
TIME = np.arange(SIZE) / HZ


def sample(source: str, t):
    if source == "sweep":
        return np.deg2rad(-11 * np.sin(4.2 * t))
    if source == "reverse":
        return np.deg2rad(10 * np.sin(5 * t) - 2 * np.sin(10 * t))
    return np.deg2rad(52 / (1 + np.exp(-16 * (t - 0.8))))


def compute(source: str, fps: int, latency: int):
    step = HZ // fps
    delay = latency * HZ // 1000
    values = sample(source, np.arange(fps + 1) / fps)
    q = np.interp(np.arange(SIZE), np.arange(fps + 1) * step, values)
    arrivals = {t + delay: t for t in (0, 30, 60)}
    expiry = np.zeros(SIZE, dtype=int)
    for tick, obs in arrivals.items():
        expiry[tick:] = obs + HORIZON
    trial = Trial(q[:, None], arrivals, expiry, values[:, None])
    guard = aimed(trial, mode="guard", lead=11, radius=6, rate=HZ, horizon=HORIZON)
    runs = {}

    def store(name, output, rejected):
        q0, v, a = output.T
        jerk = np.r_[0, np.diff(a)] * HZ
        held = max(abs(v[END]), abs(a[END])) <= 1e-6
        miss = abs(q0[END] - q[END])
        for curve, cap in ((v, VELOCITY), (a, ACCELERATION), (jerk, JERK)):
            if np.max(np.abs(curve)) > cap + 1e-5:
                raise ValueError("Limit violation")
        runs[name] = {
            "p": np.rad2deg(q0).round(5).tolist(),
            "v": np.rad2deg(v).round(5).tolist(),
            "j": jerk.round(4).tolist(),
            "held": bool(held),
            "miss": round(float(np.rad2deg(miss)), 5),
            "rmse": round(float(np.rad2deg(np.mean((q0[:151] - q[:151]) ** 2) ** 0.5)), 5),
            "jerk": round(float(np.mean(jerk[1:151] ** 2) ** 0.5), 4),
            "rejected": rejected,
        }

    store("guard", guard.state[:, :, 0], [])
    for mode in ("free", "target", "strict"):
        planner = Planner(
            [q[0]],
            Limits(VELOCITY, ACCELERATION, JERK),
            terminal="free" if mode == "free" else "target",
            max_endpoint_error=np.deg2rad(0.1) if mode == "strict" else None,
            knot_dt=0.02,
        )
        state, dropped = [], []
        for tick, t in enumerate(TIME):
            if tick in arrivals:
                obs = arrivals[tick]
                update = planner.submit(
                    q[obs : obs + HORIZON + 1 : step, None],
                    observed_at=obs / HZ,
                    now=t,
                    times=np.arange(obs, obs + HORIZON + 1, step) / HZ,
                )
                if not update.accepted:
                    dropped.append([tick, update.reason])
            ref = planner.sample(t)
            state.append([ref.q[0], ref.v[0], ref.a[0]])
        store(mode, np.asarray(state), dropped)
    return {
        "positions": np.rad2deg(q[:151]).round(6).tolist(),
        "arrivals": list(arrivals),
        "runs": runs,
    }


def main():
    data = {
        f"{case}-{fps}-{delay}": compute(case, fps, delay)
        for case in ("sweep", "reverse", "reach")
        for fps in (30, 50)
        for delay in range(0, 241, 40)
    }
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    raw = (HERE.parent / "docs" / "multi-robot-results.json").read_text()
    table = json.dumps(json.loads(raw), separators=(",", ":"), allow_nan=False)
    (HERE / "runs.js").write_text(
        "window.chunkRuns=" + text + ";\nwindow.chunkBench=" + table + ";\n"
    )


if __name__ == "__main__":
    main()
