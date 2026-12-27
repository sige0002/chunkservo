"""A delayed 20 Hz action stream sampled at 125 Hz. All clocks are simulated.

The two functions correspond to a planning worker and a reference consumer.
No robot APIs are involved. See docs/integration.md for real-clock handoff.
"""

import numpy as np

from chunkservo import Limits, Planner

planner = Planner(
    q0=[0.0, 0.0],
    limits=Limits(velocity=2.0, acceleration=12.0, jerk=160.0, lower=-1.5, upper=1.5),
    horizon=0.6,
    max_age=0.20,
)


def on_inference(obs_time, joint_positions, received, ready):
    candidate = planner.prepare(
        joint_positions, observed_at=obs_time, now=received, period=0.05, lead=0.012
    )
    # 'ready' is a recorded or simulated completion time. In a live worker
    # read the common monotonic clock again *after* prepare returns.
    return planner.commit(candidate, now=ready)


def on_tick(t):
    return planner.sample(t)


def main():
    # A 600 ms trajectory, four updates, then silence.
    observations = iter(range(0, 100, 25))
    next_observation = next(observations, None)
    for tick in range(200):
        t = tick / 125
        if next_observation is not None and tick == next_observation + 10:
            obs = next_observation / 125
            times = obs + np.arange(13) / 20.0
            positions = np.column_stack((0.3 * np.sin(4 * times), -0.2 * np.sin(4 * times)))
            # The packet has taken 72 ms to reach the planning worker.
            # The simulated solve takes another 8 ms.
            update = on_inference(obs, positions, received=t - 0.008, ready=t)
            if not update.accepted:
                raise RuntimeError(update.reason)
            print(
                f"t={t:.3f}  splice={update.splice:.3f}  skipped={update.skipped}  "
                f"request by={planner.request_by(latency=0.1, lead=0.012):.3f}  "
                f"rest={update.rest_at:.3f}"
            )
            next_observation = next(observations, None)
        reference = on_tick(t)
        if tick % 25 == 0:
            print(f"t={t:.3f}  q={reference.q.round(4)}  holding={reference.holding}")
    assert reference.holding and np.all(reference.v == 0.0) and np.all(reference.a == 0.0)


if __name__ == "__main__":
    main()
