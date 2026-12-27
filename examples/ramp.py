"""Stress a straight ramp and separate two definitions of RMS jerk."""

import numpy as np
import ruckig
from endpoints import Trial, aimed

from chunkservo import Limits, Planner

ticks = np.arange(76) / 125
rows = np.arange(31) / 50


def guard_integral(ref, delay, expected):
    """Replay the accepted Ruckig trajectory inside each 8 ms interval.

    'aimed' stores tick states only. Validate the reconstructed tick states
    against the original function. This reconstruction is a modelling choice.
    """
    inp = ruckig.InputParameter(1)
    inp.max_velocity = [2.0]
    inp.max_acceleration = [12.0]
    inp.max_jerk = [160.0]
    inp.synchronization = ruckig.Synchronization.No
    motion = ruckig.Ruckig(1, 0.008)

    def calculate(x, goal):
        inp.current_position, inp.current_velocity, inp.current_acceleration = x
        inp.target_position = [goal]
        tr = ruckig.Trajectory(1)
        result = motion.calculate(inp, tr)
        assert result in (ruckig.Result.Working, ruckig.Result.Finished)
        return tr

    x = ([0.0], [0.0], [0.0])
    plan = calculate(x, ref[-1])
    start = delay
    energy = 0.0
    actual = np.zeros_like(expected)
    for i in range(delay, 75):
        aim = min(75, i + 9)
        test = calculate(x, ref[aim - 5 : aim + 6].mean())
        after = test.at_time(min(0.008, test.duration))
        backup = calculate(after, ref[-1])
        if backup.duration <= (74 - i) / 125 + 1e-12:
            trajectory = test
            a, b = 0.0, 0.008
            start, plan = i + 1, backup
        else:
            trajectory = plan
            a, b = (i - start) / 125, (i + 1 - start) / 125
        profile = trajectory.profiles[0][0]
        assert profile.brake.duration == 0
        edges = np.r_[0.0, np.cumsum(profile.t)]
        energy += np.dot(np.diff(np.clip(edges, a, b)), np.square(profile.j))
        x = plan.at_time(min((i + 1 - start) / 125, plan.duration))
        actual[i + 1] = np.ravel(x)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.0)
    return np.sqrt(energy / 0.6)


def spline(y, delay):
    p = Planner([0], Limits(2, 12, 160), knot_dt=0.02, terminal="target", smoothness=64)
    initial = p.plan
    update = p.submit(y[:, None], observed_at=0.0, now=ticks[delay], times=rows)
    assert update.accepted
    states = [(initial if i < delay else p.plan).sample(t) for i, t in enumerate(ticks)]
    qva = np.array([[s.q[0], s.v[0], s.a[0]] for s in states])
    energy = np.sum(np.diff(p.plan.controls[:, 0], n=3) ** 2) / 0.02**5
    return qva, np.sqrt(energy / 0.6)


def score(traj, ref, continuous):
    np.testing.assert_allclose(traj[-1], [ref[-1], 0.0, 0.0], atol=1e-8, rtol=0.0)
    return np.array(
        [
            1000 * np.sqrt(np.mean((traj[:, 0] - ref) ** 2)),
            np.sqrt(np.mean((np.diff(traj[:, 2]) * 125) ** 2)),
            continuous,
        ]
    )


def ramp(delay):
    y = 0.25 * (np.arange(31) / 30)
    ref = np.interp(ticks, rows, y)
    data = Trial(ref[:, None], {delay: 0}, np.where(np.arange(76) < delay, 0, 75), y[:, None])
    rk = aimed(data, mode="guard", lead=9, radius=5).state[:, :, 0]
    cs, rms = spline(y, delay)
    return score(cs, ref, rms), score(rk, ref, guard_integral(ref, delay, rk))


def quintic():
    d = 0.25
    duration = 0.6 - ticks[8]

    def curve(t):
        u = np.clip((t - ticks[8]) / duration, 0.0, 1.0)
        return d * np.column_stack(
            (
                10 * u**3 - 15 * u**4 + 6 * u**5,
                30 * u**2 * (1 - u) ** 2 / duration,
                60 * u * (1 - u) * (1 - 2 * u) / duration**2,
            )
        )

    y = curve(rows)[:, 0]
    ref = np.interp(ticks, rows, y)
    cs, rms = spline(y, 8)
    assert 1.875 * d / duration < 2 and 10 * d / np.sqrt(3) / duration**2 < 12
    assert 60 * d / duration**3 < 160
    return score(cs, ref, rms), score(curve(ticks), ref, np.sqrt(720 * d * d / duration**5 / 0.6))


if __name__ == "__main__":
    np.set_printoptions(precision=6)
    print("positions RMSE (mrad), tick RMS jerk, continuous RMS jerk (rad/s^3)")
    values = []
    for delay in range(4, 19):
        cs, rk = ramp(delay)
        print(delay * 8, "ms Chunkservo", cs, "Ruckig", rk)
        values.append(rk < cs)
    print(
        "Ruckig lower",
        np.sum(values, axis=0),
        "both first two",
        np.all(np.array(values)[:, :2], axis=1).sum(),
    )
    cs, poly = quintic()
    print("quintic input, Chunkservo", cs, "direct quintic", poly)
