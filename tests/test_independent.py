"""Check analytical limits and handoffs against independent spline arithmetic."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, minimize

from chunkservo import Limits, Plan, Planner


def oracle(plan: Plan) -> BSpline:
    t = np.arange(-3, len(plan.controls) + 1) * plan.knot_dt
    return BSpline(t, plan.controls, 3)


@pytest.mark.parametrize(("h", "axes"), [(0.025, 14), (0.05, 2), (0.01, 6)])
def test_scipy_at_random_interior_times_and_splices(h, axes):
    rng = np.random.default_rng(240)
    vel = rng.uniform(0.75, 2.2, axes)
    acc = rng.uniform(5.0, 22.0, axes)
    jerk = rng.uniform(60.0, 250.0, axes)
    p = Planner(np.zeros(axes), Limits(vel, acc, jerk, -0.5, 0.5), knot_dt=h)
    updates = 0
    for i in range(70):
        obs = i * 0.125
        now = obs + rng.uniform(0.01, 0.1)
        q = rng.normal(0.0, 1.0, (18, axes))
        old = p.plan
        record = p.submit(q, observed_at=obs, now=now, lead=0.01, period=0.04)
        if not record.accepted:
            assert old is p.plan
            continue
        updates += 1
        plan = p.plan
        assert plan.rest_at <= obs + 0.6 and plan.rest_at <= obs + 0.68
        # Replacing a moving curve must keep its state and future prefix.
        for t in np.linspace(now, record.splice, 5):
            x, y = old.sample(t), plan.sample(t)
            for key in ("q", "v", "a"):
                assert_allclose(getattr(x, key), getattr(y, key), atol=1e-9)
        series = oracle(plan)
        ts = rng.uniform(plan.start, plan.rest_at, 37)
        local = ts - plan.start
        refs = [plan.sample(t) for t in ts]
        assert_allclose(plan.positions(ts), series(local), atol=1e-10)
        for k, key in enumerate(("q", "v", "a", "jerk")):
            values = series(local, nu=k)
            expected = [getattr(r, key) for r in refs]
            assert_allclose(values, expected, atol=2e-8)
            assert np.all(abs(values) <= (0.5, vel, acc, jerk)[k] + 1e-7)
        stop = (len(plan.controls) - 3) * h
        assert_allclose(series(stop), plan.sample(plan.rest_at).q, atol=1e-10)
        assert_allclose(series(stop, 1), 0, atol=1e-9)
        assert_allclose(series(stop, 2), 0, atol=1e-8)
        # Validate every velocity extremum analytically using the affine
        # acceleration's zero crossings, independent of the tick grid.
        knots = np.arange(len(plan.controls) - 2) * h
        v0 = series(knots, 1)
        a0 = series(knots, 2)
        j = series(knots[:-1] + h * 0.5, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = np.where(j != 0, -a0[:-1] / j, 0).clip(0.0, h)
        speed = v0[:-1] + tau * (a0[:-1] + 0.5 * tau * j)
        assert np.all(abs(speed) <= vel + 1e-8)
        assert np.all(abs(v0) <= vel + 1e-8)
        assert np.all(abs(a0) <= acc + 1e-8)
        assert np.all(abs(j) <= jerk + 2e-8)
    assert updates == 70


def test_optimum_checked_by_independent_scipy_slsqp():
    h = 0.1
    n = 7
    smoothness = 0.9
    p = Planner(
        [0.0], Limits(1.3, 8.0, 140.0, -0.22, 0.3), knot_dt=h, horizon=0.71, smoothness=smoothness
    )
    knots = np.arange(n + 1) / 10.0
    y = np.array([0.0, 1.0, 0.8, 0.5, 0.3, -0.2, 0.4, 0.1])
    update = p.submit(y[:, None], observed_at=0.0, now=0.0, times=knots)
    assert update.accepted

    # Optimize every control, including fixed start and repeated end.
    # scipy represents a cubic on this grid independently of our QP.
    def loss(c):
        basis = BSpline(np.arange(-3, len(c) + 1) * h, c, 3)
        return np.sum((basis(knots) - y) ** 2) + smoothness * np.sum(np.diff(c, 3) ** 2)

    eye = np.eye(n + 3)
    constraints = [LinearConstraint(np.vstack((eye[:3], np.diff(eye[-3:], axis=0))), 0.0, 0.0)]
    for order, limit in enumerate((1.3, 8.0, 140.0), start=1):
        radius = (1 - 1e-5) * limit * h**order
        constraints.append(LinearConstraint(np.diff(eye, order, axis=0), -radius, radius))
    result = minimize(
        loss,
        np.zeros(n + 3),
        constraints=constraints,
        method="SLSQP",
        bounds=[(-0.22, 0.3)] * (n + 3),
        options={"ftol": 1e-12, "maxiter": 200},
    )
    assert result.success, result.message
    assert_allclose(p.plan.controls.ravel(), result.x, atol=2e-6)


def test_extreme_replan_sequence_keeps_frozen_prefix_through_multiple_pending_updates():
    p = Planner([0.0], Limits(1.0, 10.0, 120.0), knot_dt=0.02)
    q = np.linspace(0.2, 0.5, 51)[:, None]
    for t in (0.005, 0.01, 0.015, 0.025, 0.04, 0.08, 0.15, 0.24):
        old = p.plan
        c = p.prepare(q, period=0.02, observed_at=t, now=t, lead=0.018)
        assert c.preview is not None
        ts = np.linspace(t, c.splice, 100)
        assert_allclose(c.preview.positions(ts), old.positions(ts), atol=1e-10)
        assert p.commit(c, now=t + 0.004).accepted
        q = -q
