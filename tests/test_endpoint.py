import json

import numpy as np
import pytest
from scipy.interpolate import BSpline

from chunkservo import Limits, Planner
from chunkservo.cli import main
from chunkservo.replay import replay

LIMITS = Limits(2, 12, 160, lower=-0.8, upper=0.8)


def send(planner, final=(0.1, -0.18), duration=0.6, now=0.064, obs=0.0):
    q = np.linspace([0.0, 0.0], final, 13)
    return planner.submit(
        q, observed_at=obs, now=now, times=np.linspace(obs, obs + duration, len(q))
    )


def test_zero_budget_hard_goal_and_exact_rest():
    planner = Planner([0, 0], LIMITS, terminal="target", max_endpoint_error=0)
    result = send(planner)
    assert result.accepted
    np.testing.assert_array_equal(result.endpoint_error, 0.0)
    plan = planner.plan
    b = BSpline(np.arange(-3, len(plan.controls) + 1) * plan.knot_dt, plan.controls, 3)
    t = plan.rest_at - plan.start
    np.testing.assert_allclose(b(t), [0.1, -0.18], atol=1e-14)
    for k in (1, 2):
        np.testing.assert_allclose(b(t, k), [0, 0], atol=1e-11)
    for x in (0.6, 5.0):
        np.testing.assert_array_equal(planner.sample(x).q, [0.1, -0.18])
    with pytest.raises(ValueError):
        result.endpoint_error[1] = 1.0


def test_axis_local_soft_fallback_but_atomic_tolerance():
    p = Planner([0, 0], LIMITS, terminal="target")
    u = send(p, (0.10, 4.0))
    assert u.accepted and u.endpoint_error[0] == 0 and u.endpoint_error[1] > 3.2
    assert p.plan.envelope()._within(LIMITS._resolve(2))
    assert p.sample(u.rest_at).q[0] == 0.1
    strict = Planner([0, 0], LIMITS, terminal="target", max_endpoint_error=[0, 0.02])
    assert send(strict).accepted
    old = strict.plan
    rejected = send(strict, (0.1, 4.0), now=0.26, obs=0.2)
    assert not rejected.accepted and rejected.reason == "endpoint_error"
    assert rejected.endpoint_error[1] > 3.2 and rejected.peak_error[1] > 3.2
    assert strict.plan is old and rejected.rest_at == old.rest_at


def test_position_bound_intersects_endpoint_band():
    p = Planner(
        [0, 0], Limits(3, 30, 300, upper=0.1), terminal="target", max_endpoint_error=[0, 0.06]
    )
    u = send(p, (-0.2, 0.15))
    assert u.accepted and 0.05 - 1e-12 <= u.endpoint_error[1] <= 0.06
    np.testing.assert_array_equal(p.sample(u.rest_at).q[0], -0.2)
    assert p.plan.envelope().upper[1] <= 0.1


def test_off_grid_target_uses_actual_last_row_and_honors_deadline():
    p = Planner([0, 0], LIMITS, terminal="target", max_endpoint_error=0)
    u = send(p, duration=0.587)
    assert u.accepted and u.rest_at == 0.575 and u.skipped + u.used == 13
    np.testing.assert_array_equal(p.sample(0.587).q, [0.1, -0.18])
    p = Planner([0, 0], LIMITS, terminal="target")
    r = send(p, duration=0.61)
    assert r.reason == "endpoint_after_horizon" and not r.accepted and r.endpoint_error is None


def test_one_retained_off_grid_row_is_an_explicit_goal():
    p = Planner([0, 0], LIMITS, terminal="target")
    u = p.submit([[0.01, 0.02]], times=[0.399], observed_at=0, now=0.02)
    assert u.accepted and u.used == 1
    np.testing.assert_array_equal(p.sample(0.399).q, [0.01, 0.02])


def test_target_and_overall_tracking_gates_are_independent():
    p = Planner([0, 0], LIMITS, terminal="target", max_error=0.00001)
    u = send(p)
    assert u.reason == "tracking_error" and not u.accepted
    np.testing.assert_array_equal(u.endpoint_error, [0, 0])
    assert np.any(u.peak_error > 1e-5)


def test_handoff_and_late_discard_keep_prior_reference():
    p = Planner([0, 0], LIMITS, terminal="target")
    assert send(p).accepted
    old = p.plan
    candidate = p.prepare(
        np.linspace([0, 0], [0.12, 0.05], 13), observed_at=0.2, now=0.24, period=0.05
    )
    for field in "qva":
        np.testing.assert_allclose(
            getattr(old.sample(candidate.splice), field),
            getattr(candidate.preview.sample(candidate.splice), field),
            atol=1e-12,
        )
    refused = p.commit(candidate, now=candidate.splice + 0.0001)
    assert refused.reason == "late_commit" and p.plan is old
    np.testing.assert_array_equal(refused.endpoint_error, [0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terminal": "maybe"},
        {"terminal": None},
        {"terminal": True},
        {"max_endpoint_error": 0.2},
        *[
            dict(terminal="target", max_endpoint_error=x)
            for x in [-1, False, float("nan"), [1, 2, 3], [0.001, -0.1]]
        ],
    ],
)
def test_no_implicit_mode_or_unsafe_error_values(kwargs):
    with pytest.raises(ValueError):
        Planner([0, 0], LIMITS, **kwargs)


def test_replay_options_and_cli(tmp_path):
    config = dict(
        q0=[0],
        limits=dict(velocity=1, acceleration=3, jerk=40),
        planner=dict(terminal="target", max_endpoint_error=0.001),
        chunks=[dict(positions=[[0], [2]], period=0.6, observed_at=0, now=0.04)],
    )
    data = replay(config)
    assert data["updates"][0]["reason"] == "endpoint_error"
    assert data["updates"][0]["endpoint_error"][0] > 1.0
    assert main(["demo", "--terminal", "target", "--out", str(tmp_path)]) == 0
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace["planner"]["terminal"] == "target"
    assert replay(trace)["updates"] == json.loads((tmp_path / "updates.json").read_text())
