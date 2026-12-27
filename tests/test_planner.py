from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numpy.testing import assert_allclose

import chunkservo._fit as fit
from chunkservo import Limits, Planner

BOUNDS = Limits(1.7, 9.0, 120.0, lower=-1.0, upper=1.0)
Y = np.column_stack((np.linspace(0.1, 0.7, 15), np.linspace(-0.1, -0.5, 15)))


def make(**options):
    return Planner([0.0, 0.0], BOUNDS, **options)


def send(p, t=0.0, delay=0.08, **kw):
    return p.submit(Y, observed_at=t, now=t + delay, period=0.05, **kw)


def test_initial_snapshot_and_bounds_are_frozen():
    q0 = np.array([0.5, -0.8])
    cap = np.array([1.2, 0.75])
    p = Planner(q0, Limits(cap, 10, 130))
    q0[:] = 100
    cap[:] = 0
    old = p.plan
    assert old.sample(20).holding
    assert_allclose(old.sample(0.01).q, [0.5, -0.8])
    assert_allclose(old.positions([0.1, 1.0])[1], [0.5, -0.8])
    assert_allclose(old.envelope().jerk, 0.0)
    with pytest.raises(ValueError):
        old.controls.setflags(write=True)
    assert send(p).accepted
    assert old.sample(1.0).holding
    assert np.all(p.plan.envelope().velocity <= [1.2, 0.75])


def test_terminal_hold_and_skip():
    p = make()
    result = send(p)
    assert result.accepted and result.splice == 0.1
    assert result.skipped == 2
    assert result.used == 11
    assert result.rest_at == 0.6
    at_end = p.sample(result.rest_at)
    assert at_end.holding and not p.sample(0.599999).holding
    for x in (at_end.v, at_end.a, at_end.jerk):
        assert_allclose(x, 0.0, atol=0.0)
    assert_allclose(at_end.q, p.sample(10000).q, atol=0.0)
    assert_allclose(
        result.peak_error, abs(p.plan.positions(np.arange(2, 13) * 0.05) - Y[2:13]).max(axis=0)
    )


def test_expired_prefix_and_unavailable_suffix_cannot_move_reference():
    p1, p2 = make(), make()
    y = Y.copy()
    y[:2] = 1e7
    y[13:] = -1e7
    u1 = send(p1)
    u2 = p2.submit(y, observed_at=0.0, now=0.08, period=0.05)
    assert u1.accepted and u2.accepted
    assert_allclose(p1.plan.controls, p2.plan.controls, atol=0.0)


def test_asymmetric_bounds_and_bad_axis_rejects_whole_chunk():
    p = Planner([0.0, 0.0], Limits([1.0, 0.7], [9.0, 15.0], [30.0, 70.0], [-0.2, -0.3], [0.2, 0.6]))
    assert send(p).accepted
    e = p.plan.envelope()
    assert np.all(e.lower >= [-0.2, -0.3])
    assert np.all(e.upper <= [0.2, 0.6])
    assert np.all(e.velocity <= [1.0, 0.7])
    assert np.all(e.acceleration <= [9.0, 15.0])
    assert np.all(e.jerk <= [30.0, 70.0])
    strict = make(max_error=[0.2, 0.001])
    old = strict.plan
    ticket = send(strict)
    assert not ticket.accepted and ticket.reason == "tracking_error"
    assert ticket.peak_error[1] > 0.001 and strict.plan is old


def test_three_intervals_is_a_valid_rest_to_rest_curve():
    p = make(horizon=0.075)
    u = send(p, delay=0)
    assert u.accepted and u.rest_at == 0.075
    assert len(p.plan.controls) == 6
    assert p.sample(0.04).q[0] > 0.0
    assert p.sample(0.075).holding


def test_replan_after_long_hold_restarts_without_allocating_the_gap():
    p = make()
    send(p)
    q = p.sample(2.0).q
    u = send(p, 50000.0)
    assert u.accepted
    assert len(p.plan.controls) < 40
    assert_allclose(p.sample(u.splice).q, q, atol=1e-12)
    assert_allclose(p.sample(u.splice).v, 0.0)
    assert_allclose(p.sample(u.splice).a, 0.0)


def test_reject_at_splice_age_even_if_valid_at_receipt():
    p = make(max_age=0.09)
    old = p.plan
    u = send(p)
    assert not u.accepted and u.reason == "stale"
    assert old is p.plan


def test_request_by_reserves_time():
    p = make()
    send(p)
    assert p.request_by(latency=0.1, lead=0.02, overlap=0.12) == pytest.approx(0.335)
    with pytest.raises(ValueError):
        p.request_by(latency=0.23)
    with pytest.raises(ValueError):
        p.request_by(latency=0.1, lead=-0.3)


def test_actual_packet_times_and_consistent_clock_translation():
    ref = make()
    offset = make(start_time=1000.0)
    for p, epoch in ((ref, 0.0), (offset, 1000.0)):
        u = p.submit(
            Y[:5],
            observed_at=epoch,
            now=epoch + 0.011,
            times=np.array([0.0, 0.16, 0.25, 0.39, 0.63]) + epoch,
        )
        assert u.accepted
        assert u.skipped == 1 and u.used == 3
    assert_allclose(ref.plan.controls, offset.plan.controls, atol=2e-11)


def test_first_waypoint_override():
    a, b = make(), make()
    a.submit(Y, observed_at=0.0, now=0.13, first_at=0.16, period=0.05)
    b.submit(Y, observed_at=0.0, now=0.13, times=0.16 + np.arange(len(Y)) * 0.05)
    assert_allclose(a.plan.controls, b.plan.controls)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        (dict(now=0.11, times=[0.01, 0.03]), "expired"),
        (dict(now=0.01, times=[0.05, 0.07]), "short_horizon"),
        (dict(now=0.01, times=[0.0, 0.8]), "no_waypoints"),
        (dict(now=0.36, times=[0.4, 0.5]), "stale"),
    ],
)
def test_no_usable_time_domain(kwargs, reason):
    p = make()
    old = p.plan
    step = p.submit(Y[:2], observed_at=0.0, **kwargs)
    assert not step.accepted and step.reason == reason
    assert p.plan is old


def test_ordering_and_clock_reversal_leave_old_plan_active():
    p = make()
    assert send(p, 0.2).accepted
    old = p.plan
    assert send(p, 0.12, delay=0.19).reason == "out_of_order"
    assert send(p, 0.2, delay=0.12).reason == "out_of_order"
    assert send(p, 0.21, delay=0.01).reason == "time_reversal"
    assert p.plan is old


def test_commit_at_splice_and_supersession():
    p = make()
    prepared = p.prepare(Y, observed_at=0.1, now=0.12, period=0.05, lead=0.033)
    with pytest.raises(ValueError):
        prepared.preview.controls[0, 0] = 100.0
    assert p.commit(prepared, now=0.10).reason == "time_reversal"
    assert p.commit(prepared, now=prepared.splice).accepted
    assert p.commit(prepared, now=0.20).reason == "superseded"
    assert make().commit(prepared, now=0.2).reason == "superseded"


def test_late_solution_does_not_retime_old_trajectory():
    p = make()
    send(p)
    old = p.plan
    candidate = p.prepare(-Y, observed_at=0.2, now=0.24, lead=0.01, period=0.05)
    assert candidate.preview is not None
    assert p.commit(candidate, now=candidate.splice + 1e-9).reason == "late_commit"
    assert old is p.plan
    assert p.sample(old.rest_at).holding


def test_competing_workers_commit_exactly_one_plan():
    p = make()
    with ThreadPoolExecutor(8) as pool:
        work = list(
            pool.map(
                lambda i: p.prepare(Y * i, observed_at=0.0, now=0.01, period=0.05, lead=0.02),
                range(1, 9),
            )
        )
        updates = list(pool.map(lambda c: p.commit(c, now=0.014), work))
    assert sum(u.accepted for u in updates) == 1
    assert sum(u.reason == "superseded" for u in updates) == 7
    assert p.plan is work[next(i for i, u in enumerate(updates) if u.accepted)].preview


def test_failure_on_one_axis_has_no_side_effects(monkeypatch):
    p = make()
    send(p)
    old = p.plan
    original = fit.daqp.solve
    count = 0

    def fail(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            return None, None, -1, None
        return original(*args, **kwargs)

    monkeypatch.setattr(fit.daqp, "solve", fail)
    assert send(p, 0.25).reason == "solve_failed"
    assert count == 2 and p.plan is old


def test_independent_envelope_check_catches_bad_solver_result(monkeypatch):
    p = make()
    old = p.plan
    monkeypatch.setattr(
        fit.daqp, "solve", lambda h, *args, **kwargs: (np.arange(len(h)) * 500.0, 0, 1, None)
    )
    assert send(p).reason == "envelope_failed"
    assert old is p.plan


def test_large_numeric_scale_never_commits_unknown_output():
    p = make()
    old = p.plan
    u = p.submit(np.full_like(Y, 1e250), observed_at=0.0, now=0.1, period=0.05)
    assert not u.accepted and p.plan is old


@pytest.mark.parametrize(
    "limits",
    [
        Limits(True, 1, 2),
        Limits([1, True], 1, 2),
        Limits(1, 0, 2),
        Limits(1, 2, -1),
        Limits([1], 2, 3),
        Limits(1, 2, np.inf),
        Limits(1, 2, 3, -1, -1),
        Limits(1, 2, 3, lower=[-1, 0.05]),
        Limits(1, 2, 3, upper=np.nan),
    ],
)
def test_bad_limits(limits):
    with pytest.raises(ValueError):
        Planner([0.0, 0.0], limits)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(smoothness=np.inf),
        dict(smoothness=-0.1),
        dict(max_age=-0.5),
        dict(max_error=0.0),
        dict(max_error=[1, 2, 3]),
        dict(knot_dt=0.0),
        dict(knot_dt=0.0001),
        dict(horizon=0.05),
        dict(start_time=1e200),
    ],
)
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


@pytest.mark.parametrize("q0", [[], [1.5], [[0.0]], ["0.1", 0.0], [False, 0.7], [0.0, np.nan]])
def test_bad_initial(q0):
    with pytest.raises(ValueError):
        Planner(q0, BOUNDS)


@pytest.mark.parametrize(
    "q",
    [
        Y[:, 0],
        Y[:0],
        Y[:, :1],
        [[True, 0.5]],
        [[1.0, np.nan]],
        [[1.0, 2j]],
        [[0.0, 10**500]],
        np.ones_like(Y, dtype=bool),
    ],
)
def test_bad_rows(q):
    p = make()
    old = p.plan
    with pytest.raises(ValueError):
        p.submit(q, observed_at=0.0, now=0.0, period=0.05)
    assert p.plan is old


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(period=0.0),
        dict(times=[0.2, 0.1]),
        dict(times=[0.2, 0.2]),
        dict(times=[0.2, 0.3], period=0.1),
        dict(times=[0.2, 0.3], first_at=0.1),
        dict(times=[0.2, 0.3], lead=-0.03),
        dict(times=[-0.1, 0.3]),
        dict(times=[0.1]),
        dict(period=0.1, first_at=-0.001),
    ],
)
def test_bad_timing(kwargs):
    with pytest.raises(ValueError):
        make().submit(Y[:2], observed_at=0.0, now=0.01, **kwargs)


def test_outside_api_clock():
    p = make()
    with pytest.raises(ValueError):
        p.submit(Y, observed_at=1.0, now=0.9, period=0.1)
    for t in (-1.0, np.nan, np.inf, None, True):
        with pytest.raises(ValueError):
            p.sample(t)
    with pytest.raises(ValueError):
        p.plan.positions([-1.0, 0.1])


def test_decimal_age_boundary_avoids_losing_one_knot_to_float_roundoff():
    p = Planner([0.0], Limits(2.0, 9.0, 100.0), knot_dt=0.025, horizon=0.5, max_age=0.1)
    for step in range(250):
        u = p.submit(
            np.zeros((25, 1)), observed_at=step * 0.025, now=(step + 4) * 0.025, period=0.025
        )
        assert u.accepted, (step, u)
        assert (u.skipped, u.used) == (4, 17)
        assert abs(u.splice - (step + 4) * 0.025) < 1e-12
    v = p.submit(np.zeros((25, 1)), observed_at=7.0, now=7.1 + 1e-10, period=0.025)
    assert not v.accepted and v.reason == "stale"
