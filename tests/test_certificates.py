"""Independent feasible controls, exact hand calculations and failure modes."""

import json
import math
import sys
from fractions import Fraction as F

import numpy as np
import pytest

from chunkservo import Limits, motion_requirements, verify_bound, verify_time_scale
from chunkservo.certificates import _scale_floor
from chunkservo.cli import main

NAMES = ("velocity", "acceleration", "jerk")


@pytest.mark.parametrize("extras", [[], ["--refine"], ["--bracket"]])
def test_strict_catches_conflict_even_if_factor_rounds_down_to_one(extras, tmp_path, capsys):
    source = tmp_path / "edge.csv"
    source.write_text("time,q\n0,0\n1,1\n")
    base = [
        "requirements",
        str(source),
        "--tolerance",
        ".25",
        "--strict",
        "--json",
        *extras,
        "--limits",
    ]
    assert main([*base, "0.49999999999999994", "1", "1"]) == 3
    witness = json.loads(capsys.readouterr().out)["time_scale"]
    assert witness["minimum"] == 1 and witness["strict_lower"] and witness["conflict"]
    assert main([*base, "0.5", "1", "1"]) == 0
    assert not json.loads(capsys.readouterr().out)["time_scale"]["conflict"]


def test_two_rows_have_a_closed_form_position_error_and_time_floor():
    # Without endpoint derivatives, a constant-velocity line attains both.
    q = [[0], [2]]
    caps = Limits(1, 1e3, 1e3)
    kwargs = dict(period=0.5, tolerance=0.125, limits=caps)
    for sub in (1, 2, 3, 4):
        r = motion_requirements(q, **kwargs, refine=True, substeps=sub)
        assert r["time_scale"]["minimum"] == pytest.approx(3.5)
        assert r["time_scale"]["minimum_duration"] == pytest.approx(1.75)
        assert r["tracking_error"][0]["minimum"] == pytest.approx(0.75)
        assert r["refined"]["velocity"][0]["minimum"] == pytest.approx(3.5)
        for w in (r["tracking_error"][0], r["refined"]["velocity"][0]):
            assert verify_time_scale(q, w, **kwargs) == w["time_scale"]
            assert verify_bound(q, w, **kwargs) == w["minimum"]


def test_seven_row_cancellation_can_be_checked_without_scipy(monkeypatch):
    # The three stencils yield [-1, 3, 0, -7, 6, 0, -1]. The position
    # uncertainty costs 18 epsilon, not (1+3+1)*8 epsilon.
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    q = [[0], [0], [0], [0], [1], [0], [0]]
    proof = dict(quantity="jerk", axis=0, substeps=1, terms=[[3, 0, 1], [3, 2, -3], [3, 3, -1]])
    proof.update(minimum=1e99, time_scale=3e55, rows=[500])
    r = verify_bound(q, proof, period=0.25, tolerance=0.125)
    expected = (F(6) - 18 * F(1, 8)) / (5 * F(1, 4) ** 3)
    assert F(r) <= expected < F(math.nextafter(r, math.inf))
    clocks = verify_time_scale(q, proof, period=0.25, tolerance=0.125, limits=Limits(1, 1, 4))
    assert F(clocks) ** 3 * 4 <= expected < F(math.nextafter(clocks, math.inf)) ** 3 * 4
    assert verify_bound(q, {**proof, "terms": []}, period=0.25) == 0
    with pytest.raises(ValueError, match="analysis"):
        motion_requirements(q, period=0.25, refine=True)


@pytest.mark.parametrize("power", [1, 2, 3])
def test_exact_root_rejects_upward_rounding_even_near_one(power):
    costs = [F(0)] * 3
    costs[power - 1] = F(1)
    for expected in (F(1, 10), F(1), F(1) + F(1, 2**51), F(123, 47), F(2) ** 600, F(2) ** -550):
        got = _scale_floor(expected**power, costs)
        assert F(got) <= expected < F(math.nextafter(got, math.inf))


def test_mixed_time_costs_with_irregular_spacing():
    # 2 dx_0 - d2x_0 at knots 0,1,3. The second derivative weights
    # are 2/3, -1, 1/3 and the first difference weights are -1, 1, 0.
    proof = dict(quantity="error", axis=0, substeps=1, terms=[[1, 0, 2], [2, 0, -1]])
    q = [[0], [5], [0]]
    options = dict(times=[0, 1, 3], limits=Limits(1, 2, 3), tolerance=0.125)
    # Center 15. Sum of absolute node coefficients 6. Budget 2 + 2.
    lower = verify_bound(q, proof, **options)
    assert F(lower) <= F(11, 6) < F(math.nextafter(lower, math.inf))
    scale = verify_time_scale(q, proof, **options)
    required = F(15) - 6 * F(1, 8)
    assert 2 * F(scale) + 2 * F(scale) ** 2 <= required
    up = F(math.nextafter(scale, math.inf))
    assert 2 * up + 2 * up**2 > required


def test_witness_validation_and_invalid_search_options():
    q = [[0], [1], [2]]
    valid = dict(quantity="velocity", axis=0, substeps=1, terms=[[1, 0, 1]])
    for problem in [
        None,
        [],
        {},
        dict(valid, axis=False),
        dict(valid, substeps=0),
        dict(valid, substeps=2),
        dict(valid, axis=1),
        dict(valid, quantity="other"),
        dict(valid, terms=[[1, 0]]),
        dict(valid, terms="bad"),
        dict(valid, terms=[[1, 2, 1]]),
        dict(valid, terms=[[1, -1, 1]]),
        dict(valid, terms=[[1, 0, math.inf]]),
        dict(valid, terms=[[1, 0, True]]),
        dict(valid, terms=[[2, 0, 1]]),
        dict(valid, terms=[[1.0, 0, 0]]),
    ]:
        with pytest.raises(ValueError):
            verify_bound(q, problem, period=1)
    with pytest.raises(ValueError):
        verify_bound(q, dict(valid, quantity="error"), period=1)
    for options in [
        dict(refine=1),
        dict(substeps=0),
        dict(substeps=True),
        dict(substeps=2),
        dict(limits=True),
        dict(limits=Limits(1, 2, 3, lower=0)),
        dict(limits=Limits(1, 2, [1, 2])),
    ]:
        with pytest.raises(ValueError):
            motion_requirements(q, period=1, **options)


def test_witness_and_scaling_at_irregular_times_never_reject_known_feasible_cubics():
    # Controls use exact dyadic knots and polynomial coefficients. The triangle
    # inequality bounds the derivatives over [0,1], independently of the solver.
    rng = np.random.default_rng(48771)
    tolerance = np.array([1 / 128, 1 / 64])
    for n in range(20):
        scale = (0.5, 0.875, 1.0, 2.0)[n % 4]
        t = np.r_[0, np.sort(rng.choice(np.arange(1, 64), size=8, replace=False)), 64] / 64
        a, b, c, d = rng.integers(-8, 9, (4, 2)) / 8
        x = t[:, None]
        q = ((a * x + b) * x + c) * x + d
        data = q + (rng.integers(-4, 5, q.shape) / 4) * tolerance
        caps = np.maximum(
            np.array([3 * abs(a) + 2 * abs(b) + abs(c), 6 * abs(a) + 2 * abs(b), 6 * abs(a)]),
            1 / 64,
        )
        limits = Limits(*caps)
        args = dict(times=t / scale, tolerance=tolerance, limits=limits)
        r = motion_requirements(data, **args, refine=True, substeps=n % 4 + 1)
        assert r["time_scale"]["minimum"] <= scale + 1e-12
        assert r["time_scale"]["minimum_duration"] <= 1 + 1e-12
        for k, name in enumerate(NAMES, 1):
            for axis, w in enumerate(r["refined"][name]):
                assert w["minimum"] <= caps[k - 1, axis] * scale**k + 1e-11
                assert w["minimum"] == verify_bound(data, w, **args)
                assert w["time_scale"] == verify_time_scale(data, w, **args)
        for i, w in enumerate(r["tracking_error"]):
            assert w["minimum"] == verify_bound(data, w, **args)
            assert w["time_scale"] == verify_time_scale(data, w, **args)
            if scale <= 1:
                assert w["minimum"] <= tolerance[i] + 1e-12
        # Any finite terms are admissible, including an arbitrary solver error.
        terms = []
        for k in (1, 2, 3):
            for j in range(0, (len(t) - 1) * 3 - k + 1, 3):
                terms.append([k, j, float(rng.standard_normal())])
        random = dict(quantity="error", axis=n % 2, substeps=3, terms=terms)
        assert verify_time_scale(data, random, **args) <= scale + 1e-12


def test_epoch_seconds_csv_matches_small_uniform_grid_and_reports_real_origin(tmp_path, capsys):
    p = tmp_path / "time.csv"
    p.write_text(
        "time,q\n1700000000.123456789,0\n1700000000.143456789,1\n"
        "1700000000.163456789,2\n1700000000.183456789,3\n"
    )
    assert (
        main(
            [
                "requirements",
                str(p),
                "--limits",
                "45",
                "20",
                "150",
                "--strict",
                "--refine",
                "--json",
            ]
        )
        == 3
    )
    r = json.loads(capsys.readouterr().out)
    assert r["time_origin"] == "1700000000.123456789"
    assert r["period"] == 0.02
    assert r["jerk"][0]["minimum"] == 0
    assert r["refined"]["jerk"][0]["minimum"] == 0
    assert r["time_scale"]["minimum"] == pytest.approx(50 / 45)
    assert main(["requirements", str(p), "--limits", "55", "20", "150", "--strict"]) == 0
    assert "Uniform time factor" in capsys.readouterr().out
    assert main(["requirements", str(p), "--strict"]) == 2
    for bad in ("time,q\n1e99999999,0\n2,1\n", "time,q\n0,0\n0,1\n", "time,q\n1,0\ninf,1\n"):
        p.write_text(bad)
        assert main(["requirements", str(p)]) == 2
