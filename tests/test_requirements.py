import json
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from chunkservo import motion_requirements
from chunkservo.cli import main


def test_act_step_and_tolerance():
    q = [[0, 2], [0, 2], [0, 2], [0.1, 2]]
    exact = motion_requirements(q, period=0.02)
    loose = motion_requirements(q, period=0.02, tolerance=[0.01, 0.1])
    for k, name in enumerate(("velocity", "acceleration", "jerk"), start=1):
        row = exact[name][0]
        assert row["minimum"] == pytest.approx(0.1 / 0.02**k)
        assert row["first_row"] == 3 - k and row["last_row"] == 3
        assert exact[name][1]["minimum"] == 0
        assert loose[name][0]["minimum"] == pytest.approx((0.1 - 2**k * 0.01) / 0.02**k)
    assert motion_requirements(q, period=0.02, tolerance=0.05)["velocity"][0]["minimum"] == 0


def test_irregular_timestamps_with_independent_exact_rational_weights():
    rng = np.random.default_rng(14)
    for _ in range(25):
        t = np.cumsum(rng.uniform(0.001, 0.2, size=12)) - 0.5
        q = rng.normal(0, 0.03, size=(len(t), 1))
        tol = float(rng.uniform(0, 0.015))
        result = motion_requirements(q, times=t, tolerance=tol)
        for k, name in enumerate(("velocity", "acceleration", "jerk"), 1):
            exact = {}
            for stride in (1, 2, 3, 4, 5, 8, 11):
                for start in range(len(t) - k * stride):
                    ii = range(start, start + k * stride + 1, stride)
                    knots = list(map(Fraction, t[list(ii)]))
                    weights = [
                        math.factorial(k) / math.prod(a - b for b in knots if b != a) for a in knots
                    ]
                    center = sum(
                        w * Fraction(value)
                        for w, value in zip(weights, q[list(ii), 0], strict=True)
                    )
                    radius = sum(abs(w) * Fraction(tol) for w in weights)
                    exact[start, stride] = max(Fraction(0), abs(center) - radius)
            witness = result[name][0]
            assert Fraction(witness["minimum"]) <= exact[witness["first_row"], witness["stride"]]
            assert witness["minimum"] == pytest.approx(float(max(exact.values())), rel=1e-11)


def test_no_false_alarm_on_feasible_piecewise_cubics_with_position_noise():
    rng = np.random.default_rng(1201)
    x = np.array([0, 0.14, 0.17, 0.59, 0.77, 1.0])
    t = np.sort(rng.uniform(0, 1, size=60))
    for _ in range(15):
        spline = CubicSpline(x, rng.uniform(-1, 1, len(x)))
        samples = spline(t) + rng.uniform(-0.005, 0.005, len(t))
        result = motion_requirements(samples[:, None], times=t, tolerance=0.005)
        for k, name in enumerate(("velocity", "acceleration", "jerk"), 1):
            candidates = x
            if k == 1:
                roots = spline.derivative(2).roots(extrapolate=False)
                candidates = np.append(candidates, roots[np.isfinite(roots)])
            peak = abs(spline(candidates, k)).max()
            assert result[name][0]["minimum"] <= peak + 1e-9


def test_too_few_rows_are_unknown_and_zero_floor_is_inconclusive():
    req = motion_requirements([[0], [1]], times=[-2, -1])
    assert req["acceleration"] is None and req["jerk"] is None
    # Each adjacent pair can be held fixed, but rows 0 and 2 are separated.
    req = motion_requirements([[0], [1], [2]], period=1, tolerance=0.5)
    assert req["velocity"][0]["minimum"] == pytest.approx(0.5)
    assert req["velocity"][0]["stride"] == 2
    # Not exhaustive. Only the unsampled stride 5 detects this displacement.
    req = motion_requirements([[0], [1], [1], [1], [1], [1.5], [1]], period=1, tolerance=0.5)
    assert req["velocity"][0]["minimum"] == 0
    full = motion_requirements(
        [[0], [1], [1], [1], [1], [1.5], [1]], period=1, tolerance=0.5, all_strides=True
    )
    assert full["velocity"][0]["minimum"] == pytest.approx(0.1)
    assert full["velocity"][0]["stride"] == 5


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {},
        {"period": 0},
        {"times": [1, 1]},
        {"times": [2, 1]},
        {"period": True},
        {"period": 1, "all_strides": "yes"},
        {"times": [1]},
        {"times": [0, float("nan")]},
        {"period": 1, "times": [0, 1]},
        {"period": 1, "tolerance": -1},
        {"period": 1, "tolerance": [0, 0.1]},
        {"times": [0, 5e-324]},
    ],
)
def test_invalid_constraints(request_kwargs):
    with pytest.raises(ValueError):
        motion_requirements([[0], [1]], **request_kwargs)


@pytest.mark.parametrize(
    "positions", [[[0]], [], [0, 1], [[], []], [[False], [0]], [[0], [np.inf]]]
)
def test_invalid_actions(positions):
    with pytest.raises(ValueError):
        motion_requirements(positions, period=0.1)


def test_csv(tmp_path, capsys):
    csv = tmp_path / "targets.csv"
    csv.write_text("time,left,right\n0,0,0\n0.02,0.1,0\n")
    assert main(["requirements", str(csv), "--tolerance", ".01"]) == 0
    assert "Lower bound" in capsys.readouterr().out
    assert main(["requirements", str(csv), "--tolerance", ".01", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["axes"] == ["left", "right"]
    assert result["velocity"][0]["minimum"] == pytest.approx(4)
    for bad in [
        "",
        "time,x\n1,1\n",
        "time,x,x\n",
        "t,a\n",
        "time,x\n1,3,0\n",
        "time,x\n1,nan\n2,0\n",
        'time,x\n2,"oops',
    ]:
        csv.write_text(bad)
        assert main(["requirements", str(csv)]) == 2
        assert capsys.readouterr().out == ""
