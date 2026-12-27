"""Upper certificates compared with an independent spline implementation."""

import json
import sys

import numpy as np
import pytest
from scipy.interpolate import BSpline

from chunkservo import Limits, checked_spline, motion_requirements, verify_curve, verify_time_scale
from chunkservo.cli import main


def _confirm(t, q, opts, output):
    curve = output["curve"]
    verified = verify_curve(q, curve, **opts)
    for k, v in verified.items():
        assert v == curve[k]
    assert output["time_scale"]["minimum"] <= curve["time_scale"]
    assert output["time_scale"]["minimum_duration"] <= curve["duration"]
    scale = curve["time_scale"]
    knots = np.r_[
        t[0] + np.arange(-3, 0) * (t[1] - t[0]), t, t[-1] + np.arange(1, 4) * (t[-1] - t[-2])
    ]
    model = BSpline(knots, np.array(curve["controls"]), 3, extrapolate=False)
    replay = checked_spline(q, dict(curve, time_scale=0.01, duration=0.02), **opts)
    clock = replay.t[3:-3]
    assert clock[0] == 0 and clock[-1] == curve["duration"]
    assert np.isnan(replay([-0.1, clock[-1] + 0.1])).all()
    np.testing.assert_allclose(replay(clock), model(t), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(curve["error"], abs(model(t) - q).max(axis=0), atol=2e-12)
    assert np.all(np.array(curve["error"]) <= opts["tolerance"])
    # Check all knots and 16 samples inside each span. For acceleration
    # and jerk also recover the exact extrema from the endpoint limits.
    points = np.linspace(t[:-1], t[1:], 17, endpoint=False).reshape(-1)
    points = np.r_[points, t[-1]]
    for k in range(1, 4):
        actual = np.max(abs(model(points, k)), axis=0) / scale**k
        bound = np.array(curve["peaks"])[:, k - 1]
        assert np.all(actual <= bound + 2e-8 * (1 + bound))
        assert np.all(bound <= np.array(output["caps"])[:, k - 1])
        if k > 1:
            np.testing.assert_allclose(actual, bound, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize("irregular", [False, True])
def test_rational_curve_bounds_independent_scipy(irregular):
    rng = np.random.default_rng(1771)
    for n in [2, 3, 4, 7, 16, 39]:
        for _ in range(3):
            if irregular:
                t = np.cumsum(rng.uniform(0.012, 0.072, n)) - 0.5
                grid = dict(times=t)
            else:
                t = 0.02 * np.arange(n)
                grid = dict(period=0.02)
            q = rng.normal(0, 0.08, (n, 2))
            opts = dict(**grid, tolerance=[0.004, 0.01], limits=Limits([2, 1], 12, [160, 250]))
            r = motion_requirements(q, **opts, bracket=True, substeps=2)
            _confirm(t, q, opts, json.loads(json.dumps(r, allow_nan=False)))


def test_certified_constant_and_no_dependency_on_claimed_peaks(monkeypatch):
    q = [[1.0], [1.5], [1.25]]
    opts = dict(period=0.125, tolerance=0.25, limits=Limits(1, 2, 3))
    result = motion_requirements(q, **opts, bracket=True)
    curve = result["curve"]
    assert curve["fit"] == ["constant"]
    assert curve["peaks"] == [[0, 0, 0]]
    assert curve["error"] == [0.25]
    assert curve["time_scale"] == 1
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    claim = dict(curve, duration=0.1, peaks=[[0.6, 0.3, 0.2]], error=[0.01])
    verified = verify_curve(q, claim, **opts)
    assert verified == dict(time_scale=1, duration=0.25, peaks=[[0, 0, 0]], error=[0.25])
    broken = json.loads(json.dumps(curve))
    broken["controls"][1][0] += 1e-12
    with pytest.raises(ValueError, match="tolerance"):
        verify_curve(q, broken, **opts)
    for invalid in [
        None,
        {},
        dict(curve, kind="other"),
        dict(curve, controls=[[1], [1]]),
        dict(curve, controls=[[np.inf]] * 5),
    ]:
        with pytest.raises(ValueError):
            verify_curve(q, invalid, **opts)


def test_cubic_fallback_when_optimization_reports_failure(monkeypatch):
    # Affect only the upper-bound search. Infeasibility is never inferred
    # from a failed numerical optimization.
    from chunkservo import construct
    from chunkservo.construct import _fit_curve

    monkeypatch.setattr(construct, "_linear_fit", lambda *a, **kw: None)
    q = np.array([[0.0], [0.0], [0.1], [0.01]])
    t = np.array([0.0, 0.02, 0.07, 0.09])
    cap = Limits(1, 10, 100)
    curve = _fit_curve(q, t, None, np.array([0.001]), cap, 0.0)
    assert curve["fit"] == ["natural"]
    opts = dict(times=t, tolerance=0.001, limits=cap)
    assert verify_curve(q, curve, **opts)["time_scale"] == curve["time_scale"]
    assert curve["time_scale"] > 1


def test_bracket_requires_limits_and_positive_allowance():
    for kw in [
        dict(bracket=True),
        dict(bracket=1, limits=Limits(1, 2, 3)),
        dict(bracket=True, limits=Limits(1, 2, 3), tolerance=0),
    ]:
        with pytest.raises(ValueError):
            motion_requirements([[0], [1]], period=1, **kw)


def test_reject_duration_rounded_to_infinity_and_handle_large_integer_weights():
    constant = dict(kind="cubic_bspline", controls=[[0]] * 4)
    with pytest.raises(ValueError, match="range"):
        verify_curve(
            [[0], [0]],
            constant,
            times=[-1, sys.float_info.max],
            tolerance=0,
            limits=Limits(1, 1, 1),
        )
    witness = dict(axis=0, quantity="velocity", terms=[[1, 0, 10**400]], substeps=1)
    assert verify_time_scale([[0], [2]], witness, period=0.5, limits=Limits(1, 1, 1)) == 4


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("n", [2, 3, 12])
def test_disjoint_bands_with_a_tiny_gap(sign, n):
    q = np.linspace(0, sign * 0.02000001, n)[:, None]
    r = motion_requirements(q, period=0.02, limits=Limits(1, 1, 1), tolerance=0.01, bracket=True)
    c = r["curve"]
    assert c["fit"] == ["affine"]
    assert c["time_scale"] == pytest.approx(5e-7 / (n - 1), abs=2e-15)
    assert c["peaks"][0][1:] == [0, 0]
    assert r["time_scale"]["minimum"] <= c["time_scale"]


def test_end_seconds_are_valid_and_tiny_time_does_not_overflow_scale():
    q = [[0.0], [1.0]]
    curve = dict(kind="cubic_bspline", controls=[[-1.0], [0.0], [1.0], [2.0]])
    opts = dict(period=0.02, tolerance=0, limits=Limits(2, 1, 1))
    result = verify_curve(q, curve, **opts)
    assert result["duration"] == np.nextafter(0.5, np.inf)
    replay = checked_spline(q, curve, **opts)
    assert replay(result["duration"])[0] == pytest.approx(1)
    witness = dict(axis=0, quantity="velocity", terms=[[1, 0, 1]], substeps=1)
    assert verify_time_scale(
        q, witness, period=1e-310, limits=Limits(1e300, 1, 1)
    ) == pytest.approx(1e10)


def test_csv_creates_a_private_report_without_overwriting(tmp_path, capsys):
    source = tmp_path / "actions.csv"
    source.write_text("time,</script><b>q\n0,0\n0.02,0\n0.04,0\n0.06,.1\n")
    dest = tmp_path / "index.html"
    base = ["requirements", str(source), "--report", str(dest)]
    args = base + [
        "--limits",
        "2",
        "12",
        "160",
        "--tolerance",
        ".01",
        "--bracket",
        "--json",
        "--strict",
    ]
    assert main(args) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["curve"]["time_scale"] >= report["time_scale"]["minimum"]
    html = dest.read_text()
    assert str(tmp_path) not in html and "<!--PAYLOAD-->" not in html
    assert "</script><b>" not in html and "default-src 'none'" in html
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert data["report"] == report
    assert main(base) == 2
    assert dest.read_text() == html
    assert main(["requirements", str(source), "--bracket"]) == 2
    assert main(["requirements", str(source), "--report", str(source)]) == 2
    assert source.read_text().startswith("time,")
