import json

import numpy as np
import pytest

from chunkservo import Timeline
from chunkservo.cli import main
from chunkservo.replay import demo, replay


def test_first_commit_cannot_rewrite_prior_hold():
    trace = {
        "q0": [0],
        "limits": {"velocity": 2, "acceleration": 12, "jerk": 160},
        "planner": {"knot_dt": 0.02, "terminal": "target"},
        "chunks": [
            {
                "positions": [[0.1]] * 31,
                "observed_at": 0,
                "now": 0.061,
                "period": 0.02,
                "lead": 0.02,
            }
        ],
    }
    clock = Timeline(trace)
    before = clock.at(0.0605)
    assert before["holding"] and before["phase"] == "initial_hold"
    assert before["packet"] is None and before["last_decision"] is None
    assert before["raw"] is None
    during = clock.at(0.061)
    assert during["phase"] == "prefix" and during["packet"] == 0
    assert during["q"] == [0] and during["raw"] == [0.1]
    assert clock.at(0.1)["phase"] == "tracking"
    assert clock.at(clock.rest_at)["phase"] == "hold"
    assert clock.at(10)["v"] == [0]
    trace["chunks"][0]["positions"][0][0] = 2
    assert clock.at(0.061) == during


def test_active_plan_and_latest_decision_are_separate():
    clock = Timeline(demo())
    packet = next(u for u in clock.updates if u["reason"] == "late_commit")
    sample = clock.at(packet["ready_at"])
    assert sample["last_decision"]["packet"] == packet["packet"]
    assert sample["last_decision"]["reason"] == "late_commit"
    assert sample["packet"] != packet["packet"]
    assert sample["packet"] == clock.at(np.nextafter(packet["ready_at"], -np.inf))["packet"]


def test_inter_tick_jerk_and_analytic_extrema():
    obj = {
        "q0": [0],
        "hz": 125,
        "limits": {"velocity": 2, "acceleration": 12, "jerk": 160},
        "planner": {"knot_dt": 0.001, "horizon": 0.007, "terminal": "target"},
        "chunks": [
            {
                "observed_at": 0.001,
                "now": 0.001,
                "period": 0.001,
                "positions": [[0], [0], [0], [0.001], [0.001], [0], [0], [0]],
            }
        ],
    }
    out = replay(obj)["summary"]
    assert out["peak_jerk_fraction"] == 0
    exact = out["continuous"]
    assert exact["peak_jerk_fraction"] == pytest.approx(0.99999, abs=1e-6)
    table = Timeline(obj)
    times = table.window(0, 0.008, 0.000001)
    for name, k, limit in [("velocity", "v", 2), ("acceleration", "a", 12), ("jerk", "jerk", 160)]:
        assert exact[f"peak_{name}_fraction"] == pytest.approx(
            max(abs(s[k][0]) for s in times) / limit, rel=2e-5
        )


def test_browser_polynomials_match_history_and_tick_samples():
    config = demo()
    out = replay(config)
    timeline = Timeline(config)
    for i, t in enumerate(out["time"]):
        s = timeline.at(t)
        for k in ("raw", "q", "v", "a", "jerk"):
            assert out[k][i] == (s[k] if s[k] is not None else s["q"])
    parts = out["segments"]
    for p, n in zip(parts, parts[1:], strict=False):
        assert p["time"] < n["time"]
        t = (p["time"] + n["time"]) / 2
        s = timeline.at(t)
        dt = t - p["time"]
        q, v, a, j = (np.asarray(p[k]) for k in ("q", "v", "a", "jerk"))
        assert s["packet"] == p["packet"]
        np.testing.assert_allclose(q + dt * (v + dt * (a / 2 + dt * j / 6)), s["q"], atol=1e-12)
        np.testing.assert_allclose(j, s["jerk"], atol=1e-9)
    for name in ("velocity", "acceleration", "jerk"):
        key = f"peak_{name}_fraction"
        assert out["summary"]["continuous"][key] + 1e-9 >= out["summary"][key]


def test_equal_ready_order_and_custom_clock():
    trace = demo()
    trace["chunks"] = trace["chunks"][:2]
    trace["chunks"][0]["ready_at"] = trace["chunks"][1]["ready_at"]
    t = trace["chunks"][1]["ready_at"]
    clock = Timeline(trace)
    assert clock.at(t)["last_decision"]["packet"] == 1
    assert clock.at(t - 1e-5)["last_decision"] is None
    with pytest.raises(ValueError):
        clock.at(-0.1)
    with pytest.raises(ValueError):
        clock.at(float("nan"))


def test_query_cli_is_json_only(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "--at", ".0605", "--at", "0.0001"]) == 0
    samples = json.loads(capsys.readouterr().out)["samples"]
    assert [s["time"] for s in samples] == [0.0605, 0.0001]
    assert main(["demo", "--from", "0.1", "--to", "0.3", "--step", "0.1", "--strict"]) == 3
    assert [s["time"] for s in json.loads(capsys.readouterr().out)["samples"]] == [0.1, 0.2, 0.3]
    for args in [
        ["--step", "1"],
        ["--at", "nan"],
        ["--at", "-1"],
        ["--at", "0", "--out", "test"],
        ["--from", "0", "--to", "20", "--step", "1e-10"],
    ]:
        assert main(["demo", *args]) == 2
    assert not list(tmp_path.iterdir())
