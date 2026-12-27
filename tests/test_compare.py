import json
from copy import deepcopy

import numpy as np
import pytest

from chunkservo import DelayComparison, Timeline
from chunkservo.cli import main
from chunkservo.replay import demo


def packet(observed=0, now=0, **kw):
    return dict(observed_at=observed, now=now, positions=[[0.1]] * 31, period=0.02, **kw)


def trace(*chunks):
    return dict(
        q0=[0.0],
        limits=dict(velocity=2, acceleration=12, jerk=160),
        planner=dict(knot_dt=0.02, max_age=0.5),
        chunks=list(chunks),
    )


def test_recorded_and_shifted_keep_predictions_and_raw_timestamps():
    obj = demo()
    snapshot = deepcopy(obj)
    d = DelayComparison(obj, arrival_ms=100)
    assert obj == snapshot
    for a, b in zip(obj["chunks"], d.shifted_trace["chunks"], strict=True):
        assert b["now"] == pytest.approx(a["now"] + 0.1)
        assert b["ready_at"] == pytest.approx(a["ready_at"] + 0.1)
        for key in ("observed_at", "period", "lead", "positions"):
            assert a[key] == b[key]
    assert d.summary["new_rejections"] == [2, 5, 9, 12]
    assert d.summary["new_acceptances"] == []
    assert d.summary["recorded"]["internal_gaps"] == [[1.45, 1.775]]
    assert d.summary["lost_coverage"]["intervals"] == [[0.075, 0.175], [1.25, 1.45], [1.775, 1.875]]
    assert d.summary["lost_coverage"]["seconds"] == pytest.approx(0.4)
    assert d.summary["gained_coverage"]["seconds"] == 0
    assert d.summary["shifted"]["with_rows"] == 14
    assert d.at(1.3)["recorded"]["coverage_packet"] == 5
    assert d.at(1.3)["shifted"]["coverage_packet"] is None
    assert d.at(1.3)["shifted"]["packet"] == 4
    assert d.at(1.3)["shifted"]["last_decision"]["reason"] == "late_commit"
    assert d.at(1.25)["shifted"]["coverage_packet"] is None
    assert d.at(1.875)["shifted"]["coverage_packet"] == 8
    obj["chunks"][0]["positions"][0][0] = 42
    assert d.shifted_trace["chunks"][0]["positions"] == snapshot["chunks"][0]["positions"]


def test_same_ready_time_can_make_different_decisions():
    log = trace(packet(now=0.01, ready_at=0.015, lead=0.01))
    a = DelayComparison(log, arrival_ms=10)
    b = DelayComparison(log, publish_ms=10)
    assert a.decisions[0]["shifted"]["ready_at"] == b.decisions[0]["shifted"]["ready_at"] == 0.025
    assert a.decisions[0]["shifted"]["reason"] == "accepted"
    assert b.decisions[0]["shifted"]["reason"] == "late_commit"
    assert b.decisions[0]["shifted"]["handoff"] is None
    assert a.summary["lost_coverage"]["seconds"] == pytest.approx(0.02)
    assert b.summary["lost_coverage"]["seconds"] == pytest.approx(0.58)


def test_a_packet_can_change_a_different_packets_admission():
    # Moving only the second packet's publication ahead of the first's
    # invalidates an already prepared plan. IDs stay in original file order.
    log = trace(
        packet(0.0, 0.1, lead=0.15, ready_at=0.20), packet(0.05, 0.12, lead=0.15, ready_at=0.21)
    )
    d = DelayComparison(log, publish_ms=-30, packets=[1])
    assert d.summary["new_rejections"] == [0] and d.summary["new_acceptances"] == [1]
    assert d.decisions[0]["shifted"]["reason"] == "superseded"
    assert d.shifted_trace["chunks"][0] == log["chunks"][0]
    assert d.at(0.19)["shifted"]["last_decision"]["packet"] == 1
    assert d.at(0.19)["recorded"]["last_decision"] is None


def test_decimal_tie_and_shared_row_objects():
    row = packet(0.0, 0.1)
    d = DelayComparison(trace(row, row), packets=[0], arrival_ms=200)
    assert d.shifted_trace["chunks"][0]["ready_at"] == 0.3
    assert d.shifted_trace["chunks"][1]["now"] == 0.1
    d = DelayComparison(trace(row, packet(0.05, 0.3)), packets=[0], arrival_ms=200)
    assert d.at(0.3)["shifted"]["last_decision"]["packet"] == 1
    assert d.at(0.3)["shifted"]["coverage_packet"] == 1


def test_copied_prefix_can_expire_before_new_splice():
    d = DelayComparison(trace(packet(), packet(0.4, 0.55, lead=0.16)))
    x = d.at(0.56)["recorded"]
    assert x["phase"] == "prefix" and x["packet"] == 1 and x["coverage_packet"] == 0
    x = d.at(0.61)["recorded"]
    assert x["phase"] == "prefix" and x["coverage_packet"] is None
    assert d.summary["recorded"]["internal_gaps"] == [[0.6, 0.72]]
    assert d.at(0.72)["recorded"]["coverage_packet"] == 1


def test_later_publication_can_overwrite_future_splice_and_restore_older_coverage():
    d = DelayComparison(
        trace(packet(), packet(0.10, 0.10, lead=0.25), packet(0.12, 0.12, lead=0.04))
    )
    assert d.decisions[1]["recorded"]["accepted"]
    assert d.decisions[1]["recorded"]["handoff"] is None
    assert d.at(0.14)["recorded"]["coverage_packet"] == 0
    assert d.at(0.16)["recorded"]["coverage_packet"] == 2
    assert d.at(0.4)["recorded"]["coverage_packet"] == 2


def test_identity_zero_duration_and_rejected_until_later():
    d = DelayComparison(demo())
    assert all(x["peak"] == x["rms"] == 0 for x in d.summary["position_difference"])
    log = trace(dict(observed_at=0, now=0, positions=[[0]], period=0.02))
    d = DelayComparison(log)
    assert d.summary["end"] == 0 and d.summary["recorded"]["accepted"] == 0
    assert d.at(1000)["delta_q"] == [0]
    assert d.summary["position_difference"] == [dict(peak=0, at=0, rms=0)]


def test_intersample_motion_and_continuous_witness():
    log = trace(
        dict(
            observed_at=0.001,
            now=0.001,
            period=0.001,
            positions=[[0], [0], [0], [0.001], [0.001], [0], [0], [0]],
        )
    )
    log["planner"].update(knot_dt=0.001, horizon=0.007, terminal="target")
    d = DelayComparison(log, publish_ms=1)
    assert d.at(0)["delta_q"] == d.at(0.008)["delta_q"] == [0]
    entry = d.summary["position_difference"][0]
    assert 0.001 < entry["at"] < 0.008
    assert abs(d.at(entry["at"])["delta_q"][0]) == pytest.approx(entry["peak"], abs=1e-16)
    grid = np.array([x["delta_q"][0] for x in d.window(0, 0.008, 0.000002)])
    assert entry["peak"] == pytest.approx(abs(grid).max(), rel=1e-6)
    assert entry["rms"] == pytest.approx(np.sqrt(np.mean(grid[:-1] ** 2)), rel=1e-8)


def test_nonuniform_rows_and_exact_coverage_accounting():
    log = trace(
        dict(
            observed_at=0,
            now=0.07,
            positions=[[0], [0.3], [0.25], [0.4]],
            times=[0, 0.12, 0.39, 0.61],
        )
    )
    d = DelayComparison(log, arrival_ms=-65)
    assert d.summary["gained_coverage"]["seconds"] == pytest.approx(0.06)
    for when in (0.02, 0.08, 0.1, 0.2, 0.58, 1):
        s = d.at(when)
        assert s["recorded"]["q"] == d.recorded.at(when)["q"]
        assert s["shifted"]["q"] == d.shifted.at(when)["q"]
    assert d.shifted_trace["chunks"][0]["times"] == log["chunks"][0]["times"]
    assert d.decisions[0]["shifted"]["rows_at_ready"] == 3


@pytest.mark.parametrize(
    ("limits", "cause", "radius"),
    [
        ((0.1, 500, 100000), "velocity", 0.002),
        ((10, 1, 100000), "acceleration", 0.0002),
        ((2, 12, 160), "jerk", 0.02**3 * 160 / 6),
    ],
)
def test_physical_units_and_necessary_tracking_error(limits, cause, radius):
    obj = trace(packet())
    obj["limits"] = dict(zip(("velocity", "acceleration", "jerk"), limits, strict=True))
    d = DelayComparison(obj)
    witness = d.decisions[0]["recorded"]["handoff"]["error_floor"][0]
    assert witness["row"] == 1 and witness["time"] == 0.02 and witness["limit"] == cause
    assert witness["minimum_error"] == pytest.approx(0.1 - radius)
    assert abs(witness["target"] - witness["reference"]) >= witness["minimum_error"]


def test_witnesses_match_executed_positions_and_dont_score_superseded_targets():
    d = DelayComparison(demo(), arrival_ms=45, publish_ms=5)
    checked = 0
    for pair in d.decisions:
        for key in ("recorded", "shifted"):
            handoff = pair[key]["handoff"]
            if not handoff:
                continue
            for axis, witness in enumerate(handoff["error_floor"]):
                if witness:
                    checked += 1
                    at = d.at(witness["time"])[key]
                    assert at["coverage_packet"] == pair["packet"]
                    assert witness["reference"] == pytest.approx(at["q"][axis])
                    assert (
                        witness["minimum_error"]
                        <= abs(witness["target"] - witness["reference"]) + 1e-12
                    )
    assert checked > 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"packets": [-1]},
        {"packets": [14]},
        {"packets": [True]},
        {"packets": []},
        {"packets": [1, 1]},
        {"arrival_ms": -49},
        {"publish_ms": -4},
        {"arrival_ms": True},
        {"publish_ms": np.nan},
        {"arrival_ms": 1e-22},
    ],
)
def test_invalid_shift_rejected(kwargs):
    with pytest.raises(ValueError):
        DelayComparison(demo(), **kwargs)


def test_malformed_original_is_not_repaired_by_a_shift():
    log = trace(packet(0.11, 0.1))
    with pytest.raises(ValueError):
        DelayComparison(log, arrival_ms=50)


def test_cli_roundtrip_and_does_not_overwrite(tmp_path, capsys):
    demo_log = demo()
    demo_log["axes"][0] = "</script><img src=x>"
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(demo_log))
    dest = tmp_path / "new"
    assert main(["compare", str(path), "--arrival-ms", "100", "--out", str(dest), "--strict"]) == 3
    assert (dest / "report.html").is_file()
    html = (dest / "report.html").read_text()
    assert "<img src=x>" not in html and "%%DATA%%" not in html
    shifted = json.loads((dest / "shifted.json").read_text())
    decisions = json.loads((dest / "packets.json").read_text())
    assert [p["shifted"]["reason"] for p in decisions] == [
        u["reason"] for u in Timeline(shifted).updates
    ]
    (dest / "packets.json").write_text("private")
    assert main(["compare", str(path), "--out", str(dest)]) == 2
    assert (dest / "packets.json").read_text() == "private"
    capsys.readouterr()
    assert main(["compare", "--demo", "--strict", "--at", "1.3", "--at", "0.1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [p["time"] for p in result["samples"]] == [1.3, 0.1]
    assert (
        main(
            [
                "compare",
                "--demo",
                "--packet",
                "0",
                "--packet",
                "1",
                "--from",
                "0",
                "--to",
                ".2",
                "--step",
                ".1",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert len(result["samples"]) == 3 and result["summary"]["selected"] == [0, 1]
    assert main(["compare", "--demo", "--at", "1", "--out", str(dest)]) == 2
    assert main(["compare", "--demo", "--from", ".5"]) == 2


def test_numpy_input_and_signed_time_margins(tmp_path):
    row = packet(0.1, 0.3, ready_at=0.31, lead=0.02)
    row["positions"] = np.array(row["positions"])
    obj = trace(row)
    obj["q0"] = np.array(obj["q0"], dtype=np.float32)
    d = DelayComparison(obj, publish_ms=25)
    u = d.decisions[0]["shifted"]
    assert u["age_margin_s"] == pytest.approx(0.28)
    assert u["publication_margin_s"] == pytest.approx(-0.015)
    d.write(tmp_path)
    rebuilt = Timeline(json.loads((tmp_path / "shifted.json").read_text()))
    assert rebuilt.at(0.4) == d.shifted.at(0.4)


def test_nominal_and_explicit_row_clocks():
    explicit = packet(0.0, 0.3)
    del explicit["period"]
    stamps = np.arange(31) / 50
    stamps[15] = np.nextafter(0.3, 0)
    explicit["times"] = stamps
    d = DelayComparison(trace(explicit))
    assert d.decisions[0]["recorded"]["rows_at_ready"] == 15
    periodic = packet(0, np.nextafter(0.3, 1))
    d = DelayComparison(trace(periodic))
    assert d.decisions[0]["recorded"]["rows_at_ready"] == 16


def test_randomized_overlaps_match_naive_effective_packet_search():
    rng = np.random.default_rng(8942)
    for _ in range(8):
        rows = []
        for i in range(10):
            observation = i * 0.07
            received = observation + rng.uniform(0, 0.07)
            rows.append(
                dict(
                    observed_at=observation,
                    now=received,
                    period=0.02,
                    lead=rng.uniform(0, 0.1),
                    ready_at=received + rng.uniform(0, 0.025),
                    positions=rng.normal(0, 0.1, (31, 1)),
                )
            )
        d = DelayComparison(
            trace(*rows), arrival_ms=45, publish_ms=9, packets=rng.choice(10, 6, replace=False)
        )
        summary = d.summary
        delta = summary["shifted"]["covered_s"] - summary["recorded"]["covered_s"]
        assert delta == pytest.approx(
            summary["gained_coverage"]["seconds"] - summary["lost_coverage"]["seconds"]
        )
        for name in ("recorded", "shifted"):
            history = getattr(d, name).updates
            for t in np.linspace(summary["start"], summary["end"], 41):
                effective = [
                    u for u in history if u["accepted"] and u["ready_at"] <= t and u["splice"] <= t
                ]
                expected = (
                    effective[-1]["packet"] if effective and t < effective[-1]["rest_at"] else None
                )
                assert d.at(t)[name]["coverage_packet"] == expected
        peak = summary["position_difference"][0]
        assert abs(d.at(peak["at"])["delta_q"][0]) == pytest.approx(peak["peak"], abs=1e-12)


def test_analytic_peak_inside_shared_intervals_and_rms_match_quadrature():
    from scipy.integrate import quad

    d = DelayComparison(demo(), arrival_ms=100)
    edges = sorted({p["time"] for p in d._before + d._after} | {d.summary["end"]})
    for i, position in enumerate(d.summary["position_difference"]):
        area = quad(
            lambda t, i=i: d.at(t)["delta_q"][i] ** 2,
            edges[0],
            edges[-1],
            points=edges,
            limit=2 * len(edges),
        )[0]
        assert position["rms"] == pytest.approx((area / (edges[-1] - edges[0])) ** 0.5, abs=1e-11)
    witness = d.summary["position_difference"][1]
    assert witness["at"] not in edges
    assert abs(d.at(witness["at"])["delta_q"][1]) == pytest.approx(witness["peak"], abs=1e-11)


def test_downloadable_demo_contains_current_template_and_replayable_inputs():
    import zipfile
    from pathlib import Path

    import chunkservo.compare

    template = Path(chunkservo.compare.__file__).with_name("compare.html").read_text()
    prefix, suffix = template.split("%%DATA%%")
    archive = Path(__file__).resolve().parents[1] / "docs/delay-demo.zip"
    with zipfile.ZipFile(archive) as z:
        html = z.read("report.html").decode()
        assert html.startswith(prefix) and html.endswith(suffix)
        data = json.loads(html[len(prefix) : -len(suffix)])
        assert data["summary"] == json.loads(z.read("summary.json"))
        assert data["decisions"] == json.loads(z.read("packets.json"))
        generated = DelayComparison(json.loads(z.read("trace.json")), arrival_ms=100)
        assert json.loads(z.read("shifted.json")) == generated.shifted_trace
        assert data["summary"]["new_rejections"] == generated.summary["new_rejections"]
