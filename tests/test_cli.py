import csv
import json

import pytest

from chunkservo.cli import main
from chunkservo.replay import demo, replay


def test_demo_and_round_trip(tmp_path):
    path = tmp_path / "demo"
    other = tmp_path / "replay"
    assert main(["demo", "--out", str(path)]) == 0
    assert main(["replay", str(path / "trace.json"), "--out", str(other), "--strict"]) == 3
    for filename in ("summary.json", "reference.csv", "report.html", "updates.json"):
        assert (path / filename).read_bytes() == (other / filename).read_bytes()
    summary = json.loads((path / "summary.json").read_text())
    assert summary["accepted"] == 11 and summary["rejected"] == 3
    assert 0.0 < summary["peak_jerk_fraction"] <= 1.0 + 1e-10
    assert summary["final_rest_at"] == pytest.approx(3.35)
    with (path / "reference.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == summary["ticks"]
    assert rows[-1]["holding"] == "1"
    assert float(rows[-1]["v_1"]) == 0.0
    assert float(rows[-1]["a_0"]) == 0.0
    updates = json.loads((path / "updates.json").read_text())
    assert {u["reason"] for u in updates} == {"accepted", "late_commit", "stale", "out_of_order"}


def test_preserves_existing_outputs(tmp_path):
    (tmp_path / "reference.csv").write_text("private")
    assert main(["demo", "--out", str(tmp_path)]) == 2
    assert (tmp_path / "reference.csv").read_text() == "private"
    assert not (tmp_path / "report.html").exists()


def test_report_names_cannot_inject_html(tmp_path):
    trace = demo()
    trace["axes"][0] = "</script><img src=x onerror=alert(0)>"
    source = tmp_path / "input.json"
    source.write_text(json.dumps(trace))
    assert main(["replay", str(source), "--out", str(tmp_path)]) == 0
    assert "<img src=x" not in (tmp_path / "report.html").read_text()


def test_overlapping_solves_commit_by_ready_time():
    obj = demo()
    obj["chunks"] = obj["chunks"][:2]
    obj["chunks"][0]["ready_at"] = 0.27
    out = replay(obj)
    assert [u["reason"] for u in out["updates"]] == ["accepted", "superseded"]


def test_reject_malformed_trace_without_output(tmp_path):
    source = tmp_path / "input.json"
    for payload in ["{", "{}", '{"q0":[1,2],"q0":[2,3]}', "null", "[]"]:
        source.write_text(payload)
        assert main(["replay", str(source), "--out", str(tmp_path / "out")]) == 2
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "key,value",
    [
        ("hz", 0.0),
        ("hz", True),
        ("axes", ["x", "x"]),
        ("axes", ["x"]),
        ("units", "bad"),
        ("chunks", []),
        ("chunks", True),
        ("limits", {"velocity": 1}),
        ("planner", {"knot": 1}),
    ],
)
def test_invalid_schema(key, value):
    trace = demo()
    trace[key] = value
    with pytest.raises(ValueError):
        replay(trace)
