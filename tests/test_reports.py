"""Source matching, exact row selection, numerical receipts and between-row queries."""

import json
import sys

import numpy as np
import pytest
from scipy.interpolate import BSpline

from chunkservo import check_report
from chunkservo.cli import main

HEADER = '<script type="application/json" id="data">'


def _payload(html):
    return json.loads(html.split(HEADER)[1].split("</script>")[0])


def _rewrite(path, change):
    html = path.read_text()
    raw = html.split(HEADER)[1].split("</script>")[0]
    data = json.loads(raw)
    change(data)
    path.write_text(html.replace(raw, json.dumps(data)))


def test_exact_epoch_window_and_matching(tmp_path, capsys):
    src = tmp_path / "targets.csv"
    src.write_text(
        "time,a,g,b\n1750000000.000000001,0,off,4\n1750000000.000000002,1,off,5\n"
        "1750000000.000000003,2,on,6\n1750000000.000000007,9,on,7\n"
    )
    dst = tmp_path / "report.html"
    base = [
        "requirements",
        str(src),
        "--axis",
        "b",
        "--axis",
        "a",
        "--from",
        "1e-9",
        "--to",
        "2e-9",
    ]
    assert main(base + ["--report", str(dst), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["axes"] == ["b", "a"]
    assert result["time_origin"] == "1750000000.000000002"
    assert result["period"] == 1e-9 and result["rows"] == 2
    assert _payload(dst.read_text())["positions"] == [[5, 6], [1, 2]]
    assert main(["verify", str(dst), "--against", str(src)]) == 0
    assert json.loads(capsys.readouterr().out)["matched_source"]
    src.write_text(src.read_text().replace(",2,on,6", ",2,on,5"))
    assert main(["verify", str(dst), "--against", str(src)]) == 2
    assert main(["verify", str(dst), "--at", "0.0"]) == 2
    for extra in [
        ["--axis", "a"],
        ["--axis", "missing"],
        ["--from", "-1"],
        ["--from", "2e-9"],
        ["--episode", "0"],
    ]:
        assert main(base + extra) == 2


@pytest.mark.parametrize(
    "grid", [[0, 0.02, 0.04, 0.06, 0.08, 0.1], [0, 0.01, 0.017, 0.035, 0.06, 0.1]]
)
def test_offline_report_checks_with_no_optimizer_or_scipy(tmp_path, capsys, monkeypatch, grid):
    src = tmp_path / "target.csv"
    src.write_text(
        "time,a,b\n" + "".join(f"{s},{i * 0.05},{i**2 * 0.012}\n" for i, s in enumerate(grid))
    )
    dst = tmp_path / "out.html"
    assert (
        main(
            [
                "requirements",
                str(src),
                "--limits",
                "2",
                "12",
                "160",
                "--tolerance",
                ".01",
                "--substeps",
                "4",
                "--bracket",
                "--report",
                str(dst),
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    end = result["curve"]["duration"]
    t = np.asarray(grid) * end / grid[-1]
    knots = np.r_[(t[1] - t[0]) * np.arange(-3, 0), t, t[-1] + (t[-1] - t[-2]) * np.arange(1, 4)]
    spl = BSpline(knots, result["curve"]["controls"], 3)
    points = [0.0, end / 17, end * 0.913, end]
    for name in ("scipy", "scipy.optimize", "scipy.interpolate", "clarabel"):
        monkeypatch.setitem(sys.modules, name, None)
    assert (
        main(
            [
                "verify",
                str(dst),
                "--against",
                str(src),
                *[s for x in points for s in ("--at", str(x))],
            ]
        )
        == 0
    )
    checked = json.loads(capsys.readouterr().out)
    assert checked["time_scale"] == result["time_scale"]
    for k, name in enumerate(("q", "v", "a", "jerk")):
        np.testing.assert_allclose(
            [x[name] for x in checked["samples"]], spl(points, k), atol=1e-8, rtol=1e-8
        )
    for sec in [-1e-8, end + 1e-8, np.nan]:
        with pytest.raises(ValueError):
            check_report(dst, at=[sec])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["positions"][0].__setitem__(2, 10.0),
        lambda d: d["times"].__setitem__(1, 0.123),
        lambda d: d["report"]["time_scale"].update(conflict=False),
        lambda d: d["report"]["tracking_error"][0].update(terms=[]),
        lambda d: d["report"]["refined"]["velocity"][0].update(axis=1),
        lambda d: d["report"]["jerk"][0].update(minimum=1e50),
        lambda d: d["report"]["curve"]["controls"][0].__setitem__(0, 1.0),
        lambda d: d["report"]["curve"].update(time_scale=0.5),
        lambda d: d["report"].update(caps="bad"),
    ],
)
def test_reject_inconsistent_report(tmp_path, capsys, change):
    src = tmp_path / "target.csv"
    src.write_text("time,a\n0,0\n0.02,0\n0.04,0\n0.06,1\n")
    dst = tmp_path / "report.html"
    assert (
        main(
            [
                "requirements",
                str(src),
                "--limits",
                "1",
                "8",
                "105",
                "--tolerance",
                ".001",
                "--bracket",
                "--report",
                str(dst),
            ]
        )
        == 0
    )
    assert main(["verify", str(dst)]) == 0
    _rewrite(dst, change)
    capsys.readouterr()
    assert main(["verify", str(dst)]) == 2
    assert capsys.readouterr().out == ""
    assert main(["verify", str(src)]) == 2


def _dataset(root, defect=None):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = root / "meta"
    shard = meta / "episodes" / "chunk-000"
    shard.mkdir(parents=True)
    data = root / "data" / "chunk-005"
    data.mkdir(parents=True)
    info = dict(
        codebase_version="v3.0",
        fps=30,
        features={"action": {"shape": [2], "names": ["tool", "wrist"]}},
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    )
    if defect == "duplicate":
        info["features"]["action"]["names"] = ["wrist", "wrist"]
    (meta / "info.json").write_text(json.dumps(info))
    rec = {
        "episode_index": 7,
        "length": 5,
        "data/chunk_index": 5,
        "data/file_index": 12,
        "dataset_from_index": 100,
        "dataset_to_index": 105,
    }
    pq.write_table(
        pa.Table.from_pylist([rec, rec] if defect == "metadata" else [rec]),
        shard / "file-001.parquet",
    )
    rows = [
        dict(
            episode_index=7, frame_index=i, index=i + 100, timestamp=i / 30, action=[0.5, i * 0.02]
        )
        for i in range(5)
    ]
    if defect == "short":
        rows.pop()
    elif defect in ("index", "frame_index", "timestamp", "action"):
        rows[0][defect] = [0.0] if defect == "action" else 4
    rows.append(dict(episode_index=8, frame_index=0, index=105, timestamp=0.0, action=[1.0, 0.0]))
    pq.write_table(pa.Table.from_pylist(rows), data / "file-012.parquet")


def test_local_table_and_frame_indexes(tmp_path, capsys):
    _dataset(tmp_path)
    dest = tmp_path / "targets.html"
    args = [
        "requirements",
        str(tmp_path),
        "--episode",
        "7",
        "--axis",
        "wrist",
        "--from",
        "0.03",
        "--to",
        "0.1",
    ]
    assert main(args + ["--report", str(dest), "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["rows"] == 3 and r["source"]["first_index"] == 101 and r["source"]["last_row"] == 3
    assert r["period"] == 1 / 30 and r["axes"] == ["wrist"]
    assert main(["verify", str(dest), "--against", str(tmp_path)]) == 0
    assert main(args[:4]) == 2
    assert main(args[:2] + args[4:]) == 2
    assert main(args + ["--axis", "unknown"]) == 2


@pytest.mark.parametrize(
    "defect", ["duplicate", "metadata", "short", "index", "frame_index", "timestamp", "action"]
)
def test_reject_broken_metadata_or_tables(tmp_path, defect):
    _dataset(tmp_path, defect)
    assert main(["requirements", str(tmp_path), "--episode", "7", "--axis", "wrist"]) == 2
