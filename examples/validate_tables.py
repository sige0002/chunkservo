"""Compare end-to-end local LeRobot reports against all five pinned source tables."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from multi_robot import ACCELERATION, JERK, VELOCITY, read
from verify_requirements import TABLES

from chunkservo import Limits, check_report, checked_spline
from chunkservo.dataset import read_episode
from chunkservo.requirements import _from_csv


def evaluate(source, index, raw, root):
    path = root / source.name
    names, _, q, grid, _ = read_episode(path, index, source.axes, None, None)
    np.testing.assert_array_equal(q, raw[:, source.indices])
    assert names == list(source.axes) and grid["period"] == 1 / source.fps
    eps = 0.01 * source.scale
    limits = Limits(*(source.scale * v for v in (VELOCITY, ACCELERATION, JERK)))
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "targets.html"
        result = _from_csv(
            path,
            eps,
            False,
            episode=index,
            axes=source.axes,
            limits=limits,
            bracket=True,
            substeps=4,
            report=report,
        )
        end = result["curve"]["duration"]
        points = np.array([0.0, end * 0.3415, end])
        checked = check_report(report, against=path, at=points.tolist())
        assert checked["matched_source"]
    spline = checked_spline(q, result["curve"], **grid, limits=limits, tolerance=eps)
    for order, key in enumerate(("q", "v", "a", "jerk")):
        actual = [r[key] for r in checked["samples"]]
        np.testing.assert_allclose(spline(points, order), actual, rtol=1e-6, atol=1e-6)
    return dict(
        source=source.name,
        episode=index,
        rows=len(q),
        lower=checked["time_scale"]["minimum"],
        conflict=int(checked["time_scale"]["conflict"]),
        cubic=checked["curve"]["time_scale"],
        **checked["checked"],
    )


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="local LeRobot datasets under the five short source names"
    )
    p.add_argument("--source", choices=[s.name for s in TABLES])
    p.add_argument("--local", type=Path, help="optional separate offline table cache")
    args = p.parse_args()
    writer = None
    for source in TABLES:
        if args.source and source.name != args.source:
            continue
        _, episodes = read(source, args.local)
        for index, raw in enumerate(episodes):
            row = evaluate(source, index, raw, args.root)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
