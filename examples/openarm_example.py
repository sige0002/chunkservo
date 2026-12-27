"""Build the single-axis example and a browser report from a verified table."""

from __future__ import annotations

import argparse
import csv
import html
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from multi_robot import SOURCES, read

from chunkservo import Limits
from chunkservo.requirements import _from_csv

FOLDER = Path(__file__).with_name("openarm126")
URL = "https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block/tree/1e79c38034872b73e29fc033654d0bb21705a879"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new folder")
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    source = SOURCES[0]
    names, episodes = read(source, args.local)
    q = episodes[126][:, names.index("right_joint4")]
    assert len(q) == 494
    args.out.mkdir(parents=True)
    targets = args.out / "targets.csv"
    with targets.open("x", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["time", "right_joint4"])
        for i, value in enumerate(q):
            rows.writerow([f"{i / source.fps:.2f}", float(value)])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "view.html"
        res = _from_csv(
            targets, 0.01, False, report=path, bracket=True, limits=Limits(2, 12, 160), substeps=4
        )
        print(res["time_scale"])
        print(res["curve"]["time_scale"], res["curve"]["duration"], res["curve"]["peaks"])
        page = path.read_text(encoding="utf-8")
    notice = f"""<p id="origin">Source <a href="{URL}">Anvil Robotics, OpenArm pick and place IKEA red block</a>.
Episode 126, one arm coordinate extracted on the nominal 50 Hz grid. Caps and tolerance are illustrative.
<a href="https://github.com/sige0002/chunkservo/blob/main/docs/requirements.md">Check the numbers</a>.</p>
<details><summary>Apache License 2.0 for the source positions</summary>
<pre>{html.escape((FOLDER / "LICENSE").read_text(encoding="utf-8"))}</pre></details>"""
    page, n = re.subn('<p id="origin">.*?</p>', lambda m: notice, page, count=1, flags=re.S)
    assert n == 1
    (args.out / "requirements.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
