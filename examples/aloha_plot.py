"""Reproduce the view of the first outage of the first held-out trial."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aloha import RATE, TIME, TUNING, follow, read, spline, trial


def draw(source: Path | None) -> str:
    example = trial(TUNING, read(source)[TUNING])
    lo, hi = 600, 825
    end = 675
    resumed = min(k for k in example.packets if k > end)
    # Choose by logged motion before looking at either method's output.
    axis = int(np.ptp(example.reference[lo : hi + 1], axis=0).argmax())
    assert axis == 1
    refs = [
        (follow(example, 12, False).state, "#e97448", "Ruckig", "4 4"),
        (follow(example, 12, True, 5).state, "#6863c6", "Ruckig + backup + filter", "8 4"),
        (spline(example, 64).state, "#008270", "Chunkservo", ""),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 640" role="img" aria-labelledby="title desc">',
        '<title id="title">Mobile ALOHA · first interruption</title>',
        '<desc id="desc">Two bounded references reach rest by the packet deadline. The simple position follower is still moving.</desc>',
        '<rect width="1120" height="640" rx="22" fill="#fafbf9"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#182c40">',
    ]

    def text(x, y, word, size=15, anchor="start", color="#182c40", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{word}</text>'
        )

    def pos(k):
        return 125 + 940 * (k - lo) / (hi - lo)

    def curve(values, x, y, color, dash="", stroke=2.5):
        points = " ".join(f"{x(i):.2f},{y(values[i]):.2f}" for i in range(lo, hi + 1))
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{stroke}" stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>'
        )

    text(40, 50, "When the next chunk goes missing", 29, weight=700)
    text(
        40,
        80,
        "Mobile ALOHA    /    episode 15    /    left shoulder    /    125 Hz reference replay",
        16,
        color="#526478",
    )
    x = 44
    for color, label, dash in [
        ("#8593a0", "Logged target", "2 4"),
        *((c, name, d) for _, c, name, d in refs),
    ]:
        svg.append(
            f'<path d="M{x} 115h36" stroke="{color}" stroke-width="3.4" stroke-dasharray="{dash or "none"}"/>'
        )
        text(x + 43, 120, label, 15, weight=600)
        x += int(len(label) * 9.5) + 82
    left, right = pos(end), pos(resumed)
    svg.append(
        f'<rect x="{left:.2f}" y="172" width="{right - left:.2f}" height="376" fill="#dfedea"/>'
    )
    text((left + right) / 2, 159, "No fresh plan", 15, "middle", "#185e55", 600)
    for top, c, limits, grid, label in [
        (172, 0, (-0.5, 0.5), (-0.4, 0, 0.4), "rad"),
        (385, 1, (-2, 0.25), (-2, -1, 0), "rad/s"),
    ]:

        def y(v, top=top, limits=limits):
            return top + 163 * (limits[1] - v) / (limits[1] - limits[0])

        text(31, top + 12, label, 15, weight=600)
        for v in grid:
            svg.append(f'<path d="M125 {y(v):.2f}h940" stroke="#cdd5d9" stroke-width="1"/>')
            text(110, y(v) + 5, str(v), 14, "end", "#627284")
        if c == 0:
            curve(example.reference[:, axis], pos, y, "#8593a0", "2 4", 3.3)
        for s, color, _, dash in refs:
            curve(s[:, c, axis], pos, y, color, dash, 3.4 if not dash else 2.6)
    for tick in (end, resumed):
        svg.append(f'<path d="M{pos(tick):.2f} 172v376" stroke="#518c83" stroke-dasharray="4 4"/>')
    for k in range(lo, hi + 1, 25):
        text(pos(k), 581, f"{TIME[k]:.1f}", 14, "middle", "#526478")
    text(
        595,
        617,
        f"Simulation time (s)    /    packet expires at {end / RATE:.3f} s    /    delivery resumes at {resumed / RATE:.3f} s",
        15,
        "middle",
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    result = draw(parser.parse_args().parquet)
    print(result, end="")
