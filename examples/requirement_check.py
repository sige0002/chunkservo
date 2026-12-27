"""Compare adjacent differences, Chunkservo and every uniform stride on public actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from multi_robot import ACCELERATION, JERK, SOURCES, VELOCITY, read

from chunkservo import motion_requirements

QUANTITIES = ("velocity", "acceleration", "jerk")


def every_stride(q, fps, tolerance):
    # Independent uniform-clock formula. At order k the sum of absolute
    # binomial coefficients is 2**k, giving the worst positional error term.
    peaks = np.zeros((len(q) - 1, 3))
    for stride in range(1, len(q)):
        difference = q
        for order in (1, 2, 3):
            if len(difference) <= stride:
                break
            difference = difference[stride:] - difference[:-stride]
            excess = abs(difference).max() - (2**order) * tolerance
            peaks[stride - 1, order - 1] = max(0.0, excess) * (fps / stride) ** order
    return peaks


def evaluate(source, local):
    _, episodes = read(source, local)
    scale = source.scale
    tolerance = 0.01 * scale
    caps = np.array([VELOCITY, ACCELERATION, JERK]) * scale
    groups = []
    example = None
    for episode, raw in enumerate(episodes):
        q = raw[:, source.indices].astype(np.float64)
        result = motion_requirements(q, period=1 / source.fps, tolerance=tolerance)
        floor = np.array([max(w["minimum"] for w in result[name]) for name in QUANTITIES])
        independent = every_stride(q, source.fps, tolerance)
        expected = independent[np.array(result["strides"]) - 1].max(axis=0)
        np.testing.assert_allclose(floor, expected, rtol=1e-8, atol=1e-8)
        full = motion_requirements(q, period=1 / source.fps, tolerance=tolerance, all_strides=True)
        full_floor = np.array([max(w["minimum"] for w in full[name]) for name in QUANTITIES])
        np.testing.assert_allclose(full_floor, independent.max(axis=0), rtol=1e-8, atol=1e-8)
        groups.append([independent[0], floor, full_floor])
        if (
            example is None
            and np.all(independent[0] <= caps + 1e-7)
            and np.any(floor > caps + 1e-7)
        ):
            k = int(np.argmax(floor / caps))
            axis = int(np.argmax([w["minimum"] for w in result[QUANTITIES[k]]]))
            example = dict(
                episode=episode,
                axis=source.axes[axis],
                quantity=QUANTITIES[k],
                cap=float(caps[k]),
                adjacent_max=float(independent[0, k]),
                **result[QUANTITIES[k]][axis],
            )
    stats = np.asarray(groups)
    exceeds = stats > caps + 1e-7
    return {
        "episodes": len(episodes),
        "first_additional_example": example,
        "tolerance": tolerance,
        "caps": caps.tolist(),
        "higher_than_adjacent": (stats[:, 1] > stats[:, 0] + 1e-7).sum(axis=0).tolist(),
        "lower_than_exhaustive": (stats[:, 1] < stats[:, 2] - 1e-7).sum(axis=0).tolist(),
        "above_caps": dict(
            zip(
                ("adjacent", "chunkservo", "all_strides"), exceeds.sum(axis=0).tolist(), strict=True
            )
        ),
        "any_above_caps": np.any(exceeds, axis=2).sum(axis=0).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    print(json.dumps({s.name: evaluate(s, args.local) for s in SOURCES}, indent=2))
