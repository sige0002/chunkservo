"""Compare the published fuser and a quintic using elapsed intervals. See duration.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from chunkservo import refine_handoff

if __package__:
    from . import evaluate as replay
else:
    import evaluate as replay

# (editable ticks, delay). Vary one parameter at a time.
CASES = ((5, 5), (3, 5), (9, 5), (5, 1), (5, 10))
COMPARISONS = (
    ("published", "published_refined"),
    ("intervals", "intervals_refined"),
    ("published", "intervals"),
    ("intervals", "published_refined"),
    ("published_refined", "intervals_refined"),
)
POSTPROCESSORS = ("line", "min_d3", "d3_track")


def quintic(history, targets, steps, duration):
    """Solve six endpoint equations in normalized time. Derivatives are per tick."""
    history = np.asarray(history, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if steps < 2 or len(targets) < steps + 3 or len(history) < 3:
        raise ValueError("Need three history rows, two editable rows and three trailing rows")
    # q(u) = c0 + c1*u + ... + c5*u^5. The left endpoint fixes c0, c1, c2.
    h = history[-3:]
    c0 = h[2]
    c1 = duration * (h[2] - h[1])
    c2 = 0.5 * duration**2 * np.diff(h, 2, axis=0)[0]

    # The right endpoint uses a central velocity difference and the central
    # difference of those velocities, including the unchanged future rows.
    y = targets[steps - 2 : steps + 3]
    speed = (y[3] - y[1]) / 2
    acceleration = (y[4] - 2 * y[2] + y[0]) / 4
    residual = np.stack(
        [
            y[2] - c0 - c1 - c2,
            duration * speed - c1 - 2 * c2,
            duration**2 * acceleration - 2 * c2,
        ]
    )
    high = np.linalg.solve([[1, 1, 1], [3, 4, 5], [6, 12, 20]], residual)
    coefficients = np.vstack((c0, c1, c2, high))
    u = np.arange(1, steps + 1) / (steps + 1)
    path = np.polynomial.polynomial.polyvander(u, 5) @ coefficients
    # Use the same final crossfade for both durations. Leave the suffix exact.
    weight = np.clip((u - 0.7) / 0.3, 0, 1)[:, None]
    result = targets.copy()
    result[:steps] = path + weight * (targets[:steps] - path)
    return result


def measure(source, cache, steps, skip, fuse):
    """Rebuild both blends for the same switch and score all four versions."""
    for episode, tick, old, incoming, axes, demo in replay.pairs(source, cache, steps, skip):
        first = replay.STRIDE + skip
        h = old[first - 3 : first, axes]
        targets = incoming[skip:, axes]
        if demo is not None:
            demo = demo[:, axes]
        published = fuse(h, incoming[:, axes], 50 if source == "aloha" else 30)
        check = quintic(h, targets, steps, steps + 2)
        np.testing.assert_allclose(check, published, atol=1e-11, rtol=0)
        row = dict(
            episode=episode,
            frame=tick,
            formula_max_error=float(abs(check - published).max()),
            fallback_axes={},
            scores={},
        )
        intervals = quintic(h, targets, steps, steps + 1)
        for key, proposal in (("published", published), ("intervals", intervals)):
            revision = refine_handoff(h, proposal[:steps], targets)
            updated = revision.commands
            np.testing.assert_equal(revision.baseline, proposal)
            np.testing.assert_equal(updated[steps:], targets[steps:])
            if np.any(
                (updated < np.minimum(proposal, targets))
                | (updated > np.maximum(proposal, targets))
            ):
                raise ValueError("revision outside coordinate bounds")
            before, after = (replay.deltas(h, q, steps) for q in (proposal, updated))
            for a, b in zip(before, after, strict=True):
                if np.any(abs(b).max(axis=0) > abs(a).max(axis=0)):
                    raise ValueError("revision increased a peak")
            row["fallback_axes"][key] = len(revision.fallback_axes)
            row["scores"][key] = replay.metrics(h, proposal, targets, demo, steps)
            row["scores"][key + "_refined"] = replay.metrics(h, updated, targets, demo, steps)
        if steps == replay.N:
            # The original five-tick optimizers can also start from the
            # elapsed-time quintic, sharing its boxes, peaks and suffix.
            for key, commands in replay.controls(h, intervals, targets).items():
                np.testing.assert_equal(commands[steps:], targets[steps:])
                if np.any(
                    (commands < np.minimum(intervals, targets) - 1e-8)
                    | (commands > np.maximum(intervals, targets) + 1e-8)
                ):
                    raise ValueError("control outside coordinate bounds")
                row["scores"]["intervals_" + key] = replay.metrics(h, commands, targets, demo)
        yield row


def summarize(rows, steps):
    comparisons = list(COMPARISONS)
    if steps == replay.N:
        comparisons.extend(("intervals_" + key, "intervals_refined") for key in POSTPROCESSORS)
    for base, method in comparisons:
        for metric in rows[0]["scores"][base]:
            x, y = (np.array([r["scores"][key][metric] for r in rows]) for key in (base, method))
            if np.any(x <= 0) or not np.isfinite([x, y]).all():
                raise ValueError(f"Invalid paired ratio for {base}, {method}, {metric}")
            ratio = y / x
            yield dict(
                base=base,
                candidate=method,
                metric=metric,
                base_median=float(np.median(x)),
                candidate_median=float(np.median(y)),
                median_change_pct=100 * (float(np.median(ratio)) - 1),
                better_1pct=int(sum(ratio < 0.99)),
                worse_1pct=int(sum(ratio > 1.01)),
                worst_change_pct=100 * (float(ratio.max()) - 1),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rail", type=Path, required=True, help="Pinned Open-RAIL checkout")
    parser.add_argument("--cache", type=Path, help="Also evaluate SO and OpenArm from record.py")
    parser.add_argument("--rows", type=Path, help="New JSONL file for individual switches")
    args = parser.parse_args()
    writer = None
    samples = []
    for steps, skip in CASES:
        fuse = replay.openrail(args.rail, steps, skip)
        for source in ["aloha"] + (list(replay.COLS) if args.cache else []):
            rows = list(measure(source, args.cache, steps, skip, fuse))
            case = dict(source=source, steps=steps, skip=skip)
            if args.rows:
                samples.extend(dict(case, **r) for r in rows)
            print(
                source,
                steps,
                f"editable rows, delay {skip},",
                len(rows),
                "switches, max formula error",
                max(r["formula_max_error"] for r in rows),
                "fallback axes (published, intervals)",
                [sum(r["fallback_axes"][k] for r in rows) for k in ("published", "intervals")],
                file=sys.stderr,
            )
            for score in summarize(rows, steps):
                entry = dict(case, switches=len(rows), **score)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, entry.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(entry)
    if args.rows:
        with args.rows.open("x", encoding="utf-8") as f:
            for row in samples:
                print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
