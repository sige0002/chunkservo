"""Perturb five-row ACT proposals, keeping the history and targets fixed."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from chunkservo import refine_handoff

if __package__:
    from . import rms
else:
    import rms


def hermite(h, y):
    """Same 6-tick endpoints and final blend as duration.quintic, in a Hermite basis."""
    u = np.arange(1, 6, dtype=float)[:, None] / 6
    x0, x1 = h[-1], y[5]
    # First derivatives in normalized time and half the second derivatives.
    v0 = (x0 - h[-2]) * 6
    v1 = (y[6] - y[4]) * 6 / 2
    a0 = (x0 + h[-3] - 2 * h[-2]) * 36 / 2
    a1 = (y[7] + y[3] - 2 * x1) * 36 / 8
    q = (
        x0
        + (x1 - x0) * (10 * u**3 - 15 * u**4 + 6 * u**5)
        + v0 * (u - 6 * u**3 + 8 * u**4 - 3 * u**5)
        + v1 * (-4 * u**3 + 7 * u**4 - 3 * u**5)
        + a0 * u**2 * (1 - u) ** 3
        + a1 * u**3 * (1 - u) ** 2
    )
    # Only u=5/6 exceeds 0.7. Its final target weight is exactly 4/9.
    q[-1] += (4 / 9) * (y[4] - q[-1])
    return q


def perturb(h, b, y, dtype, test):
    if test == "hermite":
        alternative = hermite(h, y)
        np.testing.assert_allclose(alternative, b[:5], rtol=0, atol=1e-11)
        return alternative
    return np.nextafter(b[:5].astype(dtype), y[:5].astype(dtype))


def measure(source, cache, blend, dtype, test, limited):
    method = "limited" if limited else "default"
    for ep, frame, h, b, y, _ in rms.inputs(source, cache, blend):
        results = []
        for proposal in (b[:5], perturb(h, b, y, dtype, test)):
            r = refine_handoff(h, proposal, y, dtype=dtype, limit_rms_d3=limited)
            # Independently check each output against its own stored proposal.
            rms.score(
                h.astype(dtype).astype(float),
                r.baseline.astype(float),
                r.targets.astype(float),
                None,
                method,
                r.commands.astype(float),
            )
            results.append(r)
        a, z = results
        changed = abs(z.baseline.astype(float) - a.baseline.astype(float))
        delta = abs(z.commands.astype(float) - a.commands.astype(float))
        tick, axis = np.unravel_index(delta.argmax(), delta.shape)
        yield dict(
            episode=ep,
            frame=frame,
            tick=int(tick),
            axis=int(axis),
            input_max=float(changed.max()),
            output_max=float(delta.max()),
            fallback_changes=len(set(a.fallback_axes) ^ set(z.fallback_axes)),
            first_reverted=bool(axis in a.fallback_axes),
            second_reverted=bool(axis in z.fallback_axes),
        )


def summarize(rows):
    worst = max(rows, key=lambda r: r["output_max"])
    return dict(
        switches=len(rows),
        input_max=max(r["input_max"] for r in rows),
        output_max=worst["output_max"],
        output_gt_1e_7=sum(r["output_max"] > 1e-7 for r in rows),
        output_gt_100x_input=sum(r["output_max"] > 100 * r["input_max"] for r in rows),
        changed_fallback_switches=sum(bool(r["fallback_changes"]) for r in rows),
        **{"worst_" + k: worst[k] for k in ("episode", "frame", "tick", "axis", "input_max")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Also evaluate recorded SO and OpenArm predictions"
    )
    parser.add_argument("--rows", type=Path, help="New JSONL file for switch-level diagnostics")
    args = parser.parse_args()
    cases = [("hermite", "intervals", np.float64)]
    for blend in ("linear", "intervals"):
        cases.extend(("next", blend, dtype) for dtype in (np.float64, np.float32))
    writer = None
    samples = []
    for source in ["aloha"] + (list(rms.replay.COLS) if args.cache else []):
        for test, blend, dtype in cases:
            for mode in ("default", "limited"):
                case = dict(source=source, test=test, blend=blend, dtype=dtype.__name__, mode=mode)
                rows = list(measure(source, args.cache, blend, dtype, test, mode == "limited"))
                if args.rows:
                    samples.extend(dict(case, **row) for row in rows)
                summary = dict(case, **summarize(rows))
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, summary.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(summary)
    if args.rows:
        with args.rows.open("x", encoding="utf-8") as f:
            for row in samples:
                print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
