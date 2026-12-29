"""Compare per-axis RMS limits on matched five-row ACT switches. See rms.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import daqp
import numpy as np

from chunkservo import refine_handoff

if __package__:
    from . import duration
else:
    import duration

replay = duration.replay
N = 5
WEIGHTS = tuple((f"strict_{w:g}", w) for w in (0.1, 0.2, 0.3, 0.5))


def inputs(source, cache, blend):
    for ep, frame, old, new, axes, demo in replay.pairs(source, cache):
        h = old[27:30, axes]
        y = new[5:, axes]
        if blend == "linear":
            b = y.copy()
            weight = np.arange(1, N + 1)[:, None] / (N + 1)
            p = old[30 : 30 + N, axes]
            b[:N] = np.clip(
                p * (1 - weight) + y[:N] * weight, np.minimum(p, y[:N]), np.maximum(p, y[:N])
            )
        else:
            b = duration.quintic(h, y, N, N + 1)
        yield ep, frame, h, b, y, demo[:, axes] if demo is not None else None


def differences(h, q):
    # Recompute on stored values. Use the last k history and first k future
    # samples so every difference touches at least one editable position.
    return [np.diff(np.vstack((h[-k:], q[: N + k])), k, axis=0) for k in (1, 2, 3)]


def stats(h, q):
    changes = differences(h, q)
    # Use the same summation order for C and Fortran contiguous inputs.
    d3 = np.ascontiguousarray(changes[-1])
    return np.stack([abs(d).max(axis=0) for d in changes]), (d3**2).sum(axis=0)


def shorten(h, b, q, dtype, tol=0):
    """Independent line calculation for the rescaling controls."""
    peaks, before = stats(h, b)
    extra = stats(h, q)[1] - before
    direction = differences(h, q)[-1] - differences(h, b)[-1]
    norm = (direction**2).sum(axis=0)
    # Along b + t*(q-b), the change in squared sum is
    # t*(extra - norm) + t²*norm. Keep a little room at the boundary.
    over = (extra > 0) & (norm > 0)
    t = np.maximum(0, 1 - extra[over] / norm[over]) * (1 - 1e-7)
    out = q.copy()
    out[:, over] = b[:, over] + t * (q[:, over] - b[:, over])
    out = np.clip(out, np.minimum(b, q), np.maximum(b, q)).astype(dtype).astype(float)
    limits, after = stats(h, out)
    revert = (after > before) | (limits > peaks + tol).any(axis=0)
    out[:, revert] = b[:, revert]
    return out


def constrained_tracking(h, b, y, controls):
    """Re-solve squared Δ³ + tracking with a separate Δ³ budget on each axis."""
    out = controls["d3_track"].copy()
    peaks, budget = stats(h, b)
    over = stats(h, out)[1] > budget
    # Adding a positive multiplier to the squared Δ³ term is equivalent to
    # keeping its coefficient at 1 and reducing the tracking weight below 1.
    free = np.eye(N + 6)[:, 3 : N + 3]
    ops = differences(free[:3], free[3:])
    mat = np.vstack(ops)
    initial = differences(h, b)
    sizes = [len(op) for op in ops]
    for j in np.flatnonzero(over):
        gap = y[:N, j] - b[:N, j]
        scale = np.max(abs(gap))
        delta = np.concatenate([x[:, j] for x in initial]) / scale
        cap = np.repeat(peaks[:, j], sizes) / scale
        upper = np.r_[np.maximum(gap / scale, 0), cap - delta]
        lower = np.r_[np.minimum(gap / scale, 0), -cap - delta]
        # The optimum squared Δ³ sum is nondecreasing in the tracking weight.
        # Start with pure minimum Δ³. Keep the largest feasible weight found.
        out[:N, j] = controls["min_d3"][:N, j]
        left, right = 0.0, 1.0
        third = ops[-1]
        ref = initial[-1][:, j] / scale
        for _ in range(24):
            w = (left + right) / 2
            z, _, flag, _ = daqp.solve(
                third.T @ third + w * np.eye(N),
                third.T @ ref - w * gap / scale,
                mat,
                upper,
                lower,
                primal_tol=1e-10,
                dual_tol=1e-10,
                iter_limit=1000,
            )
            if flag != 1 or not np.isfinite(z).all():
                raise RuntimeError("Constrained tracking optimizer failed")
            if np.sum((ref + third @ z) ** 2) <= (1 - 1e-10) * (ref @ ref):
                out[:N, j] = b[:N, j] + scale * z
                left = w
            else:
                right = w
    revert = stats(h, out)[1] > budget
    out[:, revert] = b[:, revert]
    return out


def score(h, b, y, demo, name, q):
    caps, initial = stats(h, b)
    peaks, energy = stats(h, q)
    # Preserve the numerical tolerance used by the independent QPs in evaluate.py.
    tol = 1e-8 if name == "min_d3" or name.startswith("d3_track") else 0
    if (
        not np.isfinite(q).all()
        or np.any(peaks > caps + tol)
        or np.any(q < np.minimum(b, y) - tol)
        or np.any(q > np.maximum(b, y) + tol)
        or not np.array_equal(q[N:], y[N:])
    ):
        raise ValueError(f"Position, suffix or peak discrepancy for {name}")
    if name not in ("default", "min_d3", "d3_track") and np.any(energy > initial):
        raise ValueError(f"Squared third differences increased for {name}")
    # A separate diagnostic. Several axes can peak on the same tick.
    vectors = [
        [np.linalg.norm(diff, axis=1).max() for diff in differences(h, path)] for path in (b, q)
    ]
    return dict(
        metrics=replay.metrics(h, q, y, demo),
        vector_peak_ratios=(np.array(vectors[1]) / vectors[0]).tolist(),
        changed_axes=int(np.count_nonzero((q != b).any(axis=0))),
        increased_axes=int(np.count_nonzero(energy > initial)),
        increased_axes_1pct=int(np.count_nonzero(energy > 1.01**2 * initial)),
    )


def measure(source, cache, blend, dtype):
    times = {"default": [], "limited": []}
    rows = []
    for i, (ep, frame, h, b, y, demo) in enumerate(inputs(source, cache, blend)):
        stored = tuple(matrix.astype(dtype).astype(float) for matrix in (h, b, y))
        # Alternate order. Timing covers the full Python call with NumPy inputs.
        outputs = {}
        for name in ("default", "limited") if i % 2 else ("limited", "default"):
            start = perf_counter_ns()
            out = refine_handoff(h, b[:N], y, dtype=dtype, limit_rms_d3=name == "limited")
            times[name].append((perf_counter_ns() - start) / 1e6)
            np.testing.assert_equal(out.baseline, stored[1])
            np.testing.assert_equal(out.targets, stored[2])
            outputs[name] = out.commands.astype(float)
        h, b, y = stored
        regular = outputs["default"]
        bad = stats(h, regular)[1] > stats(h, b)[1]
        outputs["reject"] = np.where(bad, b, regular)
        outputs["scaled"] = shorten(h, b, regular, dtype)
        if dtype == np.float64:
            # Score raw squared objectives as well as rescaling the tracking
            # solution, even when a raw output would exceed the RMS budget.
            controls = replay.controls(h, b, y, extra_weights=WEIGHTS)
            outputs["min_d3"] = controls["min_d3"]
            outputs["d3_track"] = controls["d3_track"]
            outputs["d3_track_scaled"] = shorten(h, b, controls["d3_track"], dtype, tol=1e-8)
            outputs["d3_track_constrained"] = constrained_tracking(h, b, y, controls)
            # Review-time sweep. Check the clipped solutions with zero
            # tolerance on peaks, squared sums and coordinate intervals.
            for key, _ in (*WEIGHTS, ("d3_track", 1)):
                clipped = np.clip(controls[key], np.minimum(b, y), np.maximum(b, y))
                label = "strict_1" if key == "d3_track" else key
                outputs[label] = shorten(h, b, clipped, dtype)
        rows.append(
            dict(
                episode=ep,
                frame=frame,
                axes=b.shape[1],
                proposal=replay.metrics(h, b, y, demo),
                methods={key: score(h, b, y, demo, key, q) for key, q in outputs.items()},
            )
        )
    return rows, times


def summarize(rows):
    metrics = list(rows[0]["proposal"])

    def matrix(method):
        return np.array(
            [
                [
                    r["methods"][method]["metrics"][key] if method else r["proposal"][key]
                    for key in metrics
                ]
                for r in rows
            ]
        )

    initial, limited = matrix(None), matrix("limited")
    if not np.isfinite(initial).all() or np.any(initial <= 0):
        raise ValueError("Expected finite, positive baseline metrics")
    for method in sorted(rows[0]["methods"]):
        values = matrix(method)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Expected finite, positive metrics for {method}")
        ratio = values / initial
        result = dict(method=method, switches=len(rows), axes=sum(r["axes"] for r in rows))
        for key in ("changed_axes", "increased_axes", "increased_axes_1pct"):
            result[key] = sum(r["methods"][method][key] for r in rows)
        worse_axis = np.array([r["methods"][method]["increased_axes_1pct"] > 0 for r in rows])
        better_overall = ratio[:, metrics.index("rms_d3")] < 0.99
        result["policy_better_1pct"] = int((ratio[:, metrics.index("to_policy")] < 0.99).sum())
        result["rms_d3_better_1pct"] = int(better_overall.sum())
        result["switches_with_worse_axis_1pct"] = int(worse_axis.sum())
        result["better_overall_but_worse_axis_1pct"] = int((better_overall & worse_axis).sum())
        result["demo_worse_1pct"] = (
            int((ratio[:, metrics.index("to_demo")] > 1.01).sum()) if "to_demo" in metrics else ""
        )
        vectors = np.array([r["methods"][method]["vector_peak_ratios"] for r in rows])
        for k, col in enumerate(vectors.T, 1):
            worst = rows[col.argmax()]
            result[f"vector_d{k}_worse_1pct"] = int((col > 1.01).sum())
            result[f"vector_d{k}_max_pct"] = float(100 * (col.max() - 1))
            result[f"vector_d{k}_episode"] = worst["episode"]
            result[f"vector_d{k}_frame"] = worst["frame"]
        direct = limited / values
        for key in ("step", "d2", "d3", "rms_d3", "to_policy"):
            paired = direct[:, metrics.index(key)]
            result[f"limited_vs_{key}_better_1pct"] = int((paired < 0.99).sum())
            result[f"limited_vs_{key}_worse_1pct"] = int((paired > 1.01).sum())
        for label, array in (("", ratio), ("limited_vs_", direct)):
            for key, change in zip(metrics, np.median(array, axis=0) - 1, strict=True):
                result[label + key + "_pct"] = 100 * float(change)
            result.setdefault(label + "to_demo_pct", "")
        yield result


def check_criteria(summary, blend):
    """Engineering criteria fixed before the feature trial on SO and OpenArm."""
    rows = {row["method"]: row for row in summary}
    result = rows["limited"]
    reduction = -result["to_policy_pct"]
    if (
        result["increased_axes"]
        or result["policy_better_1pct"] < 0.8 * result["switches"]
        or reduction < max(5, -0.5 * rows["default"]["to_policy_pct"])
    ):
        raise ValueError("Missed the policy or third-difference criterion")
    if (
        blend == "intervals"
        and max(rows["reject"][key] - result[key] for key in ("rms_d3_pct", "to_policy_pct")) < 1
    ):
        raise ValueError("Missed the comparison against rejecting whole axes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Also evaluate SO and OpenArm from record.py")
    parser.add_argument("--rows", type=Path, help="New JSONL file for individual switches")
    args = parser.parse_args()
    writer = None
    samples = []
    for source in ["aloha"] + (list(replay.COLS) if args.cache else []):
        for blend in ("linear", "intervals"):
            for dtype in (np.float64, np.float32):
                rows, times = measure(source, args.cache, blend, dtype)
                summary = list(summarize(rows))
                if source in replay.COLS:
                    check_criteria(summary, blend)
                timing = {k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()}
                case = dict(source=source, blend=blend, dtype=dtype.__name__)
                print(case, "ms p50/p95", timing, file=sys.stderr)
                if args.rows:
                    samples.extend(dict(case, **row) for row in rows)
                for report in summary:
                    entry = dict(case, **report)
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
