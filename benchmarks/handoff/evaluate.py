"""Matched, fixed-input ACT transition checks. See README for scope."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import daqp
import numpy as np

from chunkservo import handoff, refine_handoff

HERE = Path(__file__).resolve().parent
STRIDE, SKIP, N = 25, 5, 5
COLS = {"so": tuple(range(5)), "arm": (*range(7), *range(8, 15))}
PROFILES = ("linear", "equal", "quintic")


def pairs(name, cache=None, steps=N, skip=SKIP):
    if name == "aloha":
        doc = json.loads((HERE.parent / "act-packets.json").read_text())
        predictions = np.array([c["positions"] for c in doc["chunks"]])
        axes = tuple(range(predictions.shape[-1]))
        for j in range(1, len(predictions)):
            yield 0, j * STRIDE, predictions[j - 1], predictions[j], axes, None
        return
    with np.load(cache / name / "predictions.npz", allow_pickle=False) as z:
        starts, predictions = z["starts"], z["predictions"].astype(float)
        action, indices, frames = z["action"].astype(float), z["indices"], z["frames"]
    np.testing.assert_equal(starts, np.flatnonzero(frames % STRIDE == 0))
    for j, tick in enumerate(starts):
        if frames[tick] == 0:
            continue
        if tick - starts[j - 1] != STRIDE or indices[starts[j - 1]] != indices[tick]:
            raise ValueError("nonconsecutive predictions")
        end = tick + skip + steps + 3
        # Include every transition with a complete local demonstration window.
        if end <= len(indices) and indices[end - 1] == indices[tick]:
            demo = action[tick + skip : end]
            yield (
                int(indices[tick]),
                int(frames[tick]),
                predictions[j - 1],
                predictions[j],
                COLS[name],
                demo,
            )


def deltas(history, q, steps=N):
    rows = np.vstack((history, q[: steps + 3]))
    return [np.diff(rows, k, axis=0)[3 - k : steps + 3] for k in range(1, 4)]


def metrics(history, q, raw, demo, steps=N):
    differences = deltas(history, q, steps)
    result = dict(
        step=float(abs(differences[0]).max()),
        d2=float(abs(differences[1]).max()),
        d3=float(abs(differences[2]).max()),
        rms_d3=float(np.sqrt(np.mean(differences[2] ** 2))),
        to_policy=float(np.sqrt(np.mean((q[:steps] - raw[:steps]) ** 2))),
    )
    if demo is not None:
        result["to_demo"] = float(np.sqrt(np.mean((q[:steps] - demo[:steps]) ** 2)))
    return result


def controls(history, initial, raw, *, extra_weights=()):
    """Independent alternatives, all inside the same positional and peak bounds."""
    # Matrix of finite differences on the five editable ticks with frozen neighbors.
    free = np.eye(N + 6)[:, 3 : N + 3]
    diff = deltas(history, initial)
    ops = deltas(free[:3], free[3:])
    caps = np.stack([abs(d).max(axis=0) for d in diff])
    gap = raw[:N] - initial[:N]
    scale = abs(gap).max(axis=0)
    objectives = (("min_d3", 0), ("d3_track", 1), *extra_weights)
    out = {"line": initial.copy(), **{key: initial.copy() for key, _ in objectives}}
    for axis, s in enumerate(scale):
        if not s or min(caps[:, axis]) == 0:
            continue
        d = gap[:, axis] / s
        current = [a[:, axis] / s for a in diff]
        bounds = caps[:, axis] / s
        a = np.vstack(ops)
        hi = np.concatenate([b - u for u, b in zip(current, bounds, strict=True)])
        lo = np.concatenate([-b - u for u, b in zip(current, bounds, strict=True)])
        # Largest fixed fraction of the full correction this axis can take.
        direction = a @ d
        limits = np.divide(
            np.where(direction > 0, hi, lo),
            direction,
            out=np.ones_like(hi),
            where=direction != 0,
        )
        alpha = np.clip(np.min(limits), 0.0, 1.0)
        out["line"][:N, axis] += alpha * gap[:, axis]
        # Discrete minimum squared third difference, alone and with unit
        # squared tracking loss. Same box and peak constraints as our method.
        for method, weight in objectives:
            h = ops[2].T @ ops[2] + weight * np.eye(N)
            linear = ops[2].T @ current[2] - weight * d
            z, _, status, _ = daqp.solve(
                h,
                linear,
                a,
                np.r_[np.maximum(0, d), hi],
                np.r_[np.minimum(0, d), lo],
                primal_tol=1e-10,
                dual_tol=1e-10,
                iter_limit=1000,
            )
            if status != 1 or not np.isfinite(z).all():
                raise RuntimeError(f"{method} optimizer failed")
            out[method][:N, axis] += s * z
    for q in out.values():
        if np.any(abs(q[:N] - raw[:N]) > abs(gap) + 1e-8):
            raise ValueError("control violated its correction budget")
        for after, cap in zip(deltas(history, q), caps, strict=True):
            if np.any(abs(after).max(axis=0) > cap + 1e-8):
                raise ValueError("control violated peak budgets")
    return out


def openrail(root, steps=N, skip=SKIP):
    """Use the published Open-RAIL minimum-jerk fuser with two fixed endpoints."""
    from ml_collections import ConfigDict

    hashes = {
        "client/core/inter_chunk_fuser.py": "8916aae6fa64b30595b93e463d5cd062cc33e08266ee4011e2dc5f1e057cd3e8",
        "client/utils/util.py": "ab801c93b17f99bc13dac641a23752ca53c2b04f0d1e4fe6152d4409e447eb27",
    }
    for filename, expected in hashes.items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("expected Open-RAIL at 6ab71e03e3e7093163ce6115264647237b0b9332")
    sys.path.insert(0, str(root.resolve()))
    from client.core.inter_chunk_fuser import InterChunkFuser

    cfg = ConfigDict(
        dict(inter_chunk_mode="min_jerk", max_transition_steps=steps + 2, adaptive_factor=1.0)
    )
    fuser = InterChunkFuser(cfg, simulation_mode=True)

    def fuse(h, incoming, fps):
        # Upstream writes the last committed position into the first row.
        # The last row of the transition is already back on the new chunk.
        velocity = np.gradient(incoming, axis=0) * fps
        acceleration = np.gradient(velocity, axis=0) * fps
        q, _, _, i = fuser.process(
            incoming.T.copy(),
            velocity.T.copy(),
            acceleration.T.copy(),
            np.arange(len(incoming)) / fps,
            skip - 1,
            h[-1],
            (h[-1] - h[-2]) * fps,
            np.diff(h, 2, axis=0)[0] * fps**2,
        )
        if i != skip - 1:
            raise ValueError("unexpected Open-RAIL alignment")
        np.testing.assert_equal(q[:, i], h[-1])
        np.testing.assert_equal(q[:, skip + steps :].T, incoming[skip + steps :])
        return q[:, skip:].T

    return fuse


def check_rounding(history, old, new, axes, result):
    """Count even sub-unit rounding differences, evaluated in binary64."""
    q = handoff(history, old, new, skip=SKIP, steps=N, axes=axes, dtype=np.float32)
    h = history[:, axes].astype(np.float32).astype(float)
    base = result.baseline[:, axes].astype(np.float32).astype(float)
    np.testing.assert_equal(q.baseline[:, axes], base)
    caps = np.stack([abs(d).max(axis=0) for d in deltas(h, base)])

    def excess(positions):
        values = positions[:, axes].astype(np.float32).astype(float)
        observed = np.stack([abs(d).max(axis=0) for d in deltas(h, values)])
        return max(0.0, float((observed - caps).max()))

    if excess(q.commands) != 0:
        raise ValueError("peak increased in a float32 queue")
    return dict(
        plain_excess=excess(result.commands),
        checked_excess=excess(q.commands),
        fallback=len(q.fallback_axes),
    )


def run(name, cache, rail=None):
    rows, timing = [], []
    for ep, tick, old, new, axes, demo in pairs(name, cache):
        i = STRIDE + SKIP
        history = old[i - 3 : i]
        pending = old[i:]
        sample = dict(episode=ep, frame=tick, methods={}, fallback={})
        raw = new[SKIP:, axes]
        h = history[:, axes]
        if demo is not None:
            demo = demo[:, axes]

        def score(key, q, sample=sample, h=h, raw=raw, demo=demo):
            sample["methods"][key] = metrics(h, q, raw, demo)

        score("cut", raw)
        for mode in PROFILES:
            start = perf_counter_ns()
            result = handoff(history, pending, new, skip=SKIP, steps=N, axes=axes, blend=mode)
            elapsed = perf_counter_ns() - start
            if mode == "linear":
                timing.append(elapsed / 1e6)
            base = result.baseline[:, axes]
            refined = result.commands[:, axes]
            q = raw.copy()
            w = np.arange(1, N + 1)[:, None] / (N + 1)
            if mode == "quintic":
                w = 10 * w**3 - 15 * w**4 + 6 * w**5
            elif mode == "equal":
                w.fill(0.5)
            q[:N] = pending[:N, axes] * (1 - w) + q[:N] * w
            np.testing.assert_allclose(base, q, rtol=1e-12, atol=1e-12)
            np.testing.assert_equal(refined[N:], raw[N:])
            excluded = sorted(set(range(new.shape[1])) - set(axes))
            np.testing.assert_equal(result.commands[:, excluded], new[SKIP:, excluded])
            if np.any(abs(refined - raw) > abs(base - raw)):
                raise ValueError("change moved away from a target")
            for x, y in zip(deltas(h, base), deltas(h, refined), strict=True):
                if np.any(abs(y).max(axis=0) > abs(x).max(axis=0)):
                    raise ValueError("peak increased")
            sample["fallback"][mode] = len(result.fallback_axes)
            score(mode, base)
            score(mode + "_refined", refined)
            if mode == "linear":
                sample["float32"] = check_rounding(history, pending, new, axes, result)
                for method, q in controls(h, base, raw).items():
                    score(method, q)
        if rail is not None:
            proposed = rail(h, new[:, axes], 50 if name == "aloha" else 30)
            amended = refine_handoff(h, proposed[:N], raw)
            sample["fallback"]["rail"] = len(amended.fallback_axes)
            score("rail", proposed)
            score("rail_refined", amended.commands)
        rows.append(sample)
    return rows, timing


def summarize(rows):
    # Compare each boundary to itself, including exact ties. Only divide
    # metrics by nonzero values and check for zero cases explicitly.
    results = {}
    for method in rows[0]["methods"]:
        base = method.removesuffix("_refined") if method.endswith("_refined") else "linear"
        results[method] = {}
        for metric in rows[0]["methods"][method]:
            x, y = [np.array([s["methods"][key][metric] for s in rows]) for key in (base, method)]
            if np.any(x == 0):
                raise ValueError("undefined relative metric")
            ratio = y / x
            results[method][metric] = dict(
                median=float(np.median(y)),
                median_ratio=float(np.median(ratio)),
                better_1pct=int(np.sum(ratio < 0.99)),
                worse_1pct=int(np.sum(ratio > 1.01)),
                worst_ratio=float(ratio.max()),
            )
    return dict(
        episodes=len({s["episode"] for s in rows}),
        float32=dict(
            plain_violations=sum(s["float32"]["plain_excess"] > 0 for s in rows),
            checked_violations=sum(s["float32"]["checked_excess"] > 0 for s in rows),
            plain_max_excess=max(s["float32"]["plain_excess"] for s in rows),
            fallback=sum(s["float32"]["fallback"] for s in rows),
        ),
        transitions=len(rows),
        fallback={p: sum(s["fallback"][p] for s in rows) for p in rows[0]["fallback"]},
        results=results,
    )


def summarize_simulation(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = {}
    for stride in (25, 90):
        groups = [
            [r for r in rows if r["stride"] == stride and r["refine"] is mode]
            for mode in (False, True)
        ]
        for group in groups:
            if [r["seed"] for r in group] != list(range(20, 40)):
                raise ValueError("unexpected or incomplete seeds")
        summary[stride] = {
            key: dict(
                success=sum(r["success"] for r in group),
                command=np.median([r["command"] for r in group], axis=0).tolist(),
                observed=np.median([r["observed"] for r in group], axis=0).tolist(),
            )
            for key, group in zip(("equal", "refined"), groups, strict=True)
        }
        for a, b in zip(*groups, strict=True):
            if a["success"] != b["success"]:
                summary[stride].setdefault("gained" if b["success"] else "lost", []).append(
                    a["seed"]
                )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="record.py output directory")
    parser.add_argument("--simulation", type=Path, help="simulate.py output")
    parser.add_argument("--rows", type=Path, help="optional fresh file for per-transition scores")
    parser.add_argument("--rail", type=Path, help="optional Open-RAIL root")
    args = parser.parse_args()
    fuser = openrail(args.rail) if args.rail else None
    report, samples = {}, {}
    for key in ["aloha"] + (list(COLS) if args.cache else []):
        samples[key], times = run(key, args.cache, fuser)
        print(key, "ms p50/p95", np.percentile(times, [50, 95]), file=sys.stderr)
        report[key] = summarize(samples[key])
    if args.simulation:
        report["simulation"] = summarize_simulation(args.simulation)
    if args.rows:
        with args.rows.open("x") as f:
            json.dump(samples, f, allow_nan=False)
    print(json.dumps(report, allow_nan=False, indent=2))
