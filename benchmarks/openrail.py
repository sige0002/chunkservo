"""Extra comparison with two upstream Open-RAIL smoothing components.

Supply the three upstream files at the revision in docs/benchmarks.md.
The example invokes no client, server, network transport or robot.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from compare import ACC, DT, HZ, KINDS, TEST, TRAIN, VEL, N, assess, generate
from ml_collections import ConfigDict

REVISION = "6ab71e03e3e7093163ce6115264647237b0b9332"
HASHES = {
    "client/core/inter_chunk_fuser.py": "8916aae6fa64b30595b93e463d5cd062cc33e08266ee4011e2dc5f1e057cd3e8",
    "client/core/intra_chunk_smoother.py": "89e9dfe10d115f02a4d09c5a692cb40f6f461fb059ca3f4c1590f14aab668c4a",
    "client/utils/util.py": "ab801c93b17f99bc13dac641a23752ca53c2b04f0d1e4fe6152d4409e447eb27",
}


def adapter(root):
    for name, digest in HASHES.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"expected {name} at {REVISION}")
    sys.path.insert(0, str(root.resolve()))
    from client.core.inter_chunk_fuser import InterChunkFuser
    from client.core.intra_chunk_smoother import IntraChunkSmoother

    def run(trial, mode, degree, param):
        q = np.zeros_like(trial.true)
        intra = IntraChunkSmoother(
            ConfigDict(
                dict(
                    intra_chunk_mode="fitting",
                    fitting_deg=degree,
                    # Retain both ends at 125 Hz, including the 600 ms deadline.
                    output_sample_ratio=76 / 13,
                )
            ),
            simulation_mode=True,
        )
        intra.set_action_layout({"arm": {"start": 0, "end": N, "policy": "gradual"}})
        cfg = ConfigDict(dict(inter_chunk_mode=mode, max_vel=VEL, max_acc=ACC))
        if mode == "min_jerk":
            cfg.adaptive_factor = param
        else:
            cfg.k_p, cfg.k_d, cfg.kf_vel, cfg.kf_acc = param
        inter = InterChunkFuser(cfg)
        for tick, p in trial.packets.items():
            pos, v, a, times, _ = intra.process(
                p.times - p.times[0], p.positions.T, time_step=DT * 1000
            )
            # The minimum-jerk mode returns the current q in its first row.
            # The velocity mode first integrates one dt. Align both to the
            # next output instant and preserve the existing q[tick].
            start = round(p.observed * HZ)
            i = tick - start
            index = i + int(mode == "smooth_velocity")
            qdot = (q[tick] - q[tick - 1]) / DT
            qddot = (q[tick] - 2 * q[tick - 1] + q[tick - 2]) / DT**2
            fused, _, _, returned = inter.process(pos, v, a, times, index, q[tick], qdot, qddot)
            if returned != index or len(times) != 76:
                raise ValueError("unexpected alignment")
            stop = start + len(times)
            q[tick + 1 : stop] = fused[:, i + 1 :].T
            # Explicitly hold the last emitted point after packet exhaustion.
            q[stop:] = q[stop - 1]
        return q

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = adapter(args.source)
    grids = {
        "min_jerk": [-1.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
        "smooth_velocity": [
            (10.0, 4.0, 2.5, 0.3),
            (36.0, 12.0, 12.0, 1.0),
            (100.0, 20.0, 20.0, 1.0),
            (324.0, 36.0, 36.0, 0.5),
        ],
    }
    train = [generate(seed, kind) for seed in TRAIN for kind in KINDS]
    test = {kind: [generate(seed, kind) for seed in TEST] for kind in KINDS}
    tests = list(itertools.chain.from_iterable(test.values()))
    doc = {"revision": REVISION, "results": {}}
    for mode, params in grids.items():
        grid = itertools.product([mode], [3, 5, 7], params)
        choices = [dict(setting=cfg, calibration=assess(train, run, cfg)) for cfg in grid]
        best = min(choices, key=lambda row: row["calibration"]["latent_mrad"])["setting"]
        overall = assess(tests, run, best)
        per_kind = {k: assess(trials, run, best) for k, trials in test.items()}
        print(mode, best, overall, flush=True)
        doc["results"][mode] = dict(setting=best, overall=overall, per_kind=per_kind, grid=choices)
    if args.output:
        args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
