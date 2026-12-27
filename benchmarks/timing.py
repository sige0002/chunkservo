"""Planning and Python sampling microbenchmark. No real-time guarantees."""

from __future__ import annotations

import argparse
import platform
from collections import Counter
from time import perf_counter_ns

import numpy as np

from chunkservo import Limits, Planner


def run(axes: int, packets: int):
    rng = np.random.default_rng(2026)
    controller = Planner(np.zeros(axes), Limits(2.0, 12.0, 160.0, -2.0, 2.0), knot_dt=0.02)
    frequency = rng.uniform(2.0, 4.0, axes)
    phase = rng.uniform(-np.pi, np.pi, axes)
    durations, sampling = [], []
    counts = Counter()
    for k in range(packets + 50):
        observed = k / 5.0
        times = observed + np.arange(31) / 50.0
        now = observed + rng.uniform(0.032, 0.144)
        q = 0.3 * np.sin(times[:, None] * frequency + phase) + rng.normal(0.0, 0.015, (31, axes))
        start = perf_counter_ns()
        update = controller.submit(q, observed_at=observed, now=now, times=times, lead=0.005)
        elapsed = perf_counter_ns() - start
        if k >= 50:
            counts[update.reason] += 1
            durations.append(elapsed / 1e3)
        for sample_at in now + np.arange(10) / 125.0:
            start = perf_counter_ns()
            controller.sample(sample_at)
            elapsed = perf_counter_ns() - start
            if k >= 50:
                sampling.append(elapsed / 1e3)
    print(f"{axes} axes, {dict(counts)}")
    for label, values in [("plan", durations), ("Python sample", sampling)]:
        quantiles = np.percentile(values, [50, 95, 99, 100])
        print(label, "median/p95/p99/max (us)", quantiles.round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=int, default=1000)
    args = parser.parse_args()
    if args.packets <= 0:
        parser.error("packets must be positive")
    print(platform.machine(), platform.python_version())
    for axes in (6, 14):
        run(axes, args.packets)
