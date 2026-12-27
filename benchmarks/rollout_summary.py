"""Check the complete paired experiment and print per-condition summaries."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(path, seeds, groups, steps):
    runs = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["method"], row["delay_ticks"])
        seed = row["seed"]
        if seed in runs[key] or not 0 < row["steps"] <= steps:
            raise ValueError(f"duplicate or invalid {path} {key} seed {seed}")
        if row["success"] != (row["peak_reward"] == 4) or (
            not row["success"] and row["steps"] != steps
        ):
            raise ValueError(f"invalid outcome in {path} {key} seed {seed}")
        runs[key][seed] = row
    if set(runs) != groups or any(set(part) != set(seeds) for part in runs.values()):
        raise ValueError(f"incomplete or unexpected groups in {path}")
    return runs


def report(runs):
    print("method  delay_ms  successes  median_peak_command_mrad  median_peak_state_mrad  rejects")
    for (method, delay), rows in runs.items():

        def peak(field, rows=rows):
            return round(1000 * median(r[field] for r in rows.values()), 2)

        print(
            method,
            delay * 20,
            sum(r["success"] for r in rows.values()),
            peak("max_command_step_rad"),
            peak("max_observed_step_rad"),
            sum(r["rejected"] for r in rows.values()),
        )


def paired(runs, a, b, delay=5):
    left, right = runs[(a, delay)], runs[(b, delay)]
    outcomes = [right[i]["success"] - row["success"] for i, row in left.items()]
    smaller = sum(
        right[i]["max_command_step_rad"] < row["max_command_step_rad"] for i, row in left.items()
    )
    print(
        f"{a} -> {b} at {delay * 20} ms",
        f"improved {outcomes.count(1)}, worse {outcomes.count(-1)}, smaller peak step {smaller}",
    )


def main(directory):
    main = read(
        directory / "main.jsonl",
        range(20),
        {("full_chunk", 0)}
        | {(method, delay) for method in ["queue", "spline"] for delay in [0, 5, 10]},
        300,
    )
    methods = {(name, 5) for name in ("queue", "spline", "no_penalty", "queue_90", "spline_90")}
    audit = read(directory / "holdout.jsonl", range(20, 40), methods, 300)
    longer = read(directory / "extended.jsonl", range(20, 40), methods, 400)
    for key, rows in longer.items():
        for seed, row in rows.items():
            fields = (
                "steps",
                "success",
                "peak_reward",
                "max_command_step_rad",
                "max_observed_step_rad",
            )
            if row["first_300"] != {field: audit[key][seed][field] for field in fields}:
                raise ValueError(f"300-tick control did not match {key} seed {seed}")
    print("Main comparison (300 ticks)")
    report(main)
    for delay in [0, 5, 10]:
        paired(main, "queue", "spline", delay)
    for title, results in [
        ("Separate seeds (300 ticks)", audit),
        ("Deadline sensitivity (400 ticks)", longer),
    ]:
        print(title)
        report(results)
        for a, b in [
            ("queue", "spline"),
            ("spline", "no_penalty"),
            ("queue", "queue_90"),
            ("spline", "spline_90"),
            ("queue_90", "spline_90"),
        ]:
            paired(results, a, b)
    print("Command tests on the separate seeds through 300 ticks")
    print("method  episodes_above_v_a_j  first_step_floor_above_0.01  median_floor_rad")
    for (name, _), rows in audit.items():
        above = [
            sum(r["required_peaks"][k] > v for r in rows.values())
            for k, v in [("velocity", 2), ("acceleration", 12), ("jerk", 160)]
        ]
        floors = [x for row in rows.values() for x in row["first_step_floor_rad"]]
        print(
            name,
            above,
            f"{sum(x > 0.01 for x in floors)}/{len(floors)}",
            round(median(floors), 5) if floors else "-",
        )
    print("Additional successes after 300 ticks")
    for key, rows in longer.items():
        extra = [r["steps"] for r in rows.values() if r["success"] and r["steps"] > 300]
        print(key[0], len(extra), "median additional ticks", median(extra) - 300 if extra else "-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "docs/rollouts",
    )
    main(parser.parse_args().directory)
