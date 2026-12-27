"""Aggregate independent-task replays produced by examples/endpoints.py."""

import json
import sys
from pathlib import Path

from endpoints import SOURCES, summarize


def main(folder: Path):
    pooled = {}
    results = {}
    for task in SOURCES:
        rows = json.loads((folder / f"{task}.json").read_text())
        scores = {}
        for method, entries in rows.items():
            expected = SOURCES[task][3] - (15 if task == "cabinet" else 0)
            if len(entries) != expected:
                raise ValueError(f"incomplete {task} results")
            scores[method] = summarize(entries)
            if task != "cabinet":
                group = pooled.setdefault(method, {})
                group.update({(task, k): v for k, v in entries.items()})
        results[task] = scores
    results["transfer"] = {m: summarize(n) for m, n in pooled.items()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
