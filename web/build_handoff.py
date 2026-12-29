"""Build the standalone handoff viewer from stored ACT and simulator records."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from chunkservo import handoff

ROOT = Path(__file__).resolve().parents[1]


def build():
    src = ROOT / "benchmarks"
    doc = json.loads((src / "act-packets.json").read_text())
    predictions = [np.array(row["positions"]) for row in doc["chunks"]]
    events = []
    for i in range(1, len(predictions)):
        old, new = predictions[i - 1], predictions[i]
        history, queued = old[27:30], old[30:]
        event = dict(tick=i * 25 + 5, past=history, new=new[5:13])
        for blend in ("linear", "quintic", "equal"):
            r = handoff(history, queued, new, skip=5, steps=5, blend=blend)
            event[blend] = dict(
                original=r.baseline[:5],
                revised=r.commands[:5],
                fallback=r.fallback_axes,
            )
        events.append(event)
    rollouts = [
        json.loads(line) for line in (src / "handoff/trials.jsonl").read_text().splitlines()
    ]
    keys = [(row["seed"], row["stride"], row["refine"]) for row in rollouts]
    if keys != list(product(range(20, 40), (25, 90), (False, True))):
        raise ValueError("expected all 80 paired simulator outcomes")
    payload = json.dumps(
        dict(axes=doc["axes"], cases=events, trials=rollouts),
        default=lambda a: a.tolist(),
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("handoff.html").read_text()
    (ROOT / "docs/handoff.html").write_text(template.replace("<!-- DATA -->", payload))


if __name__ == "__main__":
    build()
