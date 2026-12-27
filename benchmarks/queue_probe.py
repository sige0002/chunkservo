"""Compare two equal end-to-end delays on fixed ACT replies and recorded clocks.

This calls LeRobot's replacement queue with explicit ceil(elapsed / period).
It exercises neither policy inpainting nor LeRobot's optional snapshot correction.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig

from chunkservo import DelayComparison

HERE = Path(__file__).parent
FPS = 50


def recordings():
    first = json.loads((HERE / "act-packets.json").read_text())
    yield first
    # Identical model outputs on the four repeats. Store only their clocks.
    for clocks in json.loads((HERE / "act-clocks.json").read_text()):
        trace = deepcopy(first)
        for row, clock in zip(trace["chunks"], clocks, strict=True):
            row["observed_at"], row["now"], row["ready_at"] = clock
        yield trace


def queue_trace(trace):
    queue = ActionQueue(RTCConfig(enabled=True))
    current = torch.tensor(trace["q0"], dtype=torch.float64)
    packets = sorted(trace["chunks"], key=lambda r: r["ready_at"])
    next_packet = nonempty = 0
    out = []
    stop = max(r["observed_at"] + (len(r["positions"]) - 1) / FPS for r in packets)
    for tick in range(math.floor(stop * FPS) + 1):
        while next_packet < len(packets) and packets[next_packet]["ready_at"] <= tick / FPS:
            row = packets[next_packet]
            positions = torch.tensor(row["positions"], dtype=torch.float64)
            delay = math.ceil((row["ready_at"] - row["observed_at"]) * FPS)
            queue.merge(positions, positions, real_delay=delay)
            retained = queue.get_processed_left_over()
            if retained is None or not torch.equal(retained, positions[delay:]):
                raise AssertionError("queue differed from the timestamp-only comparator")
            nonempty += int(len(retained) > 0)
            next_packet += 1
        command = queue.get()
        if command is not None:
            current = command
        out.append(current.numpy())
    if next_packet != len(packets):
        raise ValueError("test window ended before the last packet")
    return np.stack(out), nonempty


def simple_gate(trace):
    # Deliberately limited to this non-overlapping, uniform, long-horizon fixture.
    # This simple script suffices here if the only question is "how many?".
    age = trace["planner"]["max_age"]
    return [
        r["ready_at"] <= (join := math.ceil((r["now"] + r["lead"]) * FPS) / FPS)
        and join <= r["observed_at"] + age
        for r in trace["chunks"]
    ]


def metrics(test):
    changed = test.summary["shifted"]
    accepted = [d["shifted"]["accepted"] for d in test.decisions]
    if simple_gate(test.shifted_trace) != accepted:
        raise AssertionError("revisit the simple age and publication comparator")
    return {
        "accepted": changed["accepted"],
        "reasons": dict(Counter(d["shifted"]["reason"] for d in test.decisions)),
        "lost_s": round(test.summary["lost_coverage"]["seconds"], 6),
        "gained_s": round(test.summary["gained_coverage"]["seconds"], 6),
        "max_delta_rad": round(max(x["peak"] for x in test.summary["position_difference"]), 6),
    }


def run(trace):
    arrival = DelayComparison(trace, arrival_ms=25)
    publish = DelayComparison(trace, publish_ms=25)
    a, count = queue_trace(arrival.shifted_trace)
    b, other = queue_trace(publish.shifted_trace)
    if not np.array_equal(a, b) or count != other:
        raise AssertionError("pair did not have equal queue commands")
    results = {
        "median_receive_ms": round(
            float(np.median([(r["now"] - r["observed_at"]) * 1000 for r in trace["chunks"]])), 3
        ),
        "queue_nonempty": count,
        "queue_equal_ticks": len(a),
        "recorded": metrics(DelayComparison(trace)),
        "arrival": metrics(arrival),
        "publish": metrics(publish),
    }
    return results


if __name__ == "__main__":
    data = {}
    for age in [0.25, 0.35, 0.50]:
        results = []
        for trace in recordings():
            trace["planner"]["max_age"] = age
            results.append(run(trace))
        data[str(age)] = results
    print(json.dumps(data, allow_nan=False, indent=2))
