# Connect a policy to a reference sampler

A planner owns one fixed joint order and one clock. Start it while the reference is stationary, with `q0` set to that reference. For two arms, concatenate the joint targets into one row per time. Both arms then share one splice and one resting time. A failed axis rejects the whole candidate.

## Input contract

| Input | Meaning |
| --- | --- |
| `positions` | A finite matrix of shape `(rows, joints)`, using the same joint order and units as `q0`. Use absolute, unwrapped positions. |
| `observed_at` | Original observation time, in seconds on a monotonic clock. Preserve it through inference, queues and network transport. |
| `now` | Current time on the same clock. Prefer elapsed seconds from a recent common epoch. |
| `period` | Positive interval between action rows. Row zero is due at `observed_at` unless `first_at` specifies another absolute time. |
| `times` | Absolute, strictly increasing waypoint times. Use this instead of `period` and `first_at` for nonuniform spacing. |
| `lead` | Time budget between preparation and publication. The splice rounds up to a knot. Default 0 for logical replay. |

For a model whose row zero describes the first *future* action at 50 Hz, pass `period=0.02, first_at=observed_at + 0.02`. Passing an already shortened queue without its adjusted `first_at` drops the prefix twice. If each camera or inference worker uses its own clock, convert timestamps to a common timeline before submitting. Preserve the original observation time even if a transport retries.

Use the joint columns after denormalization. For a single prediction shaped `(1, T, D)`, remove only the batch dimension. Convert Cartesian or relative actions using the same frame, scaling and reference pose as training before passing them here. Do not smooth a binary gripper or a quaternion as if its components were independent joints.

## Choose the reference contract

| Setting | Default | Role |
| --- | ---: | --- |
| `Limits(velocity, acceleration, jerk)` | required | Positive scalar or per-axis command preferences in joint units per s, s² and s³. |
| `Limits(lower=..., upper=...)` | omitted | Optional position bounds. Leave unlimited sides unspecified. |
| `knot_dt` | 0.025 s | Spacing of spline knots. The sampler can run faster. Start near the policy interval, e.g. 0.02 s at 50 Hz. |
| `horizon` | 0.6 s | Maximum time from observation to terminal hold. Use 3–128 knots. |
| `max_age` | 0.25 s | Maximum age of the observation at the splice. This differs from the expiry of the whole chunk. |
| `smoothness` | 64 | Relative penalty on third control differences. Higher values trade tracking for gentler changes. The same value behaves differently if the knot spacing changes. |
| `max_error` | omitted | Optional positive scalar or per-axis maximum absolute error at retained waypoint times. |
| `start_time` | 0 s | Epoch of the initial hold and the knot grid. |

The derivative inputs specify desired reference behavior. They do not identify the machine's limits. Start with offline replays and compare updates, error and jerk against your existing controller. A stationary hold is a valid output if all packets fail. Monitor acceptance alongside the motion metrics.

## Inference worker and sampler

```python
import time
from chunkservo import Limits, Planner

epoch = time.monotonic()


def clock():
    return time.monotonic() - epoch


planner = Planner([0.0, 0.0], Limits(2.0, 12.0, 160.0), knot_dt=0.02)


def on_packet(q, observation_time):
    candidate = planner.prepare(
        q, observed_at=observation_time, now=clock(), period=0.02, lead=0.010
    )
    decision = planner.commit(candidate, now=clock())
    return decision


def reference_at_tick():
    return planner.sample(clock())
```

The worker runs the QPs outside the publication lock. `commit` compares the active snapshot with the candidate's parent. If any other worker has published in the meantime, the candidate is superseded. A completion later than its splice also fails. For deterministic offline traces, `submit` uses the same logical time for preparation and publication. It cannot detect delays incurred inside the solve.

The sample contains `q`, `v`, `a`, `jerk` and `holding`. The latter marks the constant tail. A stationary segment inside an active curve can also have zero speed. Queries before the current snapshot's `start` raise an error. Keep the earlier snapshot for retrospective queries. Read `planner.plan` once to sample the same immutable curve at multiple times, including `plan.positions(times)`. Sampling is a query and does not advance a watermark. Callers must supply truthful current times and maintain a monotonic execution order.

`planner.request_by(latency=0.1, lead=0.01, overlap=0.08)` returns a suggested observation time. It subtracts latency, publication budget, overlap and one knot of rounding margin from the active hold time. If the answer is in the past, request a new observation now. This estimate assumes enough remaining rows in the next packet. It cannot guarantee admission.

## Interpret a decision

| Reason | Behavior |
| --- | --- |
| `accepted` | A new snapshot is active. Its prefix matches the previously published command through the splice. |
| `out_of_order`, `stale` | A newer or equal observation already won, or the proposal is too old at the splice. |
| `expired`, `short_horizon`, `no_waypoints` | No usable future interval. Check the row clock, age, lead and horizon. |
| `superseded`, `late_commit`, `time_reversal` | Another publication intervened, publication missed the splice or the supplied clock moved backwards. |
| `endpoint_after_horizon` | The last requested position is outside the target-mode horizon. Increase the horizon or send a shorter packet. |
| `endpoint_error` | At least one joint missed its terminal budget. The previous plan remains active. |
| `tracking_error` | At least one retained waypoint exceeded the requested error. Inspect `peak_error`. |
| `solve_failed`, `numerics`, `time_precision`, `envelope_failed` | The optimization, scaling, time representation or independent control-point check failed. |

Any rejection preserves the previous curve and its hold, including its remaining motion. Invalid types, dimensions or impossible input timestamps raise `ValueError`. The library cannot detect a lost actuator, a moved arm or a broken sensor. After resets, reconcile actual and commanded state externally before initializing another stationary plan.

## C++17 sampler

From a clone with Chunkservo installed, compile and run the [native example](../examples/sample.cpp).

```sh
c++ -std=c++17 -O2 -I"$(chunkservo include)" examples/sample.cpp -o sample
python examples/native.py | ./sample
```

The C++ sampler needs only [one header](../src/chunkservo/include/chunkservo/plan.hpp). It has fixed capacity and allocates no heap memory. The example uses text for inspection. In an application, transfer `plan.origin`, `plan.knot_dt`, `plan.first`, and `plan.controls` as contiguous row-major doubles. Pass the **total double count** to `assign`. The template argument `Axes` must equal the number of columns. The default capacity is 256 spans plus three controls.

The caller owns buffer lifetimes and synchronization. Prepare a separate buffer, check `assign` and install a whole snapshot before its splice. Do not write a plan concurrently with its reader. Reject stale or late transfers at the consumer. The zero-allocation sampler handles trusted, already validated coefficients. Its basic size and hold checks cannot verify provenance, plan order or continuity across arbitrary inputs. No part of the Python handoff supplies hard real-time scheduling.

## Replay a trace

```sh
chunkservo demo --out example
chunkservo replay example/trace.json --out audit --strict
```

The demo intentionally rejects three packets. The strict replay writes its report and returns 3. Successful processing without the strict condition returns 0. Invalid inputs or write failures return 2. Use a fresh output directory. Each run writes `reference.csv`, `updates.json`, `summary.json` and `report.html`. The CSV uses zero-based column suffixes in input joint order.

An example with a nonuniform schedule follows. `ready_at` is the completion time. It defaults to `now`. The replay interleaves preparation and completion events, preserving file order for simultaneous events. The optional `planner` object accepts the settings above.

```json
{
  "q0": [0.0],
  "axes": ["elbow"],
  "hz": 125,
  "limits": {"velocity": 2.0, "acceleration": 12.0, "jerk": 160.0},
  "planner": {"knot_dt": 0.02},
  "chunks": [
    {
      "observed_at": 0.0,
      "now": 0.048,
      "ready_at": 0.052,
      "lead": 0.01,
      "times": [0.0, 0.08, 0.19, 0.35, 0.5],
      "positions": [[0.0], [0.01], [0.06], [0.15], [0.2]]
    }
  ]
}
```

The raw overlay linearly interpolates the most recently accepted original packet, including the prefix before the splice, and holds its last row. The planned reference uses retained rows only. Samples are on the replay clock. Their maxima can miss intersample extrema. Inspect `plan.envelope()` for full-curve bounds.

## Terminal positions

Set `terminal="target"` in Python or `"terminal": "target"` inside the JSON planner object. Add `max_endpoint_error` as a scalar or a list in the axes' own position units. A tolerance of zero requires exact equality. Leave the tolerance out for best effort. With `terminal="free"` (the default), no endpoint equality is requested and a terminal budget is invalid.

`endpoint_error` on a candidate, update or JSON record is the absolute per-axis residual of the proposed hold against the final retained row. A missing value means no residual was available. On rejection the residual belongs to the discarded proposal. The update's `rest_at` belongs to the still-active plan. `max_error` independently checks every retained row. Either gate can reject a packet.
