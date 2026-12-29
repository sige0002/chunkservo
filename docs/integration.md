# Connect a policy to a reference sampler

For a comparison directly on pending positions, including relative actions and sequential deltas, see [the handoff API](handoff.md). The continuous planner below uses absolute positions and software limits.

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

## Select joint columns

Call `joint_positions` on one **postprocessed** action chunk. The axes you select must already contain absolute, unwrapped joint positions in the units of your planner. A tensor cannot tell us whether it contains normalized predictions, Cartesian waypoints, velocities, torques or position commands. Convert using your checkpoint's own transforms and robot convention first. Schedule discrete gripper or mode changes separately.

This complete example maps two joint columns into a different order. The gripper is in the middle. The original clock stays attached to every row.

```python
import numpy as np
from chunkservo import Limits, Planner, joint_positions

planner = Planner([0.0, 0.0], Limits(2.0, 12.0, 160.0), knot_dt=0.02)
t = np.arange(31) / 50
output = {"action": np.stack((-0.1 * t, t > 0.3, 0.2 * t), axis=1)[None]}
q = joint_positions(
    output,
    key="action",
    names=["elbow", "gripper", "shoulder"],
    axes=["shoulder", "elbow"],
)
assert q.shape == (31, 2)
decision = planner.submit(q, observed_at=0.0, now=0.1, period=0.02)
assert decision.accepted and decision.skipped == 5
```

- **Known column indices.** `joint_positions(output, key="action", width=3, axes=[2, 0])` produces the same array. `width` is the expected width **before** selection. Supply the documented width so a changed layout fails early. An unchanged width cannot reveal a silent column swap.
- **Named columns.** Supply the source's ordered labels in `names` and the desired planner order in `axes`. Passing current metadata lets the adapter follow a column reorder. Missing or repeated names raise `ValueError`. Use those same joint names and units for `q0` and all per-axis limits.
- **Exactly one stream.** Accepts `[T, D]` or `[1, T, D]`, including a single row or axis. It never flattens multiple batches, guesses the time axis or squeezes a length-one joint axis. For a dictionary, supply the action `key` explicitly. Larger batches must be split by the caller. A two-dimensional array is always interpreted as time by channels.
- **Validation and copying.** All values must be finite and numeric, including excluded columns. Masked arrays, booleans, out-of-range indices, repeated axes and schema mismatches raise `ValueError` before the planner sees a packet. The result is a detached, independent float64 NumPy matrix. A torch tensor is transferred to the CPU, which may synchronize the device. Read `now` **after** conversion.

### LeRobot ACT and Diffusion

For a checkpoint whose processor supports complete chunks, the integration point is after the policy's prediction and postprocessing. Use the policy's required observation history and input transforms. The following assumes five absolute joint positions and a gripper in the last column.

```python
prediction = policy.predict_action_chunk(prepared_batch)
absolute = postprocessor(prediction)
q = joint_positions(absolute, width=6, axes=range(5))
```

[LeRobot ACT](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py) can predict a longer sequence than it ordinarily executes. [LeRobot Diffusion](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/diffusion/modeling_diffusion.py) uses observation history and returns an action window from its horizon. Inspect both the returned length and what time its first row represents. `select_action` typically returns a **single** action. Some policies use another layout, for example [this time-major TD-MPC case](https://github.com/huggingface/lerobot/issues/4870). An output mapping can carry extra predictions under other keys. Extract and postprocess its action field as required by the [processor contract](https://github.com/huggingface/lerobot/blob/main/docs/source/bring_your_own_policies.mdx).

**Check the horizon for longer predictions.** At 50 Hz, 100 rows starting at the observation span 1.98 s. The default 0.6 s horizon in `free` mode uses the front of that sequence through its final eligible knot. In `target` mode the same full packet gets `endpoint_after_horizon`. If the policy intends a 0.6 s lookahead, pass `q[:31]` at the original row times. This explicitly changes the target to row 30. To target row 99, choose a longer horizon such as `horizon=2.0, knot_dt=0.02` and account for how long the reference could keep moving without an update.

### openpi

The [openpi remote client](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md) returns an `actions` matrix. For a deployment with six joint positions and one gripper per arm, use the full reply as follows.

```python
reply = client.infer(observation)
q = joint_positions(reply, key="actions", width=14, axes=[*range(6), *range(7, 13)])
```

Check the deployed [output transform](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/aloha_policy.py). The example assumes the returned coordinates already match your planner. Send the chunk once with its original observation time. Do not reapply a delta conversion already performed by the server.

### Run the framework checks

From a checkout, run either command in its own environment. `uv` isolates the incompatible NumPy requirements of these two framework versions. The library itself requires neither framework.

```sh
uv run --no-project --python 3.12 --with . --with 'lerobot[diffusion]==0.7.1' python examples/lerobot_policy.py
uv run --no-project --python 3.12 --with . --with 'openpi-client==0.1.2' --with 'typing-extensions>=4.4' python examples/openpi_policy.py
```

The [LeRobot example](../examples/lerobot_policy.py) runs actual ACT and Diffusion models with small random weights on the CPU. It verifies their native output processors against synthetic statistics, selects five columns from `[1, 16, 6]` and checks that four elapsed rows are skipped. The [openpi example](../examples/openpi_policy.py) uses the real WebSocket client with a synthetic reply from a local loopback server. It selects twelve joints from `[31, 14]` and checks that five elapsed rows are skipped. These examples test the interfaces. They make no claim about policy quality. For measured reference behavior on public logs, see [three additional robot layouts](multi-robot.md).

[ACT](https://arxiv.org/abs/2304.13705) and [Diffusion Policy](https://arxiv.org/abs/2303.04137) motivate predicting multiple actions at a time. [Real-Time Chunking](https://arxiv.org/abs/2506.07339) addresses inference delay during generation. Chunkservo takes the resulting positions and schedules their reference curve. If another layer already discarded elapsed rows, preserve the adjusted first-row timestamp.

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

To inspect raw position demands first, use [motion requirements](requirements.md). To compare two schedules for the same trace, see [delay comparison](compare.md).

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

## Time queries

Construct `chunkservo.Timeline(trace_dict)` once per recording. Use `at(t)` for a single time or `window(start, stop, step)` for a regular grid in seconds, including the stop if it falls on the grid. CLI time queries send one JSON object with `axes` and `samples` to stdout and write no report files. `--strict` still considers rejections anywhere in the recording. Use a separate command for `--out`.

- The clock is the trace's planning clock, usually starting at 0. Times before the initial state fail. The final hold continues after the trace.
- The sampler uses the last accepted commit with `ready_at <= t`. Equal-time commits follow file order. `packet` names the published plan, numbered from zero. `last_decision` can name a later rejection. No packet or raw target exists during the initial hold.
- `prefix` means the new plan is published and still following its predecessor through the splice. `tracking` begins at the splice. `holding` is the plan's terminal-hold flag, so a motionless prefix can still have `holding=false`. `age` is seconds since the accepted packet's observation.
- `q`, `v`, `a`, and right-hand `jerk` are the command reference. `raw` interpolates the latest accepted packet's original target rows and clamps outside the packet. This is a debugging overlay. The browser export includes the reference and accepted plan ID. Use Python or the CLI for raw and decision metadata.
- The CSV and top-level `peak_*_fraction` fields use servo ticks. `summary.json` also contains `continuous`, which evaluates all active cubic pieces over the trace, including pieces superseded before the next tick. It checks acceleration and jerk at the interval boundaries and velocity at the boundaries and internal zeros of acceleration. The maxima span all axes after division by the corresponding limits. This calculation describes the planned curve. Motor dynamics, controller interpolation and actual motion are unobserved.
- The timeline retains accepted plans and target rows in memory. A time query bypasses the browser tick-count limit. Long traces still need enough memory to process all packets.

The [short pulse regression](../tests/test_timeline.py) has a 1 ms knot interval and 125 Hz servo clock. The motion starts at 1 ms and ends at 8 ms. The tick peak is zero while continuous peak jerk reaches about 99.999% of the configured limit.
