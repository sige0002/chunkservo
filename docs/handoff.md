# Inspect a handoff before replacing an action queue

[Try 15 recorded ACT switches](https://sige0002.github.io/chunkservo/handoff.html) · [Reproduce the tests](../benchmarks/handoff/README.md) · [Source](../src/chunkservo/handoff.py) · [日本語](ja.md)

Use this when a delayed prediction changes an already planned position. You have a few sent commands, the pending commands and a new prediction. The question is how much of the old plan to keep. The answer uses arrays on the action clock. No robot description, motor parameters, training loop, dataset reader or live robot is needed.

Start with a **shadow comparison**. Keep the original queue in charge and inspect the candidate offline. A locally smoother command can change the next image and make the policy fail. [Seed 35](https://sige0002.github.io/chunkservo/handoff.html#seed=35&stride=90) lost a simulated success.

## At the policy boundary

Install with `python -m pip install git+https://github.com/sige0002/chunkservo`. All three arrays can be lists, NumPy arrays or dense PyTorch tensors in `[T,D]` or `[1,T,D]` order. The functions detach tensors, copy them to the CPU and return independent NumPy arrays. A device transfer can block.

```python
import numpy as np
from chunkservo import handoff

# Example with two position channels and one discrete gripper.
sent = np.array([[0.00, 0.05, 0], [0.01, 0.05, 0], [0.02, 0.05, 0]])
pending = np.repeat([[0.03, 0.05, 0]], 6, axis=0)
prediction = np.repeat([[0.15, 0.02, 1]], 12, axis=0)
r = handoff(
    sent, pending, prediction, skip=2, steps=5, axes=[0, 1], dtype=np.float32, limit_rms_d3=True
)

print(r.commands.shape)  # (10, 3), no added ticks
print(r.before.peaks, r.after.peaks)
print(r.after.peak_rows + r.skipped)  # original prediction row numbers
print(r.fallback_axes)  # source columns with a block or axis fallback
assert np.all(r.commands[:, 2] == 1)
assert np.all(r.commands[5:] == r.targets[5:])
```

- **History** ends with the last committed command. Supply up to three positions for full boundary checks. Longer histories use their final three. A single vector is allowed. Missing positions are never inferred.
- **Queued** starts on the next tick. Use the pending absolute suffix in that same coordinate system. Only combine predictions for the same task, clock and reference frame. Discard old, expired or incompatible results in your own queue manager.
- **Actions** contains a complete denormalized incoming prediction. `skip` is the index due on that next tick. For example, if five old commands have already been committed since the observation and row zero was due at the observation, `skip=5`. If your runtime already trimmed the array, decode any sequential deltas before it trims and pass `skip=0` on the aligned absolute suffix. Skipping an entire chunk raises `ValueError`.
- **Steps** limits the editable overlap, default 5. The actual length is the shortest of this request, the pending suffix and the remaining new chunk. The rest of the new chunk is copied unchanged. Include at least three extra new targets to measure the transition back to raw predictions. A short chunk may end inside the editable window.
- **Axes** gives zero-based continuous position columns, default all. Use unwrapped angles or linear coordinates in consistent units. Unselected columns come straight from the incoming targets. Exclude grippers, discrete commands, rotations on a manifold and any channels that must follow their own dynamics.
- **Blend** defines the existing proposal to compare against. `linear` uses incoming weights `i/(n+1)` for ticks 1 through n. `equal` uses 0.5. `quintic` uses the smoothstep polynomial `10u³ − 15u⁴ + 6u⁵` at those linear weights.

If you have only one prediction and no overlap, use [the motion requirements](requirements.md) to examine a single sequence. A queue replacement needs two sources of positions.

## Keep your existing blend

```python
from chunkservo import refine_handoff

# Example reuse of a previously computed, aligned position sequence.
candidate = refine_handoff(
    sent, r.baseline[:5], r.targets, axes=[0, 1], dtype=np.float32, limit_rms_d3=True
)
assert np.array_equal(candidate.commands, r.commands)
```

The second argument contains **only the editable prefix**. Its first row and the first target refer to the same next tick. Unselected columns keep this proposal throughout that prefix. All remaining rows come from the target array. If your current blend also modifies later rows, include them in the proposal or preserve that suffix explicitly. Provide absolute coordinates here.

The [closed-loop benchmark](../benchmarks/handoff/simulate.py) passes the actual LeRobot queue after aligned blending. The [Open-RAIL check](../benchmarks/handoff/evaluate.py) uses a minimum-jerk proposal. The [duration comparison](../benchmarks/handoff/duration.md) shows how counting samples or elapsed intervals changes the measured gains. The revision applies only to position samples. **Recompute any dependent velocity, acceleration or controller state** before considering a different position sequence. Never substitute an edited prefix into a time-parameterized trajectory while keeping old derivatives or protection decisions.

The library has no ownership of your queue. Atomically check its cursor, generation, task, age and timing again before any publication. If the queue moved during computation, discard the stale comparison. These functions make no deadline or thread scheduling guarantees.

## Relative and incremental actions

A fixed offset and a per-tick increment mean different things. [LeRobot documents both conventions](https://github.com/huggingface/lerobot/blob/main/docs/source/action_representations.mdx). Supply the full-width state **at observation time**, in action order. Use the same anchor for the entire prediction.

```python
from chunkservo import decode_actions

values = [[1, 0], [2, 1], [3, 1]]
# Column 1 is an absolute gripper value in both examples.
relative = decode_actions(values, mode="relative", anchor=[10, 0], axes=[0])
delta = decode_actions(values, mode="delta", anchor=[10, 0], axes=[0])
print(relative[:, 0])  # [11. 12. 13.]
print(delta[:, 0])  # [11. 13. 16.]
```

Pass `mode`, `anchor` and `axes` directly to `handoff` for the same conversion. It decodes **before skipping** so the elapsed increments count. When your policy postprocessor already returns absolute values, keep `mode="absolute"` and omit the anchor. Do not decode twice. For mixed position conventions, decode the groups separately before combining them. Output units, channel order and representation come from the caller. Normalized model tokens, torque, velocity, quaternions and arbitrary Cartesian pose updates require their own decoding.

## What is checked

For a fixed history, original proposal and target array, each selected scalar stays between the proposed value and the incoming target at that tick. Different axes can move by different fractions. The result can change a multi-joint path or bimanual coordination. Collisions, grasps and rigid transforms are outside this check.

**Separate axis checks do not cap simultaneous motion.** In the [6Δt comparison](../benchmarks/handoff/rms.md), the largest Euclidean length of the 14-axis Δ³ vector at a single tick rose by more than 1% on 39 of 188 OpenArm switches with the option. A set of joints can peak together. Avoid pooling angles, translations or differently scaled coordinates without a task-specific metric. Check coordinated motion explicitly when it matters.

Even one axis can reverse direction. With a zero history and queue, constant unit targets and five editable rows of equal blending, the optional mode gives approximately `[0.5, 0.961, 1, 0.976, 0.982, 1, …]`. Neither monotonicity nor total travel is constrained.

`before` and `after` report the following in **axes order**.

| Field | Meaning |
| --- | --- |
| `peaks[k-1,j]` | Largest magnitude of the order-k forward difference touching an editable row on axis j |
| `peak_rows[k-1,j]` | Final row of the first maximizing difference, counting the next command as zero |
| `rmse[j]` | RMS distance to the incoming target over the editable prefix |
| `rms_d3[j]` | RMS of all third differences touching the prefix, or `None` for the whole field with fewer than four positions |

Differences extend into the fixed history and up to three unchanged future rows. Only orders 1 through 3 with enough samples are returned. A difference uses positions per tick to that power. Divide by the action period raised to that power for a scaled finite difference. These measurements cannot bound continuous speed, acceleration or jerk. The peak criterion applies over the window for each axis. A single tick or, by default, RMS third difference can still get worse. The [viewer](https://sige0002.github.io/chunkservo/handoff.html) shows the default and has buttons for ties and higher RMS.

By default the comparison and returned arrays use float64. For a float32 queue, pass `dtype=np.float32`. The library rounds history, proposal and targets to that format, optimizes in float64, rounds revised positions and compares the stored coordinates using float64 subtraction. A late cast can change a tight result. On 427 transitions from the SO recordings, casting a float64 result afterwards raised at least one axis peak in 116 cases. The largest increase was 0.00001526 in the corresponding native finite-difference units. With the explicit float32 check, no peak grew. This does not account for any further interpolation, quantization, scaling or downstream filtering.

## Limit RMS third differences on every selected axis

For new integrations we recommend starting with `limit_rms_d3=True` on `handoff` or `refine_handoff`. The default remains `False` for compatibility. The option checks many moderate changes as well as the single largest one. The reference is the original blend. Each axis has its own budget. A reduction on one joint cannot pay for an increase on another. This can leave the result farther from the prediction than the default would. [Compare the two modes on ACT switches](../benchmarks/handoff/rms.md)

The option also retries small edits if rounding would cause an entire axis to revert. In a [numerical sensitivity check](../benchmarks/handoff/sensitivity.md), perturbing each blended position by one representable value toward its target changed which axes reverted in 785 of 2,460 comparisons by default and 2 with the option. Neither mode guarantees continuity. Use the actual queue precision and monitor the returned commands, especially when working close to a peak.

```python
from chunkservo import refine_handoff

h = [[0], [0], [0]]
b = [[-1], [0], [0]]
y = [[-1], [0], [1], [0], [0], [0]]
result = refine_handoff(h, b, y, limit_rms_d3=True)
print(result.commands[2, 0])  # about 0.475
print(result.before.rms_d3, result.after.rms_d3)  # about 1.826 and 1.771
```

The last editable position could move all the way from 0 to 1 without increasing any peak. That would raise the sum of squared third differences from 20 to 28. The optional mode moves partway and reduces the sum to about 18.81. Both modes include the two seams. With fewer than four positions in total there is no third difference to constrain, so the option has no effect.

## Computation

For one axis let p be the proposed prefix, y the incoming targets and s the largest absolute difference between them. The adjusted position is p + s z. Each correction z stays between zero and the corresponding component of (y − p) / s, regardless of sign. The history and trailing targets stay fixed.

Let bₖ be the original order-k peak. The QP bounds every relevant absolute order-k difference by bₖ tₖ with 0 ≤ tₖ ≤ 1. It minimizes

```text
mean((z − (y − p) / s)²) + sum(tₖ + 0.0005 tₖ²)
```

The first term rewards closeness to the new prediction. Each additional term rewards lowering one peak. [DAQP](https://github.com/darnstrom/daqp) solves the small dense problem independently per axis. A first attempt reserves a fraction 1e−7 on the peak bounds for rounding. If unsuccessful, the solver retries with the original caps. Identical coordinates need no solve. An axis with zero peak or a ratio bₖ/s outside (1e−6, 1e6) keeps the original block. Prefixes longer than 32 ticks use consecutive blocks, each checked against its neighbors. No global optimum is claimed.

With `limit_rms_d3=True`, the QP adds the ratio of candidate to original squared third-difference sums to the objective. Normalized corrections within the primal tolerance of zero (1e−10) are set to zero. Other corrections move inward by a fraction 1e−10. Let a be this block's original third differences and v their change under that correction. At fraction u of the correction, the squared sum changes by `u (2 a·v + u v·v)`. If the full step increases it, shorten the correction to `max(0, −2 a·v / (v·v))` times `1 − 1e−7`. Any two points that meet the position and peak constraints also meet them along their line segment in exact arithmetic. This search can miss a better direction.

A separate calculation remeasures the whole adjusted window after rounding. An increase in a checked peak or per-axis prediction RMSE rejects that axis. In the optional mode a changed axis must lower the squared Δ³ sum by more than 64 times float64 machine epsilon relative to its original value. RMS Δ³ must also decrease by more than the same fraction of the largest absolute position in the two checked paths. This second margin helps when successive subtractions nearly cancel. A common power-of-two scale on both paths avoids squaring large or tiny magnitudes directly. Near ties can revert. These are numerical checks in float64.

On rejection the default restores the original axis. With the option and at least one Δ³, first try moving each rejected sample one representable value back toward its proposal. If that fails, shorten that axis's original rounded correction by up to 8 and then 64 times the queue precision's machine epsilon times the largest absolute changed coordinate, measured in maximum absolute distance. Each attempt stays between the candidate and proposal. Recheck all criteria after rounding each attempt. Restore the original axis if they all fail.

`fallback_axes` lists original column numbers with any block fallback or whole-axis reversion. A fallback can be a numerical issue, a degenerate window, a rounding effect or a direction that violates a budget for every positive step. An unchanged result can also be the best answer under the given budgets.

A bad prediction can be made easier to follow. This package does not establish whether the predicted motion is sensible, executable or safe.
