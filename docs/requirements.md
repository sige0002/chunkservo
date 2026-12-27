# Can a smooth trajectory follow these targets on time?

A wrist target changes by 0.10 rad in 20 ms. Allow 0.01 rad error at each end. It must still move at least 0.08 rad. Any smooth reference tracking both requests needs a peak speed of at least **4 rad/s**. We can get stronger results by considering the same sample in several overlapping time windows.

[Open the 494-row example](https://sige0002.github.io/chunkservo/requirements.html#at=4.8) · [508-episode comparison](extra-tables.md) · [OpenArm input and attribution](../examples/openarm126/NOTICE.md)

## Inputs

Supply a CSV with header `time` and unique joint names, followed by increasing seconds and absolute, unwrapped target positions. Use one continuous episode. Choose a tolerance for the absolute error per joint **at each sample**. Convert relative actions, unwrap angles, undo normalization and exclude discrete channels before analysis. A deployment policy's timestamp convention can differ from the dataset clock.

```sh
python -m pip install 'chunkservo[analysis,tables] @ git+https://github.com/sige0002/chunkservo'
chunkservo requirements examples/targets.csv --tolerance .01
chunkservo requirements examples/openarm126/targets.csv --tolerance .01 \
  --limits 2 12 160 --substeps 4 --bracket --report motion.html
chunkservo verify motion.html --against examples/openarm126/targets.csv --at 10.32
```

The first command on the four-row example also finds required peaks of at least 150 rad/s² and 2,500 rad/s³. The basic installation suffices for CSV windows and for verification. Add `[analysis]` for solving, `[tables]` for local LeRobot v3 input. Reports are new files and contain the selected target values, names, timing and evidence. They need no server. Keep private inputs private.

### Choose only the relevant time range

```sh
chunkservo requirements examples/openarm126/targets.csv --axis right_joint4 \
  --from 4.74 --to 4.86 --tolerance .01 --refine

chunkservo requirements ./openarm --episode 126 --axis right_joint4 \
  --from 4.74 --to 4.86 --tolerance .01 --limits 2 12 160 --bracket --report wrist.html
chunkservo verify wrist.html --against ./openarm --at .0201 --at .07
```

Both interval boundaries are inclusive and relative to the first **source** row. Times and row IDs in the result start at zero within the selection. `time_origin`, `source.first_row` and `source.last_row` map it back. Repeat `--axis` in the desired order. Selecting a window ignores constraints outside that window and gives it free endpoint derivatives.

For a [local LeRobot dataset](https://huggingface.co/docs/lerobot/en/api/datasets), supply its root, episode number and explicit named axes of the `action` vector. The reader expects standard `meta/info.json`, `meta/episodes/chunk-*/file-*.parquet` and `data/chunk-*/file-*.parquet` layout. It checks the episode metadata, count, global and frame indices, action width and timestamps against the nominal frame grid. Timestamp tolerance is the larger of 2 µs and two floating-point spacings. The analysis uses `frame_index / fps`. For a different clock supply CSV timestamps. No image, state or model access is needed. A channel name alone cannot tell us whether its values are absolute positions.

## Read the result

| Option | Evidence |
| --- | --- |
| Default | Lower bounds for each derivative, with axis, source window and stride |
| `--all-strides` | All integer row spacings, quadratic cost |
| `--refine` | A shared sequence of sample positions within each derivative order |
| `--limits V A J` | Joint lower bound on unavoidable per-axis position error and a necessary uniform time multiplier |
| `--substeps 4` | Add three unknown positions between each pair for the joint error search |
| `--bracket` | Also refine and construct a sufficient time multiplier and checked cubic. Needs limits and positive tolerance. |
| `--json` | Full precision including linear combinations and optional curve controls |
| `--strict` | With limits, return 3 for a proved conflict. Input and calculation errors return 2. |

A lower bound above the requested budget rules it out. A zero lower bound is inconclusive. On the original clock, `time_scale.conflict` means incompatible, `curve.time_scale <= 1` means the checked motion can use that clock, and other results leave the decision open. A solver failure does not establish infeasibility. A successful exit alone does not establish feasibility.

**Scope.** Scale every time interval by the same positive factor. Derivatives are bounded in absolute value, in the input units per second, second squared and second cubed. The reference has continuous acceleration and bounded jerk almost everywhere. Jerk can jump at knots. Velocity and acceleration are free at both ends. There are no requirements on tracking between targets, rest at endpoints, collisions, joint position or torque. The actual arm, grippers and task may be incompatible with a checked reference. A different time allocation across rows can give a different answer. Check the [online planner](integration.md) separately for a prescribed starting state and a scheduled hold.

## What seven rows tell us

In [Anvil OpenArm episode 126](../examples/openarm126/targets.csv), the strongest jerk requirement from equally spaced windows on `right_joint4` is 135.19. It is below the example cap of 160. Look at rows 237–243 between 4.74 and 4.86 s. Multiply those targets by `[-1, 3, 0, -7, 6, 0, -1]` and add. The result is approximately 0.232504725. Sample errors of ±0.01 can subtract at most $18 \times 0.01$. The true sum must remain at least 0.0525047.

This sum on the tracked positions $x$ is also $\Delta^3 x_{237} - 3\Delta^3 x_{239} - \Delta^3 x_{240}$. If jerk were at most 160, its magnitude could be at most $5 \times 160 \times 0.02^3 = 0.0064$. That contradicts the lower bound. The required jerk is at least **1,312.61**. The whole 9.86 s trace needs a duration of at least **19.8861 s**. We constructed a curve at approximately **21.1940131 s**. The interval in between remains unresolved.

## How the checks work

1. For equally spaced points separated by time $h$, a necessary peak derivative of order $k$ is $\max(0,|\Delta^k q|-2^k\epsilon)/h^k$. For irregular clocks use $k!$ times a [divided difference](https://dlmf.nist.gov/3.3#iii). The result is bounded by the peak derivative, including for a piecewise cubic with continuous acceleration, by integrating the derivative across the pieces. We propagate interval endpoints outward. The default takes each starting row at strides 1, 2, 3, 4, 8, 16 and so on, plus the widest integer stride per order.
2. Each overlapping window needs the **same** tracked value at a shared sample. Linear programs search for informative signed sums of adjacent difference constraints. For one derivative, minimize the maximum required magnitude. For joint caps, minimize a common sample error per axis. Extra substeps use unknown positions. Their distance from a nearest true sample is bounded by speed times elapsed time. No interpolation of the observed values is assumed.
3. Each term specifies `[order, starting node, signed weight]`. Expand all terms into coefficients on positions before charging the error allowance. Cancellation between terms matters. Collect the speed, acceleration and jerk costs as $B_1,B_2,B_3$. The absolute observed sum less sample uncertainty must be at most $B_1s+B_2s^2+B_3s^3$ at time factor $s$. This inequality works for any finite weights. The solver only proposes weights. The checker recomputes the inequality with rational arithmetic and rounds the lower bound down. `strict_lower` marks cases where equality at the stored factor is excluded. For example, a factor can round down to exactly one yet still exclude the original clock.
4. To obtain a sufficient duration, search for a cubic B-spline with knots at the samples and three extra knots on either side using the nearest spacing. We bound derivative control points during the search. Near a guessed factor $g$, using $1+ku$ in place of $(1+u)^k$ for factor $g(1+u)$ gives a conservative linear problem. We can recenter once. Constant or affine fits handle simple cases. An interpolating natural spline is a fallback. The search can miss tighter durations.
5. Recompute the sampled errors and derivative extrema directly from the control positions. Acceleration is linear on each span and jerk is constant. Also check each interior zero of acceleration for a speed extremum. The sufficient multiplier is the maximum of $(\mathrm{peak}_k / \mathrm{cap}_k)^{1/k}$, rounded up. For a constant curve we report the input clock. The published upper duration rounds up to a representable number of seconds.

**Precision.** Exact checks refer to the parsed binary64 quantities. A decimal equality such as 0.10 rad minus two allowances of 0.01 over 0.02 s can move just above 4 rad/s in binary64. Budget for measurement and clock uncertainty explicitly. CSV timestamp origins are subtracted as decimal fractions before conversion. Equally spaced CSV data uses one period. For Python use `period` when it defines the clock. For irregular times, pass relative seconds with adequate precision.

## Check a report and sample the curve

The `verify` command reads the embedded JSON without running HTML or JavaScript. It checks the listed window inequalities, the LP terms, time bounds and any curve's sampled errors and derivative peaks. It does not authenticate the document, user-supplied units, visual overlay or the completeness of a search. Use `--against` to compare the selected input names, values and times with your data. Inspect the chosen axes, time range, caps and tolerance too.

`--at` uses seconds since the start of the **constructed upper-duration curve**. Repeated requests evaluate de Boor's recurrence on the clock spanning the reported duration. At internal knots derivatives use the interval to the right, and at the terminal point the last interval. The interactive chart uses original times and shows the corresponding scaled time by row.

```python
import numpy as np
from chunkservo import Limits, checked_spline, motion_requirements, verify_curve

q = np.loadtxt("examples/openarm126/targets.csv", delimiter=",", skiprows=1)[:, 1:]
options = dict(period=0.02, tolerance=0.01, limits=Limits(2, 12, 160))
r = motion_requirements(q, **options, bracket=True, substeps=4)
print(r["time_scale"], verify_curve(q, r["curve"], **options))
spline = checked_spline(q, r["curve"], **options)
print(spline(10.32), spline(10.32, 1))
print(spline.t[3:-3])  # scaled sample times
```

Use `verify_bound` or `verify_time_scale` with an individual `refined` or `tracking_error` entry and the same input arguments for an independent numeric check. `check_report("motion.html", against="targets.csv", at=[10.32])` checks the combined evidence. `checked_spline` returns an approximate floating-point SciPy evaluator for offline replay, with extrapolation disabled. No hardware commands are issued.

[Independent rational tests](../examples/exact_check.py) · [Comparison protocol and all episodes](extra-tables.md) · [Scope of the delayed handoff check](compare.md#can-smoothing-alone-remove-a-miss)
