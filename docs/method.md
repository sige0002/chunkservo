# How a packet becomes a bounded curve

## Time first

Every accepted plan is a uniform cubic B-spline on one shared grid. The policy period, knot spacing and servo period may all differ. For a packet arriving at time `now`, reserve `lead` seconds and round up to the next grid point. This is the **splice**. Round the earlier of the last requested waypoint time and `observed_at + horizon` down to the grid. This is the **terminal knot**.

In default free mode, only rows in this closed interval influence the optimization. If fewer than three spans remain or there are no rows inside it, the old curve remains active. Splice scheduling, regular-period rows at either cutoff, age and publication comparisons treat differences of up to four floating-point units (capped at 1 ps) as equal. The terminal deadline rounds down conservatively. A represented expiry just before a knot can cost another interval. Keep timestamps close to a common origin and use matching grid rates for intentional alignment.

Interpolate the retained positions to knots. If the first retained row is later than the splice, begin interpolation at the old curve's splice position. If no retained target lies exactly on the terminal knot, extend the last retained target to that knot. A trajectory with isolated short events may lose them during resampling. Use the per-waypoint error gate for critical joint targets.

## Representation

For one joint and `n` spans of duration `h`, let `P[0:n+3]` be the controls. On span `i`, `u` runs from 0 to 1. Define the three adjacent differences as `d, e, f`. Evaluate

```text
D = e - d
J = f - 2 e + d
q = P[i+1] + D/6 + (d+e)u/2 + Du²/2 + Ju³/6
v = ((d+e)/2 + Du + Ju²/2) / h
a = (D + Ju) / h²
j = J / h³
```

The first three controls at the splice come from the previous curve, extending the previous terminal point if needed. The equations at `u = 0` use exactly those controls for position, velocity and acceleration. Changing the fourth point changes jerk. Together with the unchanged prefix this gives C² continuity, including a replacement that arrives before an earlier scheduled splice.

The final three controls are the same free position. At the terminal knot the reference has zero velocity and acceleration. Keeping that position forever preserves C² continuity. Jerk can jump at a knot. `sample` returns the right-hand value, including zero at and after the final knot.

## What the optimizer solves

Denote the forward difference matrix of order r by `Δʳ`. At knot i the position is the weighted sum of the three neighboring controls, with weights 1/6, 4/6 and 1/6. Call that operator B. Each axis independently minimizes

```text
|| B P - targets ||² + smoothness × || Δ³ P ||²
```

subject to the inherited and repeated controls, optional lower and upper position limits on each control and

```text
|Δ P|  ≤ h   × velocity
|Δ² P| ≤ h²  × acceleration
|Δ³ P| ≤ h³  × jerk
```

The third-difference penalty is in raw control units. To approximate a fixed integral jerk penalty under a changed grid, scale the weight by `(old_h / new_h)⁶` and retest tracking. This heuristic can be poor on short horizons and active constraints.

The [implementation](../src/chunkservo/_fit.py) eliminates fixed and repeated controls, leaving `n - 2` variables per joint. The position term has full column rank on these variables. If every free knot value of a zero-residual perturbation vanishes, consecutive three-point sums starting at the fixed prefix force each successive free variable to vanish. This gives a strictly convex objective even with zero smoothing. Feasibility can fail, for example when a new chunk requests a much earlier hold from a moving state.

[DAQP](https://github.com/darnstrom/daqp) solves each box-constrained QP. For conditioning, subtract the third inherited control and divide by the smallest permitted change of the three derivative orders. The planner rejects extreme normalized target magnitudes above 10⁹. It reserves a relative margin of 10⁻⁵ on new derivative constraints. It clips active position bounds after reconstruction and independently rechecks the full control array. One failed axis rejects the whole update.

## Why the bounds cover the interval

A uniform cubic B-spline is a convex combination of position controls at each time. Its first derivative is a quadratic B-spline over first differences divided by h. The second derivative linearly interpolates second differences divided by h². The third is the piecewise constant third difference divided by h³. This makes each bound sufficient over the full interval in exact arithmetic, including the one-sided derivative limits at knots. [Continuous Trajectory Optimization via B-splines](https://arxiv.org/abs/2212.10500) gives related background.

A control-point hull can be wider than the actual curve. The sufficient test sacrifices achievable motion. Numerical evaluation in float64 remains subject to rounding. The [independent tests](../tests/test_independent.py) compare to SciPy's B-spline representation, check analytic velocity extrema and solve a small constrained problem with SLSQP.

## Where the contract ends

- `peak_error` measures the maximum absolute deviation at retained waypoint times for each joint. It excludes skipped and truncated rows. A later accepted plan can replace that prediction.
- A terminal hold describes commanded position. If the sampling process stalls or the drive holds an earlier command, these equations cannot determine the outcome.
- Limits apply to this curve. Later interpolation, independent joint filters, quantization or stale transport can change it.
- No force, payload, torque, gearbox, joint coupling or collision model is available to the planner. It cannot preserve Cartesian task constraints such as bimanual grasp rigidity. The first version assumes a stationary initial reference.

## Optional terminal equality

Target mode requires the packet's final timestamp to fit the configured horizon, allowing only a few units of floating-point rounding. The final hold begins at the last grid knot no later than that timestamp. A final off-grid position remains in the error check and becomes the last target, so the command can arrive up to one knot interval early. Size the knot interval accordingly.

The last free control repeats three times and therefore fixes the position at rest. Per axis the solver tries an equality on that variable. If the center cannot be used and the caller supplies a positive tolerance, it next tries the intersection of that band with the position limits. If neither solve succeeds, it adds 4,096 times the terminal squared tracking error to the objective on this axis, with an ordinary fit as numerical fallback. A failed equality need not mean physical infeasibility.

Every result is checked again against the continuous control-point envelope and optional terminal and path error gates in the user's units. Any failed gate rejects the whole packet. This produces a measurable residual or a rejection, never a promise that a physical joint reaches the endpoint. A newer accepted packet supersedes the remaining curve as usual.
