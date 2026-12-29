# Can a lower RMS hide a worse joint?

**Yes.** With the [six-interval quintic](duration.md), the default refinement lowered the combined RMS third difference (Δ³) by more than 1% on 75 of 188 OpenArm switches. At **74 of those 75** switches at least one joint's RMS Δ³ rose by more than 1%. Checking the largest value on every joint still allows several smaller differences to grow.

Use `limit_rms_d3=True` to check the sum of squared third differences separately on each selected axis. On the same 188 switches, no joint increased. All 188 improved by more than 1% in both combined RMS Δ³ and RMS distance from the incoming prediction. The result is a local change to a proposed position sequence. This option has no closed-loop or hardware evaluation.

[API and equations](../../docs/handoff.md#limit-rms-third-differences-on-every-selected-axis) · [Benchmark code](rms.py) · [All 102 summary rows](rms.csv) · [Numerical sensitivity](sensitivity.md) · [Regression tests](../../tests/test_handoff_rms.py) · [日本語](../../docs/ja.md)

## Inspect one switch

From the repository root after `python -m pip install .`, inspect the bundled ALOHA prediction at frame 50. The default lowers combined RMS Δ³ by 2.80% while increasing it by 16.49% on axis 5. The optional mode lowers these by 12.80% and 10.66%, respectively. Axes count from zero.

```python
import numpy as np
from benchmarks.handoff.rms import inputs
from chunkservo import refine_handoff

for _, frame, h, b, y, _ in inputs("aloha", None, "intervals"):
    if frame == 50:
        break
for flag in (False, True):
    r = refine_handoff(h, b[:5], y, limit_rms_d3=flag)
    before, after = r.before.rms_d3, r.after.rms_d3
    print(flag, np.linalg.norm(after) / np.linalg.norm(before) - 1, after[5] / before[5] - 1)
```

For your own arrays, pass your last committed positions as `h`, the editable part of your current blend as the second argument and the aligned incoming positions as `y`. Set `dtype=np.float32` if your queue rounds to that precision. Compare `r.after.rms_d3 > r.before.rms_d3` directly to include axes with a zero baseline. Both fields are `None` with fewer than four positions.

## How often did the default hide an increase?

The first two counts use the same threshold of more than 1% in float64. The last column counts their intersection. The corresponding intersection was empty with the option for all four rows.

| Source | Proposal | Switches | Combined RMS fell | At least one axis rose | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| SO | Linear | 427 | 386 | 211 | 170 |
| SO | 6Δt | 427 | 166 | 393 | 133 |
| OpenArm | Linear | 188 | 185 | 111 | 108 |
| OpenArm | 6Δt | 188 | 75 | 187 | 74 |

The [input recordings and ACT checkpoints](README.md#what-was-actually-fed-to-the-library) are unchanged. We use 427 switches from 50 real SO recordings with five selected axes and 188 from 30 simulated OpenArm episodes with fourteen. Each prediction arrives five ticks after its observation. Five aligned positions may change. Three preceding and three following commands fix the boundaries, giving eight Δ³ values per axis. Switches within episodes are correlated. The bundled 15 ALOHA switches are an additional example in the CSV.

## What alternatives did we test?

Every method gets the same history, proposal and targets. A correction stays between each proposal and target position. Each axis's peak absolute Δ, Δ² and Δ³ is capped at its own original peak. A stationary axis may stay unchanged.

- `default` and `limited` call `refine_handoff` with `limit_rms_d3` off and on. The option adds the squared Δ³ sum divided by its original value to the existing objective. It shortens a correction when needed and rechecks the entire window after rounding.
- `reject` restores the original proposal on each axis whose squared Δ³ sum rose under the default. `scaled` keeps as much of that default correction as it can along the same direction, backing off by a fraction 1e−7 at the boundary and reverting on failure.
- `min_d3` minimizes the sum of squared Δ³. `d3_track` adds the sum of squared position errors to the latest prediction with unit weight. These are the independent [squared-loss QPs](evaluate.py).
- `d3_track_scaled` shortens the latter solution using the same rule as `scaled`. `d3_track_constrained` allows the direction to change. On an over-budget axis it re-solves the QP with a multiplier on squared Δ³. Equivalently, hold the Δ³ coefficient at one and bisect the tracking weight between zero and one for 24 iterations. The squared Δ³ sum is nondecreasing in tracking weight at the optimum. Keep the largest tested feasible weight, with a relative margin of 1e−10 in the search. Start from pure minimum squared Δ³ and restore the proposal if the final sum is over budget.

- `strict_0.1` is a counterexample found in review after seeing the previous results. We swept tracking weights of 0.1, 0.2, 0.3, 0.5 and 1 in the squared-loss QP, clipped each candidate to the position box, shortened it to fit the RMS budget and reverted any axis with a remaining violation. All five weights appear in the CSV. A single weight of 0.1 outperformed the option on both RMS Δ³ and policy error for both 6Δt sources.

The `min_d3` and `d3_track*` QPs retain a 1e−8 absolute tolerance on peaks and positions in native units. All QP controls run in float64. The `strict_*` variants and library modes use strict comparisons on stored positions, promoted to float64 for arithmetic. The evaluation recomputes the squared sums without tolerance. Only `default`, `min_d3` and `d3_track` are allowed any increase in these sums. Direct floating-point evaluation found a few tiny increases for `min_d3`, none above 1% in RMS. The CSV separates these counts.

## Results against the original proposal

Each percentage is **100 × (median of method / proposal over switches − 1)**. Negative means smaller. For each switch, peaks are maxima across selected axes and time. RMS Δ³ pools all selected axes and all eight differences. Policy and demo are RMS position errors across the editable rows against the incoming prediction and the recorded demonstration. The last column counts individual switch-axis pairs with more than 1% higher RMS Δ³ among 2,135 SO or 2,632 OpenArm pairs. These tables use float64.

### Six-interval quintic

| Source | Method | Peak Δ | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy | Demo | Axes up >1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | `default` | −6.40% | −10.95% | 0% | +0.79% | −15.93% | −1.97% | 920 |
| SO | `reject` | 0% | 0% | 0% | −2.42% | −7.34% | −0.57% | 0 |
| SO | `scaled` | −3.74% | −6.89% | 0% | −2.42% | −12.81% | −1.50% | 0 |
| SO | `min_d3` | −4.02% | −9.08% | 0% | −8.09% | −12.46% | −1.77% | 0 |
| SO | `d3_track` | −0.33% | 0% | 0% | −1.60% | −23.69% | −2.86% | 772 |
| SO | `d3_track_scaled` | −0.69% | 0% | 0% | −2.80% | −20.58% | −2.33% | 0 |
| SO | `d3_track_constrained` | −0.76% | 0% | 0% | −2.80% | −21.68% | −2.38% | 0 |
| SO | `strict_0.1` | −2.29% | −0.74% | 0% | −7.20% | −15.83% | −1.81% | 0 |
| SO | `limited` | −6.36% | −12.16% | 0% | −6.35% | −14.71% | −2.04% | 0 |
| OpenArm | `default` | −5.16% | −16.29% | 0% | +0.61% | −13.71% | −3.21% | 986 |
| OpenArm | `reject` | 0% | 0% | 0% | −3.13% | −7.63% | −0.96% | 0 |
| OpenArm | `scaled` | −4.36% | −11.13% | 0% | −3.13% | −12.31% | −2.53% | 0 |
| OpenArm | `min_d3` | −4.65% | −12.78% | 0% | −9.01% | −11.88% | −2.57% | 0 |
| OpenArm | `d3_track` | −0.35% | 0% | 0% | −1.75% | −21.85% | −4.23% | 821 |
| OpenArm | `d3_track_scaled` | −1.08% | 0% | 0% | −3.36% | −19.18% | −3.53% | 0 |
| OpenArm | `d3_track_constrained` | −1.11% | 0% | 0% | −3.36% | −19.90% | −3.84% | 0 |
| OpenArm | `strict_0.1` | −4.05% | −6.88% | 0% | −8.07% | −15.57% | −3.36% | 0 |
| OpenArm | `limited` | −5.16% | −18.54% | 0% | −7.61% | −13.40% | −3.10% | 0 |

### Linear blend

| Source | Method | Peak Δ | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy | Demo | Axes up >1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | `default` | −7.68% | −12.17% | −11.47% | −20.00% | −20.99% | +0.43% | 282 |
| SO | `reject` | −6.46% | −9.66% | −9.94% | −20.97% | −17.25% | −0.05% | 0 |
| SO | `scaled` | −6.84% | −11.43% | −11.10% | −20.97% | −19.12% | +0.14% | 0 |
| SO | `min_d3` | −4.70% | −11.90% | −11.91% | −30.41% | −15.98% | −0.08% | 0 |
| SO | `d3_track` | 0% | −9.27% | −10.29% | −26.30% | −26.70% | +0.42% | 25 |
| SO | `d3_track_scaled` | 0% | −9.27% | −10.29% | −26.53% | −26.45% | +0.31% | 0 |
| SO | `d3_track_constrained` | 0% | −9.27% | −10.29% | −26.53% | −26.45% | +0.41% | 0 |
| SO | `strict_0.1` | −3.79% | −11.47% | −11.69% | −29.64% | −17.49% | +0.15% | 0 |
| SO | `limited` | −7.27% | −12.20% | −11.69% | −28.77% | −18.13% | +0.12% | 0 |
| OpenArm | `default` | −10.23% | −9.05% | −10.81% | −25.10% | −19.31% | −0.62% | 203 |
| OpenArm | `reject` | −10.23% | −7.73% | −10.65% | −25.41% | −17.72% | −0.60% | 0 |
| OpenArm | `scaled` | −10.23% | −7.73% | −10.65% | −25.41% | −18.39% | −0.60% | 0 |
| OpenArm | `min_d3` | −6.46% | −9.17% | −11.62% | −32.03% | −16.72% | −0.69% | 0 |
| OpenArm | `d3_track` | −1.66% | −6.69% | −11.36% | −29.39% | −24.85% | −0.29% | 18 |
| OpenArm | `d3_track_scaled` | −1.66% | −6.69% | −11.36% | −29.39% | −24.85% | −0.46% | 0 |
| OpenArm | `d3_track_constrained` | −1.66% | −6.69% | −11.36% | −29.39% | −24.85% | −0.46% | 0 |
| OpenArm | `strict_0.1` | −5.85% | −9.17% | −11.36% | −31.38% | −18.55% | −0.79% | 0 |
| OpenArm | `limited` | −8.82% | −9.05% | −11.62% | −30.57% | −17.75% | −0.89% | 0 |

### Direct comparisons with squared-loss optimizers

Divide the limited result by each alternative **on the same switch** before taking medians. Ratios of the previous table's medians can suggest sizeable differences even when the paired median is effectively tied. Values below 0.005% in magnitude round to zero.

| Source | Proposal | Alternative | Peak Δ | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| SO | Linear | `min_d3` | 0% | 0% | 0% | +2.05% | −1.69% |
| SO | Linear | `d3_track_constrained` | 0% | 0% | 0% | −0.11% | +7.56% |
| SO | Linear | `strict_0.1` | 0% | 0% | 0% | +1.72% | −0.34% |
| SO | 6Δt | `min_d3` | 0% | 0% | 0% | +1.74% | −2.42% |
| SO | 6Δt | `d3_track_constrained` | 0% | −1.96% | 0% | −2.56% | +7.47% |
| SO | 6Δt | `strict_0.1` | 0% | 0% | 0% | +0.93% | +0.84% |
| OpenArm | Linear | `min_d3` | 0% | 0% | 0% | +1.68% | −0.97% |
| OpenArm | Linear | `d3_track_constrained` | 0% | 0% | 0% | −0.45% | +8.69% |
| OpenArm | Linear | `strict_0.1` | 0% | 0% | 0% | +1.34% | +0.37% |
| OpenArm | 6Δt | `min_d3` | 0% | −1.19% | 0% | +1.60% | −1.23% |
| OpenArm | 6Δt | `d3_track_constrained` | 0% | −13.87% | 0% | −3.52% | +7.86% |
| OpenArm | 6Δt | `strict_0.1` | 0% | −4.43% | 0% | +0.66% | +2.05% |

If only RMS Δ³ matters, pure minimization wins. The unit-weight constrained QP tracked predictions more closely than the option. On the six-interval proposal, the option reduced RMS Δ³ and peak Δ² relative to that QP. For linear blends its direct RMS advantage over constrained tracking was below 0.5% on both sources. Against `strict_0.1` on 6Δt, the option's median peak Δ² was 4.43% lower on OpenArm and tied on SO. Its RMS Δ³ and policy error were both higher.

**How often did each metric move?** Each cell counts switches where `limited` was **more than 1% smaller / more than 1% larger** than `strict_0.1` on the same 6Δt proposal. All remaining pairs fall within ±1%. The [CSV](rms.csv) includes both counts for each control. For example, the peak Δ² comparison on OpenArm has 111 smaller, 0 larger and 77 within ±1%.

| Source | Peak Δ | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| SO, 427 switches | 174 / 20 | 189 / 6 | 37 / 7 | 53 / 201 | 139 / 207 |
| OpenArm, 188 switches | 63 / 12 | 111 / 0 | 14 / 1 | 25 / 66 | 30 / 126 |

**Check demonstration error independently.** With the option and a linear proposal, it rose more than 1% at 192 SO switches and 70 OpenArm switches. The worst SO case was +73.3% at episode 31, frame 175. With the six-interval proposal the counts were 107 and 22, and the worst SO case was +28.6% at episode 32, frame 125. Neither closeness to a prediction nor these finite differences establish task performance, contact forces or continuous-time jerk.

### What if several joints peak on the same tick?

The per-axis checks allow this. We also measured the maximum over time of the Euclidean norm of all selected coordinates at the same tick, using the optional mode in float64. The table counts increases over 1% and gives the largest observed increase. The `vector_d*` CSV columns include the episode and frame of each maximum. A joint-space norm does not measure end-effector movement. Combining angles and distances, mixed units or differently scaled axes requires an appropriate metric.

| Source | Proposal | Vector Δ rose | Largest rise | Vector Δ³ rose | Largest rise |
| --- | --- | ---: | ---: | ---: | ---: |
| SO | Linear | 40/427 | 16.54% | 5/427 | 3.23% |
| SO | 6Δt | 16/427 | 5.87% | 45/427 | 17.39% |
| OpenArm | Linear | 22/188 | 20.35% | 6/188 | 4.58% |
| OpenArm | 6Δt | 10/188 | 5.27% | 39/188 | 30.37% |

## How often did it actually change a command?

We set the following engineering criteria before trying this option, after seeing the earlier default benchmark. The same recordings were reused for development. For each source, proposal and precision, require zero per-axis increases in checked peaks or squared Δ³ sums and no position or suffix violations. Require more than 1% lower policy error in at least 80% of switches, with a median reduction of at least 5% and at least half the default reduction. On 6Δt also require at least one percentage point more median improvement than `reject` in either policy error or RMS Δ³. The script exits with an error on a missed criterion.

The option passed in all eight configurations. It changed at least one position in **18,803 of 19,068** switch-axis comparisons. The counts repeat the same 615 switches over two proposals and two precisions. The policy count uses the more-than-1% threshold.

| Source | Proposal | Queue | Changed axes | Policy improved | RMS Δ³ | Policy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SO | Linear | float64 | 2109/2135 | 427/427 | −28.77% | −18.13% |
| SO | Linear | float32 | 2109/2135 | 427/427 | −28.77% | −18.13% |
| SO | 6Δt | float64 | 2101/2135 | 424/427 | −6.35% | −14.71% |
| SO | 6Δt | float32 | 2102/2135 | 424/427 | −6.35% | −14.71% |
| OpenArm | Linear | float64 | 2619/2632 | 188/188 | −30.57% | −17.75% |
| OpenArm | Linear | float32 | 2619/2632 | 188/188 | −30.57% | −17.75% |
| OpenArm | 6Δt | float64 | 2572/2632 | 188/188 | −7.61% | −13.40% |
| OpenArm | 6Δt | float32 | 2572/2632 | 188/188 | −7.61% | −13.40% |

In one single-threaded Linux Arm64 run, median Python call times for the six-interval proposal were 0.317 ms by default and 0.346 ms with the option on SO, 0.701 and 0.751 ms on OpenArm. This used float64, NumPy inputs, Python 3.12, NumPy 2.5.5 and DAQP 0.12.1. The script alternates call order and prints local median and 95th percentile times to stderr. Policy inference, proposal generation and queue publication are excluded. There is no deadline guarantee.

## Reproduce

```sh
python -m pip install .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/handoff/rms.py
```

For all three sources, follow the [recording instructions](README.md#reproduce) through `record.py`. The additional benchmark needs the two prediction files but no Open-RAIL checkout. Use a new path for the per-switch JSONL. The reported percentages in `limited_vs_*` compare the option directly with the method named on that row.

```sh
python benchmarks/handoff/rms.py --cache "$cache" \
  --rows "$cache/individual.jsonl" > "$cache/comparison.csv"
```
