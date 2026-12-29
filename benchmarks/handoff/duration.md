# Seven samples span six intervals

Does the apparent gain from revising [Open-RAIL](https://github.com/CMCC-TAO/open-rail/tree/6ab71e03e3e7093163ce6115264647237b0b9332) depend on how its quintic counts time? **Yes.** On OpenArm, changing just the duration convention reduced the median paired peak step by 10.49%. Applying Chunkservo to that alternative reduced the peak step a further 5.16% and the distance from the latest prediction by 13.71%. Its peak third difference tied at the median and its RMS third difference **increased** by 0.61%.

[All scores](duration.csv) · [Benchmark](duration.py) · [Equation tests](../../tests/test_handoff_duration.py) · [ACT predictions and sampling](README.md#what-was-actually-fed-to-the-library)

All revisions here use the default mode. A [separate comparison](rms.md) adds the optional per-axis RMS constraint to linear and six-interval proposals on the same five-row windows.

## What changed?

In the [published NumPy path](https://github.com/CMCC-TAO/open-rail/blob/6ab71e03e3e7093163ce6115264647237b0b9332/client/core/inter_chunk_fuser.py#L563-L614), the transition length counts position samples. The duration used to scale the endpoint derivatives is that count times the time step. Normalized sample times include both endpoints. Our [adapter](evaluate.py) uses [simulation mode](https://github.com/CMCC-TAO/open-rail/blob/6ab71e03e3e7093163ce6115264647237b0b9332/client/core/inter_chunk_fuser.py#L21-L51), minimum jerk, adaptive factor 1 and a fixed transition length. We include the last committed position and the first untouched target. This leaves five editable rows in a seven-sample transition.

| Row relative to the last committed command | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Role | History | Edit | Edit | Edit | Edit | Edit | Fixed target |
| Normalized time | 0 | 1/6 | 2/6 | 3/6 | 4/6 | 5/6 | 1 |

- **Published** runs the pinned upstream implementation at its own duration, here 7Δt.
- **Intervals** is an independent analytic control. It uses the time between endpoints, here 6Δt. We keep the same endpoint estimates, normalized sampling times and final blend. This is an experiment with our adapter’s time grid. Open-RAIL does not supply this variant in the tested path.
- **Refined** runs `refine_handoff` on the editable positions of the indicated proposal, with the same history and targets. Each proposal has its own per-axis position bounds and peak budgets. Comparing the two durations directly changes these budgets.

To see the effect, start with `[−2, −1, 0]` and continue at one unit per tick. The next six positions using 7Δt are approximately `[1.131, 2.123, 3, 3.877, 4.927, 6]`. Using 6Δt reproduces `[1, 2, 3, 4, 5, 6]`. This constant-speed example is separate from the ACT measurements.

We added this sensitivity check in review, after seeing the original results. These are offline tests of positions at a single handoff. We did not run Open-RAIL’s full pipeline or any closed-loop trial of either duration. The [separate closed-loop experiment](README.md#did-the-task-improve) uses LeRobot’s equal blend.

## Five editable ticks and five ticks of delay

Each percentage is 100 times the median of the candidate / base ratio across matched switches, minus 100. Negative means smaller. Differences are discrete per tick. Policy and demo errors are RMS distances from ACT and recorded actions respectively. Multiple switches from an episode are correlated. We keep fallbacks in the scores.

| Source | Base → candidate | Peak step | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy error | Demo error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO, 427 | Published → intervals | −8.72% | −7.29% | +0.24% | −4.01% | −5.29% | −1.98% |
| SO | Published → refined published | −13.16% | −20.34% | 0% | −2.87% | −22.44% | −3.44% |
| SO | Intervals → refined intervals | −6.40% | −10.95% | 0% | +0.79% | −15.93% | −1.97% |
| OpenArm, 188 | Published → intervals | −10.49% | −11.30% | −2.08% | −6.07% | −6.37% | −2.08% |
| OpenArm | Published → refined published | −16.31% | −25.37% | 0% | −5.53% | −22.15% | −6.09% |
| OpenArm | Intervals → refined intervals | −5.16% | −16.29% | 0% | +0.61% | −13.71% | −3.21% |
| ALOHA, 15 | Published → intervals | −8.69% | −8.77% | +0.26% | −6.27% | −2.59% | — |
| ALOHA | Published → refined published | −21.50% | −37.09% | ≈ 0% | −5.64% | −23.07% | — |
| ALOHA | Intervals → refined intervals | −7.45% | −18.73% | 0% | −0.31% | −16.83% | — |

Medians of ratios cannot be chained. Changing duration alone increased the peak step by over 1% on 43 SO switches and 18 OpenArm switches. For a direct choice between methods, two other paired comparisons are useful.

- **Intervals → refined published.** Keeping the published duration and adding Chunkservo reduced policy error by 18.35% on SO and 16.56% on OpenArm compared with changing the duration alone. RMS Δ³ rose by 2.14% and 0.80% respectively.
- **Refined published → refined intervals.** With Chunkservo applied to both proposals, using elapsed intervals increased policy error by 1.51% on SO, 2.05% on OpenArm and 1.87% on ALOHA.

For **intervals → refined intervals**, policy error fell by more than 1% on 425/427 SO and 187/188 OpenArm switches. RMS Δ³ rose by more than 1% on 212/427 and 83/188. In SO episode 27 at prediction frame 125, RMS Δ³ rose **53.25%** even though the three peaks were unchanged to two decimal places in percent. In episode 32 at frame 125, policy error fell 30.82% while demo error rose **41.26%**. A closer policy command need not better reproduce the demonstrated action.

## Other ways to revise the same six-interval proposal

We also applied the [three existing constrained controls](README.md#alternative-optimizers) to the intervals proposal. All methods receive its coordinate bounds and per-axis peaks. The DAQP controls check feasibility within 1e−8 in native units. Chunkservo rechecks stored positions and can revert an axis. The table compares **each control → Chunkservo** on those same five editable rows.

| Source | Base method | Peak step | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy error | Demo error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | Line search | −2.24% | −9.47% | 0% | +0.46% | −11.84% | −1.08% |
| SO | Squared Δ³ | 0% | 0% | 0% | +10.14% | −3.53% | −0.11% |
| SO | Squared Δ³ + tracking | 0% | −2.14% | 0% | +2.90% | +8.14% | +0.56% |
| OpenArm | Line search | −1.67% | −14.51% | 0% | +0.24% | −9.34% | −1.92% |
| OpenArm | Squared Δ³ | 0% | 0% | 0% | +10.76% | −1.17% | −0.18% |
| OpenArm | Squared Δ³ + tracking | 0% | −13.11% | 0% | +1.99% | +9.61% | +0.94% |
| ALOHA | Line search | −2.74% | −13.40% | 0% | −0.93% | −13.04% | — |
| ALOHA | Squared Δ³ | −2.37% | 0% | 0% | +11.25% | −6.11% | — |
| ALOHA | Squared Δ³ + tracking | 0% | 0% | 0% | +3.67% | +8.24% | — |

If your priorities are RMS Δ³ and policy error, **squared Δ³ + tracking did better on both median ratios on all three sources**. Against that control, Chunkservo reduced peak Δ² by more than 1% on 220 SO switches and 124 OpenArm switches, and increased it by more than 1% on 3 and 2 respectively. Equality of medians does not establish equality on every switch.

## Other window lengths and delays

Vary one setting at a time around five editable ticks and a five-tick delay. Each cell shows the paired percentage change from applying Chunkservo to **published / intervals**, relative to each original proposal. The delays are simulated. Input rates are 30 Hz for SO and OpenArm and 50 Hz for ALOHA. The ACT query interval stays at 25 ticks.

| Source | Editable | Delay | Switches | Peak step (%) | RMS Δ³ (%) | Policy error (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | 3 | 5 | 431 | −14.54 / −7.08 | −16.15 / −7.58 | −22.11 / −16.20 |
| SO | 5 | 5 | 427 | −13.16 / −6.40 | −2.87 / +0.79 | −22.44 / −15.93 |
| SO | 9 | 5 | 419 | −14.24 / −7.94 | +9.11 / +11.74 | −32.99 / −31.05 |
| SO | 5 | 1 | 434 | −12.79 / −4.22 | −2.59 / +0.68 | −21.89 / −15.87 |
| SO | 5 | 10 | 419 | −12.49 / −8.06 | −2.16 / +1.25 | −21.12 / −17.06 |
| OpenArm | 3 | 5 | 191 | −16.60 / −7.69 | −19.81 / −11.51 | −22.91 / −16.27 |
| OpenArm | 5 | 5 | 188 | −16.31 / −5.16 | −5.53 / +0.61 | −22.15 / −13.71 |
| OpenArm | 9 | 5 | 182 | −19.67 / −13.15 | +6.34 / +9.70 | −36.91 / −33.08 |
| OpenArm | 5 | 1 | 193 | −8.40 / −3.51 | −4.64 / +0.09 | −18.10 / −12.65 |
| OpenArm | 5 | 10 | 181 | −11.46 / −4.70 | +0.33 / +2.96 | −21.52 / −15.81 |
| ALOHA | 3 | 5 | 15 | −11.72 / −4.37 | −17.15 / −10.53 | −17.36 / −15.17 |
| ALOHA | 5 | 5 | 15 | −21.50 / −7.45 | −5.64 / −0.31 | −23.07 / −16.83 |
| ALOHA | 9 | 5 | 15 | −12.72 / −2.48 | +6.79 / +2.00 | −24.00 / −15.57 |
| ALOHA | 5 | 1 | 15 | −8.14 / −4.43 | −1.06 / +0.08 | −15.39 / −13.86 |
| ALOHA | 5 | 10 | 15 | −8.99 / 0.00 | −2.84 / +1.33 | −15.66 / −10.00 |

On all three sources the median RMS Δ³ ratio fell with three editable rows and rose with nine, under both duration conventions. Different windows also change the scored differences and the eligible switches. SO and OpenArm require a complete demonstration through three trailing rows of the same episode. ALOHA uses a single recording with no demonstration scores. Compare within a row. Do not combine repeated predictions across settings as independent observations.

## Independent equations

Let `n` be the number of editable ticks and `d` the delay. Take the three old positions ending at index `25 + d − 1` as history `h` and the new prediction from index `d` onward as `y`. The endpoints are `h[-1]` and `y[n]`. Use derivatives per tick, so the derivative scale `m` is the duration divided by Δt. It is `n + 2` for the upstream check and `n + 1` for elapsed intervals.

```text
v0 = h[-1] − h[-2]                    v1 = (y[n+1] − y[n−1]) / 2
a0 = h[-1] − 2h[-2] + h[-3]          a1 = (y[n+2] − 2y[n] + y[n−2]) / 4
```

The incoming velocity uses a central difference on the original prediction. Acceleration takes a central difference of those velocities. For a quintic `p(u) = Σ cᵢuⁱ`, set `c₀ = h[-1]`, `c₁ = m v₀` and `c₂ = m² a₀ / 2`. Solve for the last three coefficients from the right endpoint.

```text
[ 1  1  1 ] [c₃]   [ y[n] − c₀ − c₁ − c₂ ]
[ 3  4  5 ] [c₄] = [ m v₁ − c₁ − 2c₂      ]
[ 6 12 20 ] [c₅]   [ m² a₁ − 2c₂           ]
```

For each editable index `i = 0 … n−1`, evaluate at `u = (i+1)/(n+1)`. The weight on the original prediction is `β = max(0, (u−0.7)/0.3)`. The proposal is `(1−β)p(u) + β y[i]`. All later samples stay unchanged. For five editable ticks only the last editable sample receives a nonzero weight on the original target through this final blend.

At the upstream duration the independent polynomial agreed with the imported implementation to a maximum absolute difference of 1.43 × 10⁻¹³ or less over all 3,140 switch evaluations across settings. The script stops at a discrepancy greater than 10⁻¹¹ and scores the actual upstream output in the published rows. It checks the fixed suffix, position bounds and per-axis peak budgets of both revisions independently. It retains every fallback.

## Reproduce

Use the repository root and Python 3.12. The tests need no downloaded data or upstream code.

```sh
python -m pip install . 'numpy==2.5.5' 'daqp==0.12.1' 'pytest>=8'
python -m pytest -q tests/test_handoff_duration.py
```

For a direct comparison on the included ALOHA predictions, download the pinned fuser and its helper into a fresh directory. The runner verifies their digests before import.

```sh
python -m pip install 'ml-collections==1.1.0' 'rich==15.0.0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
rail="$work/rail"
revision=6ab71e03e3e7093163ce6115264647237b0b9332
mkdir -p "$rail/client/core" "$rail/client/utils"
for file in core/inter_chunk_fuser.py utils/util.py
do
  curl -fsSL "https://raw.githubusercontent.com/CMCC-TAO/open-rail/$revision/client/$file" -o "$rail/client/$file"
done
python benchmarks/handoff/duration.py --rail "$rail" > "$work/aloha.csv"
```

For the full table, run the [ACT recording instructions](README.md#reproduce) to produce `$cache/so/predictions.npz` and `$cache/arm/predictions.npz` or reuse that cache. With the same `$rail` and `$work` variables above run the following.

```sh
python benchmarks/handoff/duration.py --rail "$rail" --cache "$cache" \
  --rows "$work/duration.jsonl" > "$work/duration.csv"
diff -u benchmarks/handoff/duration.csv "$work/duration.csv"
```

In the CSV, `steps` counts editable positions and `skip` is the delay in ticks. `intervals_line`, `intervals_min_d3` and `intervals_d3_track` refer to the three alternative postprocessors above. The CSV contains both absolute medians in native units and paired percent changes. `better_1pct` and `worse_1pct` count ratios strictly below 0.99 and above 1.01. The balance includes exact ties and smaller changes. `worst_change_pct` is the largest signed change. The script stops on a zero denominator. The optional JSONL contains per-switch scores, episode and query frame indices, fallback counts and equation errors. Scores can vary with model inference, decoder and numerical libraries.
