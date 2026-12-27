# What stronger baselines change

**Drake reached the same 200 feasible episodes.** Simple unequal differences found 299 of the 308 proved conflicts. The additional value of the offline tool is a compact explanation of the specific rows, a lower and a constructive upper time bound, and a checkable file. Use the simpler control when it answers your question.

[Input and method](requirements.md) · [All lower bounds](verified-bounds.csv) · [Unequal differences](unequal.csv) · [All curves](verified-curves.csv) · [Drake results](drake-check.csv) · [End-to-end checks](verified-reports.csv)

## Inputs and assumptions

We tested 259,968 rows in five published action tables. Each episode is one continuous sequence. We treated selected arm channels as absolute unwrapped positions on a nominal frame clock. Sample tolerance was ±0.01 with illustrative speed, acceleration and jerk caps of 2, 12 and 160 in table units and seconds. The SO convention multiplies the tolerance **and** all three caps by 100. These assumptions test reference trajectories. They do not establish actual robot limits, action semantics, task quality or hardware failures.

The [first three tables](multi-robot.md#what-went-into-the-planner) informed the addition of stride 3 and shared position constraints. We then specified the same test for two additional LeRobot v3 tables. The [loader](../examples/verify_requirements.py) pins revisions, file hashes, column indices and names. All five are convenience samples. We looked at these data before developing the constructive upper bound. This is an engineering comparison, with no independent generalization claim.

| Short name | Public source | Rows | Axes | Rate |
| --- | --- | ---: | ---: | ---: |
| openarm | [Anvil OpenArm](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block/tree/1e79c38034872b73e29fc033654d0bb21705a879) | 140,282 | 7 | 50 Hz |
| so101 | [LeRobot SO](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | 11,939 | 5 | 30 Hz |
| sim | [Enactic MuJoCo](https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot/tree/c37b77992de5004bf0f6f582cbe2e369fc8f9fe4) | 5,405 | 14 | 30 Hz |
| pen | [Codingpae OpenArm](https://huggingface.co/datasets/Codingpae/openarm_xemb_droid_pen_trial5/tree/ccae8646d476c6478a0dafdc1bcdc9da78f57022) | 98,726 | 14 | 30 Hz |
| pipe | [Orboh dual OpenArm](https://huggingface.co/datasets/Orboh/bi_openarm_exp_pipe_d2_chest_wristr_wristl_v1_train/tree/65f869e8aae1e81131ff87e274dc6d83bf92f6a5) | 3,616 | 14 | 30 Hz |

## Proved conflicts at the requested clock

Each column counts episodes with at least one axis above budget. All methods allow the same sample error. The simple controls use the uniform-grid difference formula. The default uses powers of two, stride three and the widest stride for each order. **Mixed** takes every integer spacing and also every choice of three or four points within a span of nine rows. **Shared** requires a single position per sample for each derivative separately. **Joint** combines all three orders, with 1, 2 or 4 intervals per observed gap. We rechecked the linear combinations used for the reported bounds.

| Table | Episodes | Adjacent | Strides 1–3 | Default | All strides | Mixed | Shared | Joint 1 | Joint 2 | Joint 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| openarm | 250 | 155 | 179 | 180 | 180 | 209 | 211 | 211 | 212 | 213 |
| so101 | 50 | 10 | 34 | 34 | 34 | 34 | 34 | 39 | 39 | 39 |
| sim | 30 | 2 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| First group | 330 | 167 | 222 | 223 | 223 | 252 | 254 | 259 | 260 | 261 |
| pen | 161 | 29 | 29 | 29 | 29 | 30 | 30 | 30 | 30 | 30 |
| pipe | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 |
| Additional group | 178 | 46 | 46 | 46 | 46 | 47 | 47 | 47 | 47 | 47 |
| **All** | **508** | **213** | **268** | **269** | **269** | **299** | **301** | **306** | **307** | **308** |

In the additional group, the mixed control and the four-substep joint method found the same 47 conflicts. On the first 330, a much cheaper method gets close. The older default missed five of the 223 all-stride results at tolerance 0.01. Adding stride three closes that gap here. At tolerance 0.02, the new default still misses one.

### Sensitivity

[Detailed tolerance changes](tolerance-check.csv) keep the same derivative caps. The joint error lower bound is independent of the requested tolerance, so we compare each stored error with the new threshold. The SO factor still applies.

| Group | Tolerance | Adjacent | Default | All strides | Shared | Joint 1 | Joint 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First 330 | .005 | 287 | 296 | 296 | 305 | 306 | 306 |
| Additional 178 | .005 | 61 | 63 | 63 | 64 | 64 | 64 |
| First 330 | .02 | 111 | 143 | 144 | 146 | 148 | 149 |
| Additional 178 | .02 | 43 | 45 | 45 | 45 | 45 | 45 |

The pipe table has a very different numerical range and we have no independent confirmation of its units. We retained its raw values. As a sensitivity check, [multiplying both tolerance and caps](pipe-scales.csv) by 180/π or by 100 still gave 17/17 conflicts under Joint 4. This establishes no physical interpretation of the units. Without this table the total is 291 conflicts in 491 episodes.

## Constructive test and smoothing controls

A conflict rules the timing out. In the other cases we require a **specific curve** and check its continuous derivative peaks and sampled position errors. Endpoint velocities and accelerations are free for every method. We used [SciPy cubic splines](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html) with natural or not-a-knot endpoints. The smoothed control chooses, per axis, the best endpoint condition and one of widths 1, 5, 9, 17, 33, 65 or 129 that fit the sequence. Width 1 uses the original targets. Other widths use a quadratic Savitzky–Golay filter clipped to the same error band, with a tiny numerical reserve. We evaluated derivative extrema at endpoints and interior acceleration zeros. The [script](../examples/fit_check.py) also checks Chunkservo controls independently with SciPy.

| Clock fits all axes | Episodes | Natural interpolation | Best smoothed cubic | Chunkservo cubic | Unresolved by both time bounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| openarm | 250 | 0 | 0 | 37 | 0 |
| so101 | 50 | 0 | 0 | 11 | 0 |
| sim | 30 | 0 | 11 | 21 | 0 |
| pen | 161 | 0 | 77 | 131 | 0 |
| pipe | 17 | 0 | 0 | 0 | 0 |
| **All** | **508** | **0** | **88** | **200** | **0** |

Chunkservo's sufficient multiplier was smaller than the smoothed control's in 501/508 episodes. The latter wins four pen and three pipe cases. The ratio of our sufficient multiplier to the necessary one had median 1.0294, 90th percentile 1.2701 and maximum 1.6078. This measures the width of a bracket. Neither optimality nor resolution at other caps follows. Durations can be far apart for other inputs.

## Comparison with Drake

We used [Drake 1.60.0](https://github.com/RobotLocomotion/drake/tree/v1.60.0) directly. The [comparison script](../examples/drake_check.py) builds a [KinematicTrajectoryOptimization](https://drake.mit.edu/doxygen_cxx/classdrake_1_1planning_1_1trajectory__optimization_1_1_kinematic_trajectory_optimization.html) program per episode, fixes the duration and minimizes the worst sample error separately on all 4,912 axis traces. Its clamped cubic basis has one break per observation, free endpoint derivatives and the same nominal clock. At fixed duration, constraining derivative control points via Drake's `AsLinearInControlPoints` is linear. We used Drake's Clarabel solver. This is a configured fixed-duration program, without a general-purpose nonlinear duration search.

Drake returned errors within tolerance on exactly the same 200 episodes. After converting the endpoint controls to the extended basis and rechecking the actual curve, four of these required a time factor infinitesimally above one. The largest excess across all episodes was about 2.3 × 10⁻¹⁰. We reran the entire comparison with a one-part-per-million reserve on the three derivative caps. All 200 then passed the original limits and tolerance under the rational checker. The [table](drake-check.csv) includes both runs. Solver tolerances matter, and they give no substantive advantage to either tool here.

Drake can express richer boundary and mechanism constraints. A cubic solver's failure alone cannot rule out a different smooth curve. Chunkservo supplies a separate necessary bound valid beyond that spline family, the rows that imply it and an optional sufficient duration. [Ruckig](https://arxiv.org/abs/2105.04830) addresses time-optimal state-to-state generation. [TOPP-RA](https://arxiv.org/abs/1707.07239) retimes a given path. Those questions differ from fitting an error band at a prescribed schedule. For the online controller comparison, use the [paired ACT runs](../benchmarks/controls/README.md).

## Runtime

Wall-clock medians in **milliseconds** on a shared Linux Arm64 host with Cortex-X925 cores, CPython 3.12.12. One warmup per method and seven measured repeats in shuffled order. The input arrays are in memory. These measurements exclude file I/O, HTML and imports. The independent NumPy controls return peak values. The library also tracks source windows, uses outward rounding and, when applicable, checks rational evidence. See the [raw timings](requirements-ms.csv) for the other controls.

| Episode | Rows × axes | Adjacent | Mixed | Default | Joint 1 | Joint 4 | Bracket with Joint 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| openarm 0 | 584 × 7 | .026 | 4.589 | 2.756 | 84.7 | 1,242 | 1,620 |
| openarm 126 | 494 × 7 | .024 | 3.847 | 2.308 | 73.5 | 1,029 | 1,233 |
| so101 0 | 303 × 5 | .018 | 2.290 | 1.255 | 28.1 | 251 | 336 |
| sim 0 | 263 × 14 | .021 | 2.825 | 2.306 | 64.4 | 461 | 756 |
| pen 0 | 595 × 14 | .033 | 6.460 | 4.908 | 121.5 | 922 | 1,350 |
| pipe 0 | 226 × 14 | .019 | 2.499 | 2.151 | 84.0 | 615 | 755 |

Use the LP and curve checks offline. A four-substep search is far too slow for a servo loop. A short NumPy calculation is a good first check on uniform logs.

## Reproduce

From a checkout on Python 3.12, use the versions below to minimize numerical variation. The scripts fetch the pinned joint tables, with no images or weights. `--local DIR` can supply `openarm.json` and `openarm.parquet` and corresponding pairs for the other sources. CSV comparisons should use numeric tolerances for floating-point results. Different solvers and processors can choose different valid weights or controls.

```sh
python -m pip install '.[analysis,replay]' numpy==2.5.5 pyarrow==27.0.0 daqp==0.12.1 scipy==1.18.1 clarabel==0.11.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/requirement_check.py
python examples/stride_controls.py > unequal.csv
python examples/stride_controls.py --times 7 > timings.csv
python examples/verify_requirements.py > bounds.csv
python examples/verify_requirements.py --derivatives-only --tolerance .005 > tight.csv
python examples/verify_requirements.py --derivatives-only --tolerance .02 > loose.csv
python examples/verify_requirements.py --source pipe --scale 100 > pipe100.csv
python examples/verify_requirements.py --source pipe --scale 57.29577951308232 > pipe57.csv
python examples/fit_check.py --bounds bounds.csv > curves.csv
python examples/exact_check.py
python -m pip install drake==1.60.0
python examples/drake_check.py > drake.csv
python examples/drake_check.py --margin 1e-6 > reserve.csv
```

The seeded [independent rational check](../examples/exact_check.py) reconstructs each cubic from four exact de Boor samples per interval. It checked 360 uniform and 360 irregular single-axis curves including 2,100 interior speed extrema, and 1,440 lower clock bounds. It checks evidence, without testing optimality.

To verify local LeRobot input through reports and subsequent time queries, put each pinned dataset under its short name in one parent directory. Keep `meta/info.json`, `meta/episodes/chunk-000/file-000.parquet` and `data/chunk-000/file-000.parquet`. Run `python examples/validate_tables.py PARENT > reports.csv`. This [end-to-end test](../examples/validate_tables.py) checks all selected values against a separate loader, verifies the report against the local source, and compares position and all three derivatives at both ends and one interior time with a SciPy evaluator.
