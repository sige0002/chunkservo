# How much does revising a blend help?

[Interactive ACT replay](https://sige0002.github.io/chunkservo/handoff.html) · [API and objective](../../docs/handoff.md) · [Main scores](results.json) · [Duration controls](duration.md) · [80 simulator outcomes](trials.jsonl)

**For a fixed switch, the clearest gain was smaller deviation from the new prediction while keeping the original peak budgets.** In the SO recordings, revising a five-tick linear blend reduced this deviation by more than 1% in all 427 comparisons. Simply moving each axis the same fraction toward its target over the whole window did so in 273. The corresponding OpenArm counts were 188 and 158 out of 188. A separate squared-jerk optimizer achieved smaller RMS third differences. In closed loop, one of the 40 paired trials changed from success to failure.

## What was actually fed to the library?

The inputs are consecutive 100-row predictions from trained [ACT models](https://arxiv.org/abs/2304.13705). The [recorder](record.py) uses the published model weights and processors, CPU inference, RGB images from all cameras and the measured state at each selected frame. It checks the numeric row order, timestamps, video presentation times and [file digests](inputs.sha256). The datasets and models are separate downloads.

| Input | Source and checkpoint | Predictions | Evaluated switches |
| --- | --- | ---: | ---: |
| SO, five axes, two actual camera views | [50 recordings](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) · [ACT](https://huggingface.co/samarth-shukla6/act-svla-so101-pickplace/tree/c903979a9d73104d38f6daac5266962128a99219) | 503 | 427 |
| OpenArm, fourteen axes, five simulated views | [30 MuJoCo episodes](https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot/tree/c37b77992de5004bf0f6f582cbe2e369fc8f9fe4) · [ACT](https://huggingface.co/enactic/act-openarm-2-cell-pick_up_cube_mujoco/tree/27cbd9a205d2e006aef518a54a3c53cf8e421a13) | 227 | 188 |
| ALOHA, twelve axes, one simulated view | [One previous recording](../act-packets.json) · [ACT](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f) | 16 | 15 |

We explored objectives and blend lengths on ALOHA first. We then used the same five-tick window on SO and OpenArm. These are different sources for testing the postprocessor. Their ACT checkpoints may have trained on these very recordings. This experiment cannot establish policy generalization. Multiple switches from the same episode are correlated. The SO source name contains `so101`, while `meta/info.json` reports `so100_follower`. We retain native position scales and exclude grippers. Never pool the magnitudes across robots.

Every 25 ticks we form a new prediction. It becomes available five ticks later, about 167 ms at 30 Hz on SO and OpenArm, 100 ms on 50 Hz ALOHA. These fixed delays replace any measured inference times. Each comparison starts from the **same** previous prediction. The committed history consists of rows 27–29, pending positions start at row 30, and the new prediction starts at row 5 after skipping. Indices are zero-based. The first five new positions are editable. We copy later positions unchanged and score differences that touch an editable row, including both ends. We use only complete demonstration windows covering these five positions and three subsequent positions. ALOHA has no demonstration-error column and uses all 15 pairs.

## Paired changes

The tables and simulator trials here use the default settings. The [per-axis RMS comparison](rms.md) measures `limit_rms_d3=True` separately. For the 6Δt OpenArm proposal, this option changed the median RMS Δ³ result from +0.61% to −7.61%. The median policy error reduction went from 13.71% to 13.40%. The [numerical sensitivity check](sensitivity.md) shows how changing the arithmetic order can alter a whole axis.

Each cell is **100 × (median of revised / original over switches − 1)** in percent. Negative means smaller. A switch's peak is taken over the tested ticks and all selected axes. The three differences are measured per tick, without continuous interpolation. RMS values use every selected coordinate across the corresponding rows. Policy error measures distance from the latest prediction. Demo error measures distance from the stored action actually used by the demonstrator or simulator at that tick. Neither measures real tracking error.

| Source | Original proposal | Peak step | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy error | Demo error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | Linear | -7.7% | -12.2% | -11.5% | -20.0% | -21.0% | +0.4% |
| SO | 50 / 50 | -6.6% | -12.0% | -25.8% | -28.0% | -49.1% | +2.6% |
| SO | Quintic | -15.2% | -18.5% | -10.6% | -20.5% | -26.5% | -1.2% |
| SO | Open-RAIL, 7Δt | -13.2% | -20.3% | 0% | -2.9% | -22.4% | -3.4% |
| SO | Analytic, 6Δt | -6.4% | -11.0% | 0% | +0.8% | -15.9% | -2.0% |
| OpenArm | Linear | -10.2% | -9.1% | -10.8% | -25.1% | -19.3% | -0.6% |
| OpenArm | 50 / 50 | -2.9% | -5.2% | -25.2% | -31.0% | -49.5% | +1.3% |
| OpenArm | Quintic | -14.7% | -17.3% | -14.9% | -27.5% | -23.1% | -1.7% |
| OpenArm | Open-RAIL, 7Δt | -16.3% | -25.4% | 0% | -5.5% | -22.2% | -6.1% |
| OpenArm | Analytic, 6Δt | -5.2% | -16.3% | 0% | +0.6% | -13.7% | -3.2% |
| ALOHA | Linear | -3.8% | -8.9% | -2.9% | -20.0% | -14.0% | — |
| ALOHA | 50 / 50 | ≈ 0% | ≈ 0% | -22.6% | -22.0% | -44.8% | — |
| ALOHA | Quintic | -9.1% | -9.1% | -8.5% | -9.7% | -19.0% | — |
| ALOHA | Open-RAIL, 7Δt | -21.5% | -37.1% | ≈ 0% | -5.6% | -23.1% | — |
| ALOHA | Analytic, 6Δt | -7.4% | -18.7% | 0% | -0.3% | -16.8% | — |

**Seven samples span six intervals.** We also solved the quintic at the elapsed duration, keeping the same endpoint estimates, normalized sampling grid and final blend. Changing that duration alone reduced the peak step by 8.7% on SO and 10.5% on OpenArm. Applying Chunkservo to this proposal yielded smaller step improvements, and RMS Δ³ increased on both sources. [Equations, three window lengths, three delays and alternative optimizers](duration.md) · [All paired comparisons](duration.csv)

The library remeasures the samples before returning them. A higher peak on any one axis reverts that axis. A peak can tie even if the average decreases. An individual tick, the RMS of the differences or the distance from the actual demonstration can get worse. For example, the revised linear blend raised SO RMS Δ³ by more than 1% at 27 switches. The [browser](https://sige0002.github.io/chunkservo/handoff.html) lets you inspect increases, ties and reductions on ALOHA.

### Alternative optimizers

We tested stronger alternatives on the same five editable rows as the linear blend. Every solver receives identical committed and trailing samples. The line search and both squared-loss alternatives also get the same per-axis position intervals and peak constraints. Below are medians of the absolute metrics within each source. OpenArm values in this table use 1,000 times the native position units for readability. Percentages in the previous table compare paired values and need not equal ratios of these medians.

| Source | Method | Peak step | Peak Δ² | Peak Δ³ | RMS Δ³ | Policy error | Demo error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | Cut | 4.972 | 4.854 | 8.954 | 2.834 | 0.000 | 3.051 |
| SO | Linear | 2.794 | 2.512 | 4.504 | 1.541 | 1.378 | 2.957 |
| SO | Line search | 2.597 | 2.403 | 4.330 | 1.506 | 1.232 | 2.937 |
| SO | Squared Δ³ | 2.244 | 1.929 | 3.473 | 0.959 | 1.103 | 2.943 |
| SO | Squared Δ³ + tracking | 2.442 | 2.053 | 3.624 | 1.029 | 0.954 | 2.963 |
| SO | Revised linear | 2.195 | 1.923 | 3.497 | 1.111 | 0.997 | 2.988 |
| SO | Open-RAIL | 3.358 | 1.861 | 2.717 | 0.862 | 1.875 | 3.185 |
| SO | Revised Open-RAIL | 2.749 | 1.434 | 2.640 | 0.853 | 1.396 | 3.086 |
| SO | Analytic, 6Δt | 3.082 | 1.683 | 2.705 | 0.802 | 1.744 | 3.174 |
| SO | Revised analytic | 2.755 | 1.398 | 2.560 | 0.848 | 1.425 | 3.068 |
| OpenArm | Cut | 65.918 | 70.721 | 131.236 | 30.369 | 0.000 | 30.307 |
| OpenArm | Linear | 33.350 | 32.678 | 57.905 | 16.427 | 16.044 | 30.778 |
| OpenArm | Line search | 31.633 | 30.776 | 53.798 | 15.575 | 14.151 | 30.371 |
| OpenArm | Squared Δ³ | 28.489 | 25.038 | 44.530 | 10.383 | 12.379 | 30.403 |
| OpenArm | Squared Δ³ + tracking | 29.154 | 25.469 | 44.530 | 10.987 | 11.305 | 30.012 |
| OpenArm | Revised linear | 27.649 | 25.038 | 44.530 | 11.672 | 12.272 | 30.108 |
| OpenArm | Open-RAIL | 40.248 | 23.984 | 33.349 | 8.849 | 24.291 | 34.703 |
| OpenArm | Revised Open-RAIL | 33.250 | 16.802 | 32.110 | 8.191 | 17.709 | 32.234 |
| OpenArm | Analytic, 6Δt | 38.438 | 20.871 | 31.683 | 8.127 | 21.999 | 34.013 |
| OpenArm | Revised analytic | 33.563 | 17.483 | 30.320 | 8.129 | 18.575 | 32.515 |

- **Cut** replaces the queue immediately. Its policy error is zero by construction. On SO the peak step more than doubled in some cases.
- **Linear** gives the new prediction weights 1/6 to 5/6. **Line search** takes the largest feasible fraction of the full correction independently per axis, using the same fraction on that axis at all five ticks.
- **Squared Δ³** minimizes the sum of squared third differences with the same coordinate boxes and peak caps. **Squared Δ³ + tracking** adds the sum of squared errors to the latest prediction with unit weight. These are independent DAQP formulations. In particular, the squared Δ³ objective can beat our RMS Δ³. They are discrete controls inspired by [LiPo’s bounded jerk minimization](https://arxiv.org/html/2506.05165v1#S3.SS2), without its continuous interpolation or tuned per-region tolerances.
- **Revised linear** applies Chunkservo to the linear blend. Its objective rewards smaller worst steps, second and third differences and closer tracking at once. See the [mathematics and fallback rules](../../docs/handoff.md#computation).
- **50 / 50** implements the arithmetic of [LeRobot aligned blending](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/inference/execution.py#L539-L581) on the already aligned overlap. **Quintic** applies a smoothstep profile to the linear weights. Both use the same five ticks. The simulation below also exercises the installed LeRobot queue.
- **Open-RAIL** runs the upstream [minimum-jerk inter-chunk fuser](https://github.com/CMCC-TAO/open-rail/blob/6ab71e03e3e7093163ce6115264647237b0b9332/client/core/inter_chunk_fuser.py). We use simulation mode, adaptive factor 1 and seven transition rows, because the first reproduces the previous command and the last equals the new packet. Five positions are therefore editable. Inherited derivatives use backward differences. Incoming estimates use NumPy gradients at the native rate. We verify the boundary rows. Only position samples are compared. We do not run the full pipeline or evaluate the original [VLA-RAIL paper](https://arxiv.org/abs/2512.24673). The revised variant applies Chunkservo to this fuser's output, leaving the rest of the new prediction unchanged.
- **Analytic, 6Δt** uses the elapsed duration for the endpoint derivative scaling. It is a separate [benchmark implementation](duration.py). With this proposal, the squared Δ³ + tracking control produced lower RMS Δ³ and lower policy error than Chunkservo across all three sources by median paired ratios. Chunkservo reduced the peak second difference relative to that control on SO and OpenArm.

### Rounding and timing

The primary scores use float64 position arrays. A separate check compares the linear proposal stored as float32 against both a plain cast of the result and an explicit `dtype=np.float32` revision. Each number counts switches with any peak increase in binary64 arithmetic on those stored positions. The test includes even a single unit of rounding error.

| Source | Plain cast | Explicit float32 | Largest plain excess |
| --- | ---: | ---: | ---: |
| SO | 116/427 | 0/427 | 1.526e-05 |
| OpenArm | 103/188 | 0/188 | 2.384e-07 |
| ALOHA | 10/15 | 0/15 | 1.192e-07 |

These are small numerical effects, without a measured consequence for the robot. The explicit check can keep more axes unchanged. The `fallback` entries in [results.json](results.json) count axis-level fallbacks, including degenerate windows and conservative numerical checks. All fallback and unchanged rows remain in the score. The evaluation script prints median and 95th percentile wall time for a call on NumPy inputs. On one Linux Arm64 CPU run the five-row linear handoff measured 0.29 ms median and 0.32 ms at the 95th percentile for SO. OpenArm measured 0.62 ms and 0.67 ms. Those timings exclude inference, queue locks and any device transfer. They are machine-specific and are not a control deadline.

## Did the task improve?

No success gain appeared in these 80 runs. The [simulator check](simulate.py) uses actual LeRobot 0.7.1 aligned replacement, 50% overlap weights over five positions and the same seeds as the [prior controller comparison](../controls/README.md). Both variants hold the initial pose while waiting for the first reply. The runtime trims zero rows at startup and five on later replies. It verifies this and the arithmetic for every overlap. The revised variant reads the proposed arm positions and computes a candidate. Only those positions change. The grippers use the queue directly and both variants replan after the editable prefix. Unlike the fixed-input replay, the next ACT query sees each trial’s own rendered image and measured state.

There are 20 initial seeds per query interval, 20–39, reused across methods and intervals. All use the [ALOHA cube transfer task](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/tasks/sim.py), 50 Hz, five ticks of simulated delay and the standard six-second deadline. The score requires left-finger contact while the cube is off the table. Only physics advances simulated time. CPU inference, rendering and optimization take additional wall time.

| Query every | Method | Success | Command step | Command Δ³ | Simulated joint step | Simulated joint Δ³ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 25 ticks | LeRobot 50 / 50 | 2/20 | 97.8 | 241.4 | 83.8 | 139.5 |
| 25 ticks | + revision | 2/20 | 91.4 | 133.3 | 100.7 | 169.2 |
| 90 ticks | LeRobot 50 / 50 | 8/20 | 84.7 | 124.2 | 74.1 | 92.2 |
| 90 ticks | + revision | 7/20 | 76.8 | 119.5 | 72.9 | 89.7 |

Entries are medians of trial maxima over all 12 arm joints in mrad per tick or mrad per tick³. Each includes the initial pose and runs to success or timeout. All 40 unmodified runs reproduced the earlier success, peak command step and peak simulated joint step exactly. At 90-tick queries, [seed 35](https://sige0002.github.io/chunkservo/handoff.html#seed=35&stride=90) changed from success to timeout. No seed gained success. The earlier Ruckig adapter achieved 4/20 and 11/20 under different startup handling and explicit limits. It remains a strong option when those limits are known.

The local checks concern five position samples under fixed boundary conditions. They do not constrain a new observation, contact, future predictions or physical joint motion. The distinction is important when considering [RTC](https://arxiv.org/abs/2506.07339) and recent [success and smoothness evaluations](https://arxiv.org/abs/2612.10747). Our experiment uses ACT without flow guidance, inpainting or temporal ensembling.

## Reproduce

Run from the repository root. The included ALOHA recording, the saved trial summary and the viewer need only the base package and Node for the viewer check.

```sh
python -m pip install .
python benchmarks/handoff/evaluate.py --simulation benchmarks/handoff/trials.jsonl
python benchmarks/handoff/rms.py
python benchmarks/handoff/sensitivity.py
python web/build_handoff.py
node web/check.js
```

For fresh inputs use a separate Python 3.12 environment. The recorder downloads roughly 650 MB of model files, actions, metadata and videos into the specified cache. It checks the source bytes before loading local weights. Use a fresh cache. The full five-camera pass can take tens of minutes on a CPU. Different processors, decoders and library builds may yield different predictions.

```sh
python -m pip install . 'numpy==2.5.5' 'daqp==0.12.1' 'lerobot==0.7.1' \
  'torch==2.15.0' 'torchvision==0.29.2' 'av==19.1.0' 'pyarrow==27.0.0' \
  'ml-collections==1.1.0' 'rich==15.0.0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d)
python benchmarks/handoff/record.py "$cache"
rail="$cache/rail"
revision=6ab71e03e3e7093163ce6115264647237b0b9332
mkdir -p "$rail/client/core" "$rail/client/utils"
for file in core/inter_chunk_fuser.py utils/util.py
do
  curl -fsSL "https://raw.githubusercontent.com/CMCC-TAO/open-rail/$revision/client/$file" -o "$rail/client/$file"
done
python benchmarks/handoff/evaluate.py --cache "$cache" --rail "$rail" \
  --simulation benchmarks/handoff/trials.jsonl --rows "$cache/switches.json" > "$cache/results.json"
python benchmarks/handoff/duration.py --cache "$cache" --rail "$rail" \
  --rows "$cache/duration.jsonl" > "$cache/duration.csv"
python benchmarks/handoff/rms.py --cache "$cache" \
  --rows "$cache/rms.jsonl" > "$cache/rms.csv"
python benchmarks/handoff/sensitivity.py --cache "$cache" \
  --rows "$cache/sensitivity.jsonl" > "$cache/sensitivity.csv"
```

The optional `--rail` path imports the two upstream files after checking their hashes. Use a clean directory for this external code. For simulator reruns, install the dependencies below and provide a suitable MuJoCo renderer. We used OSMesa on Linux Arm64. This step downloads the ALOHA model through [the pinned loader](../act_record.py).

```sh
python -m pip install 'gym-aloha==0.1.5' 'gymnasium==1.4.0' 'mujoco==3.8.1' 'dm-control==1.0.41'
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
python benchmarks/handoff/simulate.py "$cache/aloha" "$cache/trials.jsonl"
python benchmarks/handoff/evaluate.py --simulation "$cache/trials.jsonl"
```

Only the aggregate statistics and simulator outcomes are distributed here. The [viewer](../../docs/handoff.html) uses the earlier, separate ALOHA recording included in this repository.
