# Does a smaller joint step help ACT transfer the cube?

A speed clip matched the spline's 40 mrad median peak command step. Ruckig produced a smaller median step in both the commands and simulated joints. **The spline and Ruckig had the same success counts at six seconds.** Changing when ACT replanned or how long the trial ran changed the picture.

[160 additional rollouts](trials.jsonl) · [Run or summarize](run.py) · [Original experiment](../../docs/latency.md) · [Input checksums](inputs.sha256)

## Matched outcomes

Every method used the same 20 initial seeds (20–39), a 50 Hz clock and a five-tick delay (100 ms). ACT predicted 100 actions from each new image and measured joint state. We queried ACT every 25 or 90 ticks in separate runs. Only physics steps advanced simulated time. Inference, rendering and planning took additional CPU time.

Each success count is out of 20. Six seconds is the [standard deadline](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/__init__.py). Eight seconds is an exploratory extension. The [reward](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/tasks/sim.py) requires left-finger contact with the cube while it is off the table. It does not require a sustained grasp.

| Query interval | Method | By 6 s | By 8 s | Peak command step (mrad) | Peak joint step (mrad) | Above V / A / J |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 25 | Queue | 4 | 18 | 166.98 | 136.71 | 20 / 20 / 20 |
| 25 | Spline | 4 | 17 | 40.00 | 41.12 | 0 / 0 / 0 |
| 25 | Clip | 5 | 17 | 40.00 | 56.77 | 0 / 20 / 20 |
| 25 | Ruckig | 4 | 15 | 38.13 | 39.45 | 0 / 0 / 0 |
| 25 | Aligned | 5 | 17 | 169.72 | 118.03 | 20 / 20 / 20 |
| 25 | Blend | 2 | 17 | 97.81 | 83.80 | 20 / 20 / 20 |
| 90 | Queue | 12 | 19 | 89.38 | 72.50 | 19 / 20 / 20 |
| 90 | Spline | 11 | 18 | 40.00 | 41.19 | 0 / 0 / 0 |
| 90 | Clip | 12 | 18 | 40.00 | 54.50 | 0 / 18 / 20 |
| 90 | Ruckig | 11 | 16 | 39.39 | 39.85 | 0 / 0 / 0 |
| 90 | Aligned | 7 | 19 | 89.55 | 75.50 | 19 / 20 / 20 |
| 90 | Blend | 8 | 18 | 84.66 | 74.07 | 19 / 20 / 20 |

Steps are medians of per-run maxima over all twelve arm joints and consecutive ticks through success or six seconds, including the initial pose. Both grippers followed the chosen queue directly and are excluded from these measurements.

**What the totals hide.** At 90-tick queries, Ruckig and the spline each succeeded 11 times by six seconds. Only Ruckig succeeded on seed 32 and only the spline on seed 34. With 25-tick queries and eight seconds, only the spline succeeded on seeds 21, 30, 34 and 36, while only Ruckig succeeded on 37 and 38. The script prints both directions for every comparison. These are paired observations on one simulator task and checkpoint. They do not establish a general success advantage or predict hardware behavior.

## How the commands were built

All methods held the simulator's starting pose until the first reply. Observations and later predictions depended on each trial's own motion.

- **Queue and spline** reuse the [300-tick](../../docs/rollouts/holdout.jsonl) and [400-tick](../../docs/rollouts/extended.jsonl) runs. The queue discards five rows on every reply. The spline inherits the current arm reference at the handoff and fits the new prediction subject to velocity, acceleration and jerk limits.
- **Clip** uses the same row schedule as the queue. Each arm command moves toward its requested position by at most 0.04 rad per tick. This matched the median peak step of the spline, yet every clip run required jerk above the example budget to track all its commands within tolerance.
- **[Ruckig Community 0.19.4](https://github.com/pantor/ruckig/tree/v0.19.4)** uses the same queue schedule. Each tick sends the inherited reference and computes the next state on independent axes. It aims for the mean of the positions four ticks ahead, including two ticks on each side and clipping the window to the current prediction. Those settings round the [earlier preview and filter durations](../../docs/multi-robot.md) to 50 Hz. Each target has zero velocity and acceleration. This adapter has no backup to enforce rest at the packet deadline. Both cadences refresh before expiry.
- **Aligned and blend** call [LeRobot 0.7.1 ChunkRuntime](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/inference/execution.py#L539-L581) locally with aligned replacement. It skips already committed actions. At startup it skips zero rows because the queue has consumed none, then five rows on each later reply. Blend mixes the first five overlapping arm targets at equal weight. Both use a 5 s observation-age limit, 2 s refill threshold and fixed query times. Comparing blend to aligned isolates the blend setting. Comparing either to queue also changes startup. We did not use RTC inpainting or ACT temporal ensembling.

## Which targets exceed the budgets?

The final column counts episodes with a positive witness on any arm axis above 2 rad/s, 12 rad/s² or 160 rad/s³. Each count uses the commands sent through six seconds, excluding the initial pose and allowing ±0.01 rad per sample. A zero count gives no proof of feasibility. The test concerns a smooth reference tracking the commands. Simulated joint motion can differ.

**The stored `required_peaks` use the original row spacings.** For `n` commands, these were powers of two up to `n - 1` and the integer parts of `(n - 1) / k` for orders 1, 2 and 3. The current [requirements default](../../docs/requirements.md) also includes stride 3. Repeating that newer default can change the reported peaks. The runner freezes the original spacings and uses the uniform-clock formula directly in NumPy. It counts an exceedance only above the budget plus 1e-6.

## Reproduce

Run from the repository root. Summarizing the saved outcomes, counts above each budget and paired disagreements requires only Python 3.10 or newer. The optional checksum command verifies the scripts and data used for this comparison.

```sh
python benchmarks/controls/run.py
sha256sum --check benchmarks/controls/inputs.sha256
```

Each line of `trials.jsonl` contains one seed, query interval (`stride`), method and delay, with the final outcome and the `first_300` prefix. Aligned and blend also record the row counts trimmed and blended at each reply. The file contains no camera frames or model weights.

For fresh trials, use a separate Python 3.12 environment. We used Linux Arm64, CPython 3.12.12 and Mesa software rendering with the system OSMesa runtime. The [loader](../act_record.py) verifies the pinned [ACT checkpoint](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f) and downloads missing model files into the specified cache. It sets four PyTorch CPU threads. The [camera helper](../act_rollout.py) skips unused views and renders every top image supplied to ACT.

```sh
python -m pip install . 'numpy==2.5.5' 'daqp==0.12.1' 'ruckig==0.19.4' \
  'lerobot==0.7.1' 'torch==2.15.0' 'torchvision==0.29.2' \
  'gym-aloha==0.1.5' 'gymnasium==1.4.0' 'mujoco==3.8.1' 'dm-control==1.0.41' 'PyOpenGL==4.0.0'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2
work=$(mktemp -d)
python benchmarks/controls/run.py --cache "$work/act" --out "$work/smoke.jsonl" --seeds 1 --verify
python benchmarks/controls/run.py --cache "$work/act" --out "$work/trials.jsonl"
python benchmarks/controls/run.py --trials "$work/trials.jsonl" --verify
```

On the recording host we reran all 160 trials with the combined runner. Every outcome, step count, peak reward, peak command and joint step, and aligned runtime count matched the saved rows. The maximum relative difference in the independently recomputed derivative bounds was below 2.2 × 10⁻¹³.

The short run exercises all eight method and interval combinations on seed 20. The full run writes 160 trials. Each output must be a new file. `--verify` compares all outcomes and step measurements exactly. It allows relative error 1e-10 or absolute error 1e-9 on the recomputed bounds for floating-point rounding. Rendering and numerical libraries can change a closed-loop run. Omit `--verify` to summarize a different result. To regenerate the two reference groups, follow the [original rollout instructions](../../docs/latency.md#reproduce) and pass their directory with `--base`. A newly audited holdout may use the newer stride set.
