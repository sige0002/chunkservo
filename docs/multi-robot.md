# Five, seven and fourteen joint axes

Does the smoothness result transfer beyond ALOHA? We took the [endpoint replay](endpoints.md) settings to **330 public episodes** with different joint layouts and two source rates. On the default latency schedule, Chunkservo target mode reduced RMS tick-averaged jerk in **330 of 330** episodes compared with the filtered per-axis Ruckig backup. It improved path error in **210 of 330**. Ruckig reached two more endpoints at rest.

These are offline reference curves from reported joint positions with simulated packet arrival times. No learned policy or physical robot ran in this experiment. The [framework examples](integration.md#run-the-framework-checks) separately exercise real LeRobot ACT and Diffusion inference and the openpi client.

## What went into the planner?

| Public table and pinned revision | Source | Episodes | Layout before selection | Planner columns, zero-based |
| --- | --- | ---: | --- | --- |
| [Anvil OpenArm block](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block/tree/1e79c38034872b73e29fc033654d0bb21705a879) | Real, 50 Hz | 250 | Gripper, seven right joints | 1–7 |
| [LeRobot SO pick-and-place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | Recorded, 30 Hz | 50 | Five joints, gripper | 0–4 |
| [Enactic OpenArm 2 cube](https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot/tree/c37b77992de5004bf0f6f582cbe2e369fc8f9fe4) | MuJoCo, 30 Hz | 30 | Right seven, gripper, left seven, gripper | 8–14 then 0–6 |

The SO repository is named `svla_so101_pickplace` but the pinned metadata reports `so100_follower`. We retain that distinction. The source `.pos` coordinates stay in the logged device convention. The [SO follower driver](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) supports multiple position scales. We do not infer degrees or radians from the numbers.

All **15,089 delivered chunks** passed through [joint_positions](../src/chunkservo/actions.py) before planning. We used a two-dimensional `actions` field for Anvil, a singleton batch for SO and a batched `action` field for Enactic. These are synthetic wrappers around the stored values. Every selected matrix had to equal the independently indexed columns above exactly. All grippers were excluded.

## Results

The comparison below uses the filtered per-axis [Ruckig Community 0.19.4](https://github.com/pantor/ruckig) endpoint backup. Its individual decisions let each axis keep following preview targets until it must take its stopping trajectory. See [all five methods and unrounded scores](multi-robot-results.json).

| Source | Generator | At rest | Rest and target | Path RMSE | RMS jerk | Worst endpoint error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anvil | Ruckig | 497/500 | **497/500** | 0.02441 | 44.85 | **0.00642** |
| Anvil | Chunkservo target | **500/500** | 495/500 | **0.02433** | **34.35** | 0.09521 |
| SO | Ruckig | 100/100 | 100/100 | **4.082** | 6504 | <1e−10 |
| SO | Chunkservo target | 100/100 | 100/100 | 4.127 | **5517** | <1e−10 |
| Enactic | Ruckig | 60/60 | 60/60 | 0.03640 | 62.87 | <1e−10 |
| Enactic | Chunkservo target | 60/60 | 60/60 | **0.03636** | **55.56** | <1e−10 |

Position metrics use each table's native units and jerk uses those units per second cubed. Compare within each source. We never pool different position scales. The jerk reductions were 23.4%, 15.2% and 11.6% respectively. Path RMSE changed by −0.34%, +1.11% and −0.09%.

**On Anvil, the largest handoff error increased.** Chunkservo stopped on time but missed five endpoints. Its worst miss was more than fourteen times the Ruckig adapter's largest endpoint error. Only 17/50 SO episodes had lower tracking RMSE with target mode. Among the Enactic episodes the count was 16/30, compared with 177/250 for Anvil.

### Changing the objective

- `free` reached rest at all 660 deadlines, with even lower RMS jerk. It hit the endpoint tolerance 266/500 times on Anvil, 56/100 on SO and 13/60 on Enactic.
- `strict` adds a hard `max_endpoint_error` equal to the scoring tolerance. It rejected 1,554 of 12,647 Anvil packets, 366 of 1,711 SO packets and 310 of 731 Enactic packets. The previous curve remains active after rejection. Counting every scheduled deadline, including rejected packets, gave only 430/500, 87/100 and 30/60 hits. An admission threshold alone cannot ensure the latest goal is reached.
- The Ruckig shared backup makes a single decision for all axes. It matched the independent adapter's deadline counts, with higher path RMSE and jerk on all three tables. This comparison concerns these particular adapters and fixed settings.

### Timing sensitivity

We repeated the same episodes with shifted arrival schedules. The rows below share recordings and are correlated. Each seed is added to the zero-based episode index for a separate NumPy random generator.

| Base seed | Target mode rest and target | Ruckig rest and target | Episodes with lower target-mode jerk | Episodes with lower target-mode RMSE |
| --- | ---: | ---: | ---: | ---: |
| 21447 | 655/660 | 657/660 | 330/330 | 210/330 |
| 21448 | 654/660 | 655/660 | 330/330 | 195/330 |
| 21449 | 654/660 | 656/660 | 330/330 | 213/330 |

## Reproduce

From the project root with Python 3.12, run the [script](../examples/multi_robot.py). It downloads about 11 MB of numeric data plus metadata into memory. No images or video files are loaded. It verifies each table's SHA-256, layout, episode boundaries, frames and timestamps. Adjust `--jobs` for available CPU cores.

```sh
python -m pip install '.[replay]' 'numpy==2.5.5' 'pyarrow==27.0.0' 'daqp==0.12.1'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/multi_robot.py --jobs 4
python examples/multi_robot.py --jobs 4 --seed 21448
python examples/multi_robot.py --jobs 4 --seed 21449
```

For an offline run add `--local DIR`. In that directory provide the three pinned `meta/info.json` and `data/chunk-000/file-000.parquet` files as `openarm.json` and `openarm.parquet`, `so101.json` and `so101.parquet`, and `sim.json` and `sim.parquet`. Only aggregate measurements are published here.

1. Each episode starts at rest at its first logged action. Every 200 ms, when a full preview is available, form a 600 ms packet of future logged actions including both endpoints. The forecast is perfect. The planner keeps the original observation and row times.
2. The measurement clock runs at 150 Hz, divisible by both 30 and 50 Hz. Delay each packet by 5–21 ticks uniformly, about 33–140 ms. Suppress three consecutive packets around the middle of each episode. Count two deadlines, one during that outage and one at final expiry. Both adapters have zero simulated solve cost.
3. All methods use a speed limit of `2 × S` units/s, acceleration limit of `12 × S` units/s² and jerk limit of `160 × S` units/s³. The scale factor `S` is 1 for both OpenArm tables and 100 for SO. These are illustrative software settings. No actuator limits are estimated. The spline uses 20 ms knots and smoothness 64. Both Ruckig adapters use our [existing endpoint-backup algorithm](../examples/endpoints.py), rounding the ALOHA preview and box-filter durations to 11 and 6 ticks for the independent version and 18 and 18 for the shared version.
4. At each deadline, the largest absolute velocity and acceleration across all axes must each be at most `1e-6 × S` in the corresponding units. Rest and target additionally requires every axis within `0.002 × S` of the scheduled last row. This native-unit tolerance differs from the ALOHA angle criterion.
5. Track against linear interpolation of the full log, including outages. Jerk is the difference between successive sampled accelerations divided by the tick period. The reported RMS metrics take the square root of the equally weighted mean of the per-episode mean squares. The script checks sampled limits and stops on nonfinite outputs or limit violations. This does not measure hardware motion, collision clearance or task success.
