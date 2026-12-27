# Can a delayed 50 Hz stream feed a 125 Hz servo?

We replayed recorded Mobile ALOHA actions with artificial packet loss. With both methods required to reach rest by the last available waypoint, **Chunkservo reduced reference RMSE by 11.4% and RMS tick-averaged jerk by 31.5%** versus a tuned, smoothed Ruckig follower with a custom stopping backup. A plain Ruckig position follower had the best aggregate tracking when it could keep moving beyond that deadline.

![A gap in Mobile ALOHA episode 15. Left shoulder position and velocity at packet expiry and recovery.](aloha.svg)

The plot covers the first interruption in the first held-out episode. It shows the joint with the largest recorded range in this interval. The dotted grey trace includes targets that were withheld from the controllers during the gap.

## Test set

We used the [Mobile ALOHA cabinet table](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) from LeRobot. Each of 85 episodes has 1,500 samples at 50 Hz. We used the 12 joint targets and excluded both grippers. The first 15 episodes select parameters by full-stream RMSE. The last 70 provide the scores below. Each includes two gaps and one final expiration.

| Adapter | Full RMSE, mrad | Live RMSE, mrad | RMS jerk, rad/s³ | Moving at expiry |
| --- | ---: | ---: | ---: | ---: |
| Plain Ruckig | **18.450** | 17.056 | 84.65 | 115 / 210 |
| Ruckig with backup | 21.200 | 18.798 | 84.82 | 0 / 210 |
| Ruckig with backup and box filter | 21.217 | 18.828 | 47.54 | 0 / 210 |
| Chunkservo with RMSE-selected weight 0 | 18.656 | **16.084** | 112.58 | 0 / 210 |
| Chunkservo with default weight 64 | 18.808 | 16.182 | **32.57** | 0 / 210 |

All methods used 2 rad/s, 12 rad/s² and 160 rad/s³. These are illustrative command bounds. Chunkservo used 20 ms knots to match this dataset. With the default smoothing weight, the per-episode full RMSE was lower than the filtered backup adapter in 69 of 70 cases. RMS jerk was lower in all 70. Compared with the plain position follower, those counts were 40 and 70. Turning smoothing off slightly improved tracking at a large jerk cost.

- **Full** is the root mean square of position errors against the linearly interpolated logged targets across the entire clock, including the undelivered data. **Live** excludes startup and ticks without an unexpired packet. Episodes have equal weight. A reference that correctly stops during an outage can incur a large full error.
- **Jerk** is the RMS of the change in analytic acceleration over each 8 ms interval, divided by that interval. These are tick averages. The script also checks sampled velocity, acceleration and tick-averaged jerk against their limits.
- **Moving** means any commanded speed or absolute acceleration exceeds 1e−6 in magnitude at the first expired tick. The measurement concerns reference outputs only.

## What the comparison controls

Each 600 ms packet has 31 positions, including the first and last. Packets begin every 200 ms. They arrive after a seeded delay of 4–18 ticks (32–144 ms). Packets 25–27 and 90–92 are suppressed, leaving 141 delivered packets per episode. Both methods start from the first target at rest. This replay uses a logical clock with zero compute and dispatch cost. Each packet is an exact slice of the logged data. No prediction network ran and no revised targets are included. The [synthetic benchmark](../benchmarks/compare.py) covers inconsistent updates separately.

The [Ruckig Community](https://github.com/pantor/ruckig) 0.19.4 adapter recomputes an independent-axis position trajectory each tick, using a preview within the latest packet. Its target velocity and acceleration are zero. Eleven lead times from 0 to 200 ms were tried. The selected lead was 96 ms. The plain version finishes its current trajectory if the packet expires.

The deadline version adds a velocity-interface stop from each proposed next state. It advances only when that backup fits the remaining time. Otherwise it follows the previous backup. The filtered version also averages targets inside the packet with a half-window of 5, 10 or 15 ticks. The selected radius was 5 ticks. These are custom adapters. The results do not cover all possible Ruckig controllers or its commercial tracking interface.

## Reproduce

From the project root with Python 3.12, run the commands below. The [replay](../examples/aloha.py) and [plot](../examples/aloha_plot.py) each fetch and checksum a pinned 9 MB Parquet file. Pass `--parquet PATH` to either script to reuse a local copy. No video or GPU is needed.

```sh
python -m pip install '.[replay]'
python examples/aloha.py
python examples/aloha_plot.py > replay.svg
```

The script prints RMSE in radians. `default_wins` counts individual episodes where the weight-64 spline scores lower on full RMSE, live RMSE and RMS jerk. `rejected` counts rejected packets for Chunkservo and discarded single-tick advances for Ruckig. Those counts use different units.

The source is the [LeRobot Mobile ALOHA dataset](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet), Apache-2.0. The plot and numbers are computed from the position targets. This is an offline comparison on one task. It does not establish physical stopping distance, contact behavior or task success.
