# Stop at the last target

A policy can stop sending chunks just before a handoff. A zero-velocity reference at expiry still leaves an important question. How far is the hand from the last requested joint configuration?

Use `terminal="target"` for meaningful packet endpoints. It spends some tracking accuracy and smoothness to approach that position. Keep `terminal="free"`, the default, for speculative forecasts whose final samples should have no special status. No option predicts what the policy would have sent next.

## Four transfer tasks

We selected settings on Mobile ALOHA Cabinet and froze them before running **143 other ALOHA episodes**. Each episode includes two artificial packet gaps and a final expiry. At each of the 429 deadlines, success requires **all 12 joint references** to be within 0.1° of that packet's last target with absolute velocity and acceleration at most 1e−6 in radians and seconds.

| Controller adapter | Rest | Rest and target | Full RMSE (mrad) | RMS jerk (rad/s³) |
| --- | ---: | ---: | ---: | ---: |
| Ruckig preview | 222 | 222 | **14.154** | 90.77 |
| Ruckig filtered with stop backup | 429 | 87 | 17.450 | 47.29 |
| Ruckig fastest point to point | 427 | 427 | 55.785 | 100.43 |
| Ruckig synchronized to packet end | 428 | 428 | 28.439 | 47.95 |
| Ruckig endpoint backup, shared decision | 429 | **429** | 23.403 | 52.16 |
| Ruckig endpoint backup, per axis | 428 | 428 | 16.175 | 93.37 |
| Ruckig filtered endpoint backup, per axis | 428 | 428 | 16.200 | 52.06 |
| Chunkservo free | 429 | 38 | 15.399 | **21.46** |
| Chunkservo target | **429** | **428** | 16.161 | **28.60** |

The closest comparison here is filtered per-axis Ruckig. Both achieved 428 target-and-rest outcomes. Chunkservo reduced RMS tick-averaged jerk by **45.1%** and had nearly identical full tracking error. The shared-decision backup won on endpoint count. This is a comparison of specific adapters around [Ruckig Community 0.19.4](https://github.com/pantor/ruckig). Other strategies and commercial products can behave differently.

### One large miss matters

| Source | Episodes | Chunkservo target and rest | Worst endpoint error | Per-axis filtered Ruckig target and rest |
| --- | ---: | ---: | ---: | ---: |
| [Static Coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) | 50 | 150 / 150 | 0° | 150 / 150 |
| [Mobile Chair](https://huggingface.co/datasets/lerobot/aloha_mobile_chair/tree/95a969f868bd2179b36dc7a2721697cd49455530) | 55 | 165 / 165 | 0° | 165 / 165 |
| [Mobile Elevator](https://huggingface.co/datasets/lerobot/aloha_mobile_elevator/tree/015f899eb28089c3b9d0328345875e89157471f5) | 20 | 60 / 60 | 0° | 60 / 60 |
| [Mobile Shrimp](https://huggingface.co/datasets/lerobot/aloha_mobile_shrimp/tree/6e828202059d2cc204b61ff968c232d202127a34) | 18 | 53 / 54 | 10.63° | 53 / 54 |

The one missed Shrimp endpoint was a **10.63°** worst-axis error at rest. The filtered per-axis adapter was still moving and its largest endpoint error over all deadlines was **0.31°**. Do not use aggregate RMSE to decide whether a handoff is acceptable. Inspect `update.endpoint_error` before relying on a candidate. Supply `max_endpoint_error=np.deg2rad(0.1)` for a hard admission criterion on every packet. A rejected packet leaves the previous plan active. The benchmark used **no hard error gate**. Imposing one changes subsequent decisions and can increase rejections substantially.

## Protocol

Inputs are absolute joint targets from public recordings, omitting grippers. All other conditions follow the [Cabinet replay](aloha.md). The action slices are perfect 600 ms previews at 50 Hz. A new packet starts every 200 ms with simulated 32–144 ms delays, six suppressed packets and no solve cost. The 125 Hz measurement clock, 20 ms spline knots, velocity 2 rad/s, acceleration 12 rad/s² and jerk 160 rad/s³ are the same on every task. The script checks sampled limits and scores all ticks including the gaps. Full RMSE and tick-averaged jerk are roots of the mean per-episode mean squares. Every episode gets equal weight. These are **reference outputs**. We never ran a policy or robot, measured tracking feedback, or tested contact, collision or task success.

- **Direct** Ruckig trajectories aim at the final position with zero speed and acceleration, either as fast as possible with independent axes or synchronized with a requested minimum duration equal to remaining time.
- **Endpoint backup** attempts one preview-tracking step per tick. It advances only if an immediate point-to-point trajectory from that step can reach the final position by expiry. Otherwise it follows its stored backup. The shared version takes a common decision. The independent version lets each joint progress separately. A new packet seeds each backup with a direct trajectory, which may itself need more time than remains.
- **Tuning** used the first 15 Cabinet episodes and a 7 × 4 grid of preview leads and filter radii. Minimum full RMSE selected 15/15 ticks for the shared guard and 9/0 for independent guards. We include 9/5 as the lowest-RMSE filtered independent variant. Earlier plain and stop-backup settings remain fixed. Chunkservo uses its existing weight 64. We inspected the other 70 Cabinet episodes during development of the endpoint fallback, so those 70 are excluded from the transfer comparison. With the revised algorithm they score 210 / 210 at rest and target versus 50 / 210 for free mode.

See [results by task and adapter](endpoint-results.json) and [the implementation](../examples/endpoints.py). `rejected` on the filtered stop backup counts discarded ticks. For spline modes it counts rejected packets.

## Reproduce

Use Python 3.12. Each script invocation downloads a pinned, checksum-verified table unless passed `--parquet FILE`. Adjust `--jobs` to your available CPU cores.

```sh
python -m pip install '.[replay]'
python examples/endpoints.py --tune --jobs 4
python examples/endpoints.py --tune --axis --jobs 4
mkdir -p results
for task in cabinet chair elevator shrimp coffee
do
  python examples/endpoints.py --task "$task" --jobs 4 --json "results/$task.json"
done
python examples/pool_endpoints.py results
```

## When the ranking reverses

Run `python examples/ramp.py` after installing `.[replay]`. The [script](../examples/ramp.py) starts one stationary joint, sends a single 0.25 rad linear ramp of 31 rows at 50 Hz and varies arrival from 32 through 144 ms in 8 ms steps. The reference clock is 125 Hz. Both methods finish at the endpoint at rest by 600 ms. The spline uses target mode, 20 ms knots and weight 64. The Ruckig adapter uses the same guard, lead 9 and radius 5 as above.

| Arrival at 64 ms | Position RMSE, mrad | RMS of tick-average jerk, rad/s³ | RMS of continuous jerk, rad/s³ |
| --- | ---: | ---: | ---: |
| Chunkservo | 25.290 | 122.207 | 123.158 |
| Ruckig with filtered guard | 23.022 | 112.567 | 151.202 |

The adapter has lower position error in **10/15** delays and lower tick-average jerk in **10/15**, with six joint wins. The spline has lower continuous jerk RMS in **15/15**. These are related trials of one synthetic ramp. The adapter can respond on the arrival tick. At 64 ms the spline splices at 80 ms.

Tick averages use the change in acceleration over each 8 ms interval. The continuous comparison integrates squared jerk of the spline pieces and assumes each accepted Ruckig trajectory runs between ticks, including its internal switches. The script verifies the reconstructed Ruckig states against the tick adapter. A controller that reconstructs a different curve from tick samples can have different peaks and RMS. A final quintic example also shows a known generating polynomial beating the spline on its own motion.
