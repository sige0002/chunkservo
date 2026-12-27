# Chunkservo

**Can a smooth trajectory follow your policy's targets on time?** Give Chunkservo a joint-position CSV or a local LeRobot episode. Find the rows that force a large speed, acceleration or jerk. With software limits, get a lower bound on the duration and an explicit curve you can check independently.

[**Inspect a real OpenArm target**](https://sige0002.github.io/chunkservo/requirements.html#at=4.8&axis=0&quantity=jerk) · [Delay replay](https://sige0002.github.io/chunkservo/delay.html) · [Outage simulator](https://sige0002.github.io/chunkservo/) · [日本語](docs/ja.md)

An OpenArm action trace takes **9.86 seconds** on its original clock. Allowing ±0.01 at each sample, the targets still need **at least 19.8861 s** under the example caps. A checked cubic works at **21.1941 s**. The shortest possible duration is somewhere between those values. The result is for one logged action coordinate, uniform time scaling and free endpoint derivatives.

[![Rows 237 to 243 of the OpenArm episode. Jerks forced by shared position constraints exceed the example limit.](docs/requirements.png)](https://sige0002.github.io/chunkservo/requirements.html#at=4.8)

## Reproduce it in a minute

```sh
python -m pip install 'chunkservo[analysis] @ git+https://github.com/sige0002/chunkservo'
curl -fsSL https://raw.githubusercontent.com/sige0002/chunkservo/main/examples/openarm126/targets.csv -o targets.csv
chunkservo requirements targets.csv --limits 2 12 160 --tolerance .01 --bracket --substeps 4 --report motion.html
chunkservo verify motion.html --against targets.csv --at 10.32
```

Open `motion.html` to inspect any row. `verify` checks the embedded evidence against the source without running a solver. `--at` samples the checked cubic at a time in **scaled seconds**, including between rows. The HTML contains the selected positions. [Input and source license](examples/openarm126/NOTICE.md) · [Download the report](https://raw.githubusercontent.com/sige0002/chunkservo/main/docs/requirements.html)

## What do I need?

| Starting point | Try |
| --- | --- |
| Positions and time, no motor parameters | `chunkservo requirements actions.csv --tolerance .01` |
| A specific part of an episode | `chunkservo requirements actions.csv --axis wrist --from 4.74 --to 4.86 --tolerance .01 --refine` |
| Local LeRobot v3 data | Install `[analysis,tables]`, then `chunkservo requirements ./my_dataset --episode 126 --axis right_joint4 --tolerance .01 --refine` |
| A budget to enforce in a test | Add `--limits 2 12 160 --strict` to exit with code 3 on a proved conflict. A zero status can be inconclusive. |
| Late policy predictions | `chunkservo compare --demo --arrival-ms 100 --out later` |

CSV columns are `time,wrist,elbow` or any unique joint names following `time` in seconds. Use absolute, unwrapped positions. Exclude grippers and discrete channels. The offline check assumes a tolerance at each timestamp. It does not check collisions, torque, actuator tracking, task success or the ability to stop at an endpoint. [Derivation, limits and Python API](docs/requirements.md)

## When does the extra analysis help?

On **508 episodes** with illustrative caps, unequal finite differences found 299 conflicts. Shared position constraints proved **308**. For the remaining **200** episodes a verified cubic met the original clock. A per-axis search over smoothing windows and two endpoint conventions reached 88. A matched [Drake optimization](docs/extra-tables.md#comparison-with-drake) reached the **same 200**. You can use Drake for custom constraints. Chunkservo packages a two-sided time estimate, the conflicting rows, a portable verifier and between-sample queries in a single workflow. It can take seconds per episode. [All outcomes, stronger controls and runtimes](docs/extra-tables.md)

## Separate inference delay from publication delay

In [the interactive replay](https://sige0002.github.io/chunkservo/delay.html), adding 100 ms before the planner receives each packet cuts accepted updates from **11 to 7**, even though all 14 have targets left. At 1.3 s one reference follows packet 5 while the other holds packet 4's final position. [Download the offline ZIP](https://github.com/sige0002/chunkservo/raw/main/docs/delay-demo.zip).

```sh
chunkservo compare trace.json --arrival-ms 25 --out receive
chunkservo compare trace.json --publish-ms 25 --out publish
chunkservo compare trace.json --packet 5 --arrival-ms 25 --at 3.05
```

In a [recording of trained ACT predictions](benchmarks/act-packets.json), both 25 ms shifts produced identical outputs on all 475 ticks of LeRobot's replacement queue with timestamp skipping. Our planner accepted 1 versus 5 of the same 16 packets. A late arrival moves the planned handoff. A late publication can miss it entirely. [Inspect the clocks, reasons and unavoidable tracking errors](docs/compare.md).

**Check task outcomes too.** On an ALOHA cube-transfer simulation with 100 ms of delay, the spline reduced the largest one-tick command change in all 20 paired runs. Task success was 7/20 versus 6/20 for the queue. At zero delay the queue won 8/20 versus 4/20. [Reproduce the comparison and see the sensitivity to policy cadence and task timeout](docs/latency.md).

With separate seeds and the same 100 ms delay, [Ruckig and Chunkservo](benchmarks/controls/README.md) each succeeded 4/20 times at six seconds with 25-tick replanning, and 11/20 with 90-tick replanning. Ruckig had smaller median peak command steps. The 500 simulator rollouts, including repeated seeds and deadlines, show no general task-success advantage.

## Generate a bounded reference

Pass an array of absolute joint positions, the original observation time and the action period. Choose software limits for speed, acceleration and jerk. No GPU or ROS installation is required.

Change the delay, policy rate and motion in the [browser comparison](https://sige0002.github.io/chunkservo/?case=reach&delay=200). Each of the [42 synthetic scenarios](web/generate.py) uses the actual Python solvers. At 200 ms of delay on the fast reach, target mode stops 9.16° short. The Ruckig backup is closer to the goal and still moving at the deadline.

Run a two-joint example that includes a delayed solve, an out-of-order packet and an inference outage.

```sh
uvx --from git+https://github.com/sige0002/chunkservo chunkservo demo --terminal target --out run
```

Open `run/report.html` to scrub the timeline and inspect each decision. The demo runs offline after installation. [Download the demo ZIP](https://github.com/sige0002/chunkservo/raw/main/docs/demo.zip), extract `demo.html` and open it without Python.

## Inspect the reference between servo ticks

[Jump to 539 ms in the two-joint trace](https://sige0002.github.io/chunkservo/packets.html#at=0.539&axis=1). An out-of-order packet has just been rejected. The cursor shows the accepted plan still driving the reference, and the packet log explains the rejection. Enter a time in seconds and choose **Save JSON** for all axes. The separate [method comparison](https://sige0002.github.io/chunkservo/?case=reach&at=0.42) snaps to the nearest stored 150 Hz tick.

```sh
chunkservo demo --at 0.0605 --at 0.539
chunkservo replay run/trace.json --from 0.53 --to 0.55 --step 0.001 > window.json
```

```python
import json
from pathlib import Path
from chunkservo import Timeline

trace = Timeline(json.loads(Path("run/trace.json").read_text()))
point = trace.at(0.539)
print(point["packet"], point["last_decision"], point["q"], point["jerk"])
```

Time queries return the actual cubic reference at a planning-clock time. The offline timeline uses the plan published at that instant. A later solve cannot change the past. This matters when a packet arrives between ticks, misses its publication deadline or is rejected. [Clock, prefix and peak semantics](docs/integration.md#time-queries)

## Can I use my policy?

`joint_positions` accepts a postprocessed NumPy array or PyTorch tensor shaped `[T, D]` or `[1, T, D]`. It also accepts a mapping with an explicit key. Select axes in planner order and leave grippers out.

```python
import numpy as np
from chunkservo import joint_positions

# Example reply from a policy with six joints and one gripper per arm.
reply = {"actions": np.zeros((31, 14))}  # Replace with a decoded policy reply.
q = joint_positions(reply, key="actions", width=14, axes=[*range(6), *range(7, 13)])
```

Use **absolute joint targets** in the same units as the planner. The adapter preserves every row and checks the layout. Your policy still owns denormalization and action decoding. [Named axes, LeRobot ACT and Diffusion, and openpi examples](docs/integration.md#select-joint-columns)

We replayed **330 episodes outside ALOHA** across five, seven and fourteen joint axes. Compared with our filtered per-axis Ruckig endpoint adapter, Chunkservo target mode had lower RMS tick-averaged jerk on **330/330** episodes and lower path RMSE on **210/330**. The Ruckig adapter reached more targets at rest, **657/660 versus 655/660**. [OpenArm and SO results, failures and reproduction](docs/multi-robot.md)

## What if the next packet never comes?

`terminal="target"` asks the reference to reach the last position and stop by its timestamp. A feasible plan can still miss the target. Set `max_endpoint_error` to reject such a packet if a precise handoff matters. Without that option, you get the actual per-joint residual.

We replayed **143 ALOHA recordings** with delayed and missing packets. A deadline counted only if every one of 12 joint references reached rest within 0.1° of its target. The closest filtered Ruckig adapter and Chunkservo both scored **428 / 429**. At nearly equal path error, Chunkservo reduced RMS tick-averaged jerk by **45.1%**.

| Reference generator | Rest and target | Position RMSE | RMS jerk |
| --- | ---: | ---: | ---: |
| Ruckig endpoint backup, shared decision | **429 / 429** | 23.40 mrad | 52.16 rad/s³ |
| Ruckig filtered endpoint backup, independent joints | 428 / 429 | 16.20 mrad | 52.06 rad/s³ |
| Chunkservo target mode | 428 / 429 | 16.16 mrad | 28.60 rad/s³ |
| Chunkservo free mode | 38 / 429 | **15.40 mrad** | **21.46 rad/s³** |

A separate [straight-ramp test](docs/endpoints.md#when-the-ranking-reverses) favored the Ruckig adapter on **both** position error and tick-averaged RMS jerk for 6 of 15 delays. The jerk ranking changed when we integrated inside each tick.

The one target-mode miss was **10.63°** on a joint. The comparison used no rejection threshold. These are software reference curves with simulated timing. [Read all nine comparisons and reproduce](docs/endpoints.md) · [Original free-mode study](docs/aloha.md) · [Other planners and scope](docs/benchmarks.md)

## Where it fits

A policy may return 31 joint positions at 50 Hz after 100 ms of inference. The first five rows have already elapsed. Starting from row zero puts the robot behind the policy, while jumping straight to row five can introduce a sharp change.

Chunkservo keeps the original clock, skips elapsed rows and fits a cubic spline to the remaining targets. Each new curve inherits the active position, velocity and acceleration. Every accepted curve has a constant tail by the earlier of the last waypoint and the configured observation horizon. If inference stalls, the existing plan already includes that tail. All joints share the same clock and update together.

Use it after an ACT, diffusion or VLA policy returns **absolute joint positions**. Convert deltas or normalized actions first. Keep discrete gripper commands separate. Your controller still owns actual tracking, collision checks and hardware protection.

## Try your own array

```python
import numpy as np
from chunkservo import Limits, Planner

# Example reference limits, in radians and seconds.
planner = Planner(
    q0=[0.0, 0.0],
    limits=Limits(velocity=2.0, acceleration=12.0, jerk=160.0),
    knot_dt=0.02,
    terminal="target",
    max_endpoint_error=np.deg2rad(0.1),
)
t = np.arange(31) / 50
actions = np.column_stack((0.3 * np.sin(4 * t), -0.2 * np.sin(4 * t)))

# Logical replay. The result arrived 100 ms after the observation.
update = planner.submit(actions, observed_at=0.0, now=0.100, period=0.02)
if not update.accepted:
    raise RuntimeError(update.reason)
print(update.skipped, update.rest_at)  # 5, 0.6
print(update.endpoint_error)
print(planner.sample(0.104).q)
print(planner.sample(0.600).holding)  # True
```

Accepting a plan allows tracking error. Inspect `update.peak_error` per joint or set `max_error` to reject a plan whose retained waypoints are too far from the fitted curve. Rejections preserve the last accepted plan.

For asynchronous deployment use **`prepare` then `commit`**, with a fresh clock reading after solving. An in-flight result can miss its splice. [Integration guide](docs/integration.md) · [Two-joint example](examples/bridge.py) · [C++17 sampler](src/chunkservo/include/chunkservo/plan.hpp) · [Mathematics and limits](docs/method.md)

## Debug a handoff

```sh
chunkservo demo --terminal target --out sample
chunkservo replay sample/trace.json --out inspection
```

Edit the example packets or load a [custom JSON trace](docs/integration.md#replay-a-trace). The local report includes a raw target overlay, signed derivative limits, a packet log, the scheduled hold and CSV samples. The replay command never connects to a robot.

![Interactive replay with the late commit selected. The existing plan reaches its scheduled hold before the next accepted packet.](docs/replay.png)

## Status

**Alpha · MIT · Python 3.10+**. The Python planner uses NumPy and [DAQP](https://github.com/darnstrom/daqp). The C++17 sampler uses fixed storage and only the standard library. [Tests and timing](docs/benchmarks.md#check-the-implementation) cover spline evaluation, the native header, deadline handling and a separate numerical optimizer.

This library assumes a stationary initial reference and a shared monotonic clock. It does not estimate physical braking, validate effort or collision limits, monitor tracking errors or issue drive commands. A stopped reference cannot support an unpowered arm. Verify the downstream controller, interpolation and independent protections separately.
