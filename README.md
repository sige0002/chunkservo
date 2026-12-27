# Chunkservo

**Turn delayed action chunks into smooth joint references that come to rest on time.** Pass an array of absolute joint positions, the original observation time and the action period. Choose software limits for speed, acceleration and jerk. No URDF, motor model, GPU or ROS installation is required.

Run a two-joint example that includes a delayed solve, an out-of-order packet and an inference outage.

```sh
uvx --from git+https://github.com/sige0002/chunkservo chunkservo demo --out run
```

Open `run/report.html` to scrub the timeline and inspect each decision. The demo runs offline after installation. [Download the demo ZIP](https://github.com/sige0002/chunkservo/raw/main/docs/demo.zip), extract `demo.html` and open it without Python.

## Does the deadline cost tracking accuracy?

We replayed **70 held-out Mobile ALOHA episodes** with simulated delays and missing packets. With the same requirement to reach rest by the final available waypoint, Chunkservo reduced position RMSE by **11.4%** and RMS tick-averaged jerk by **31.5%** against our tuned, filtered Ruckig adapter with a stopping backup.

| 12 joint targets at 125 Hz | Position RMSE | RMS jerk | Still moving at expiry |
| --- | ---: | ---: | ---: |
| Ruckig position follower | **18.45 mrad** | 84.65 rad/s³ | 115 / 210 |
| Ruckig + filter + stopping backup | 21.22 mrad | 47.54 rad/s³ | 0 / 210 |
| Chunkservo, 20 ms knots | 18.81 mrad | **32.57 rad/s³** | **0 / 210** |

The plain follower tracked slightly better overall and often moved past the deadline. The test uses recorded targets and simulated timing. It measures generated references only. [Reproduce the experiment](docs/aloha.md) or [compare Open-RAIL, vla-governor and other Ruckig adapters](docs/benchmarks.md).

![Mobile ALOHA cabinet replay, showing the first missing packet interval and the commanded motion when data resumes.](docs/aloha.svg)

## Where it fits

A policy may return 31 joint positions at 50 Hz after 100 ms of inference. The first five rows have already elapsed. Starting from row zero puts the robot behind the policy, while jumping straight to row five can introduce a sharp change.

Chunkservo keeps the original clock, skips elapsed rows and fits a cubic spline to the remaining targets. Each new curve inherits the active position, velocity and acceleration. Every accepted curve has a constant tail by the earlier of the last waypoint and the configured observation horizon. If inference stalls, the existing plan already includes that tail. All joints share the same clock and update together.

Use it after an ACT, diffusion or VLA policy returns **absolute joint positions**. Convert deltas or normalized actions first. Keep discrete gripper commands separate. Your controller still owns actual tracking, collision checks and hardware protection.

## Try your own array

```sh
python -m pip install git+https://github.com/sige0002/chunkservo
```

```python
import numpy as np
from chunkservo import Limits, Planner

# Example reference limits, in radians and seconds.
planner = Planner(
    q0=[0.0, 0.0],
    limits=Limits(velocity=2.0, acceleration=12.0, jerk=160.0),
    knot_dt=0.02,
)
t = np.arange(31) / 50
actions = np.column_stack((0.3 * np.sin(4 * t), -0.2 * np.sin(4 * t)))

# Logical replay. The result arrived 100 ms after the observation.
update = planner.submit(actions, observed_at=0.0, now=0.100, period=0.02)
if not update.accepted:
    raise RuntimeError(update.reason)
print(update.skipped, update.rest_at)  # 5, 0.6
print(planner.sample(0.104).q)
print(planner.sample(0.600).holding)  # True
```

Accepting a plan allows tracking error. Inspect `update.peak_error` per joint or set `max_error` to reject a plan whose retained waypoints are too far from the fitted curve. Rejections preserve the last accepted plan.

For asynchronous deployment use **`prepare` then `commit`**, with a fresh clock reading after solving. An in-flight result can miss its splice. [Integration guide](docs/integration.md) · [Two-joint example](examples/bridge.py) · [C++17 sampler](src/chunkservo/include/chunkservo/plan.hpp) · [Mathematics and limits](docs/method.md)

## Debug a handoff

```sh
chunkservo demo --out sample
chunkservo replay sample/trace.json --out inspection
```

Edit the example packets or load a [custom JSON trace](docs/integration.md#replay-a-trace). The local report includes a raw target overlay, signed derivative limits, a packet log, the scheduled hold and CSV samples. The replay command never connects to a robot.

![Interactive replay with the late commit selected. The existing plan reaches its scheduled hold before the next accepted packet.](docs/replay.png)

## Status

**Alpha · MIT · Python 3.10+**. The Python planner uses NumPy and [DAQP](https://github.com/darnstrom/daqp). The C++17 sampler uses fixed storage and only the standard library. [Tests and timing](docs/benchmarks.md#check-the-implementation) cover spline evaluation, the native header, deadline handling and a separate numerical optimizer.

This library assumes a stationary initial reference and a shared monotonic clock. It does not estimate physical braking, validate effort or collision limits, monitor tracking errors or issue drive commands. A stopped reference cannot support an unpowered arm. Verify the downstream controller, interpolation and independent protections separately.
