# What changes when the next packet is late?

First see the [Mobile ALOHA replay](aloha.md) for recorded joint commands. The synthetic experiments below add controllable packet revisions and a known latent target.

## Shared test

We created **60 held-out streams**, 20 per condition, each with six joint dimensions. At 20 Hz, a packet contains 13 absolute positions including both ends of a 600 ms interval. The observation clock advances 200 ms per packet. A seeded delivery delay of 4–17 servo ticks gives 32–136 ms of latency. All adapters receive the same packets on a logical clock with no compute cost. The output sampling rate is 125 Hz.

- **Clean** supplies exact samples of seeded sums of sinusoids with a smooth starting ramp.
- **Revised** adds a new per-joint offset with standard deviation 17 mrad per packet, independent 4 mrad noise per row and quantization to 8 mrad.
- **Lost** starts with the revised stream and drops two groups of three consecutive packets. The underlying target continues moving while the last supplied trajectory expires.

We used three separate calibration seeds per condition, with equal weight, and chose the settings minimizing latent position RMSE. The fixed default is shown separately. All methods use the same units. The comparison thresholds are ±1.5 rad for position and 2 rad/s, 12 rad/s², 160 rad/s³ for the first three derivatives. Some interpolation methods have no interface for these constraints.

| Adapter | RMSE in mrad | RMS jerk in rad/s³ | Violating ticks | Moved after final expiry | Largest later displacement in mrad |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latest packet, linear | 23.73 | 30,510 | 18,725 | 0/60 | 0 |
| C² quintic interpolant | 26.18 | 994.5 | 26,783 | 0/60 | 0 |
| Open-RAIL minimum jerk | 24.57 | 3,441 | 11,706 | 0/60 | 0 |
| Open-RAIL smooth velocity | 35.21 | 859.0 | 9,904 | 0/60 | 0 |
| vla-governor | 134.77 | 106.4 | 0 | 60/60 | 451.35 |
| Ruckig position | 42.99 | 74.0 | 0 | 60/60 | 64.71 |
| Ruckig velocity | 44.04 | 74.1 | 0 | 60/60 | 34.84 |
| Ruckig position with target slope | 55.94 | 94.4 | 0 | 60/60 | 192.33 |
| Ruckig with minimum duration | 45.70 | 85.3 | 0 | 60/60 | 20.08 |
| Ruckig with stopping backup | 51.76 | 78.5 | 0 | 0/60 | 0 |
| Chunkservo, weight 4 | **47.64** | 81.5 | 0 | 0/60 | 0 |
| Chunkservo, default weight 64 | 48.15 | **53.8** | 0 | 0/60 | 0 |

The default gave up some tracking to reduce jerk. Among the adapters with no observed envelope violation and no later displacement, weight 4 tracked best. Plain Ruckig tracked better over all conditions than either spline weighting. It also continued moving after the packet deadline. The interpolants and Open-RAIL adapters achieved lower position error while exceeding some of the comparison thresholds. The last-point hold added to those adapters can itself produce derivative violations.

| Latent target RMSE, mrad | Clean | Revised | Lost |
| --- | ---: | ---: | ---: |
| Open-RAIL smooth velocity | 6.93 | 15.14 | 58.66 |
| Ruckig position | 9.73 | 19.85 | 71.11 |
| Ruckig with stopping backup | 20.77 | 24.55 | 83.68 |
| Chunkservo, default weight 64 | 4.80 | 16.11 | 81.69 |

The cost of stopping during a blackout dominates the lost-packet condition. A planner that reaches rest early cannot track future motion it never received. When continuing indefinitely toward the last target is acceptable, an online follower may be a better fit.

## Metric definitions

The error is the root mean square of joint position differences to the latent curve from time 0 through 5.6 s, including withheld portions. The [raw results](../benchmarks/results.json) also give RMSE against a linear interpolation of the most recent received packet. All trials have equal length.

All adapters produce positions. We take the first three backward finite differences divided by the corresponding power of the 8 ms interval. Each tick from the fourth sample contributes at most one violation if any position or derivative magnitude exceeds its limit by a relative tolerance of 10⁻⁵. These discrete tests can miss continuous-time violations. RMS jerk uses these third position differences and includes the final 240 ms observation tail. This differs from the ALOHA jerk metric, which can use the two planners' analytic acceleration states.

“Moved after final expiry” means at least one output position changed more than 10⁻⁸ rad relative to its value at 5.6 s, measured over the following 240 ms. An abrupt last-point hold can score zero on this metric. That is why the derivative violations matter.

## Adapters and tuning

- The C² quintic adapter uses SciPy interpolation with the existing command, velocity and acceleration at each splice. It skips 16–250 ms of early targets to ease transitions and clamps both derivatives to zero at the end.
- We ran [Open-RAIL](https://github.com/CMCC-TAO/open-rail/tree/6ab71e03e3e7093163ce6115264647237b0b9332) using its actual polynomial fitting and two inter-chunk fusers. We supplied all six joints as gradual axes, selected degrees 3, 5 or 7, and calibrated seven adaptive factors or four velocity-gain sets. We preserved both endpoint samples at 125 Hz, passed the current position and its finite differences at each splice, and held the last position after exhaustion. [Adapter](../benchmarks/openrail.py) and [results](../benchmarks/openrail.json). This compares the two components and a particular handoff, without the full deployment framework.
- We ran [vla-governor](https://github.com/chuanfeng-he/vla-governor/tree/3fa2874e8f8a252da08d6143b96ff1c637511481) with its own temporal ensemble, stitcher and kinematic shield. We disabled the Cartesian cage, set uniform limits, and time-aligned and upsampled packets to the servo rate before admission. The grid spans seven stitch horizons, two filter choices and five lookaheads. The selected 72-tick span covers the whole remaining packet. Results depend heavily on command rate and stitching.
- We ran [Ruckig Community](https://github.com/pantor/ruckig) with 13 preview leads from 0–320 ms. The position and stopping-backup adapters include optional five- or nine-point Savitzky–Golay smoothing. The velocity adapter asks to close the preview position error over the preview duration. The slope and minimum-duration variants use packet-derived target velocities. Minimum duration also enables time synchronization. The other variants use independent axes.
- The Ruckig backup adapter checks if a separate velocity-to-zero trajectory from the proposed next state could still finish before packet expiry. If it cannot, the adapter follows its previous backup. This logic is specific to the benchmark. We did not evaluate Ruckig Pro tracking.
- Chunkservo uses 25 ms knots and the same limits throughout. Only the smoothing weight varies. The seven candidate weights span 0–1,024.

These results apply to the tested configurations. They do not compare task success, end-effector accuracy, power, physical stopping or all possible controller designs.

## Reproduce

Run from a local checkout with Python 3.12. The [main script](../benchmarks/compare.py) uses NumPy 2.5.5, SciPy 1.18.1, DAQP 0.12.1 and Ruckig 0.19.4 for the recorded run.

```sh
python -m pip install '.[bench]' 'numpy==2.5.5' 'scipy==1.18.1' 'daqp==0.12.1'
python -m pip install 'vla-governor @ https://codeload.github.com/chuanfeng-he/vla-governor/tar.gz/3fa2874e8f8a252da08d6143b96ff1c637511481'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/compare.py --output comparison.json
```

For Open-RAIL use the same environment plus three upstream files. The script checks the files against their SHA-256 digests before importing them.

```sh
python -m pip install 'ml-collections==1.1.0' 'rich==15.0.0'
rail=$(mktemp -d)
revision=6ab71e03e3e7093163ce6115264647237b0b9332
mkdir -p "$rail/client/core" "$rail/client/utils"
for file in core/inter_chunk_fuser.py core/intra_chunk_smoother.py utils/util.py
do
    curl -fsSL "https://raw.githubusercontent.com/CMCC-TAO/open-rail/$revision/client/$file" -o "$rail/client/$file"
done
python benchmarks/openrail.py "$rail" --output rail-results.json
```

## Check the implementation

```sh
python -m pip install '.[test]'
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/timing.py
```

The [timing script](../benchmarks/timing.py) measures the synchronous Python planner and sampler after 50 warm-up packets. On one Linux aarch64 host with CPython 3.12.12, 1,000 packets of 31 positions for 14 joints gave 249 µs median and 296 µs p99 per plan. Python sample time was 9.4 µs median and 11.9 µs p99. All packets were accepted. This excludes policy inference, transport, actuator I/O and scheduling delays. It is a measurement on one host, with no worst-case guarantee.

The [independent checks](../tests/test_independent.py) use SciPy B-splines and SLSQP. The [native test](../tests/test_native.py) compiles C++17 and compares sampled states and the terminal hold with Python.

## Related work and user reports

- The [LeRobot 125 Hz deployment discussion](https://github.com/huggingface/lerobot/issues/4229) and [whole-chunk validation request](https://github.com/huggingface/lerobot/issues/4240) motivated the input and diagnostic workflow.
- [RTC](https://arxiv.org/abs/2506.07339) and [SEAM](https://arxiv.org/abs/2607.04609) improve consistency inside policy inference. A command layer still needs to interpret timestamps, hand off to the servo and respond to missing results.
- [VLA-RAIL](https://arxiv.org/abs/2512.24673) studies intra-chunk smoothing and inter-chunk continuity. [Convex Chunk Fusion](https://github.com/bbbbhua1/convex-chunk-fusion) uses jerk regularization and trust regions. [RACE](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fab80bb9d97e9b9ff5c19f91f72838c6-Abstract-Conference.html) targets faster execution through retiming. Chunkservo keeps a common time base and imposes a terminal rest constraint.
- [ROS 2 joint trajectory control](https://control.ros.org/rolling/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html) already includes interpolation and optional cancel behavior. If downstream software changes the planned curve, validate the result at that boundary.
