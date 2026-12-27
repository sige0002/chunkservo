# Where delay changes a decision and where it changes a task

An [industrial-arm user](https://github.com/huggingface/lerobot/issues/4229) reported jerky motion while resampling policy outputs at 125 Hz. [Another user](https://github.com/huggingface/lerobot/issues/1834) reported much slower asynchronous operation than expected. There are two different questions. Would a fixed prediction still be usable at a later time? Would the next prediction and the outcome change if the robot followed a different path?

We ran both experiments. The first replays **measured CPU inference times** and fixed ACT outputs. The second runs **new ACT inference after each observation** in a simulator with prescribed latency. Neither used physical hardware.

## A delayed arrival and a delayed publication

We used the [LeRobot ACT checkpoint](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f) and the first episode of its [ALOHA transfer-cube training set](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/6a43d500f101255823a9d2b9dc244eeb01a2cd31). This episode tests the timed interface. It gives no held-out performance estimate.

The [recorder](../benchmarks/act_record.py) decodes frames 0, 25, …, 375 in advance and checks image, state and frame times. After a warmup, it hands frames to ACT at nominal 500 ms intervals. Each prediction contains 100 actions at 50 Hz. We retain the 12 arm positions in radians, excluding both grippers. The first row is due at the observation time. One clock measures local handoff to the model, receipt of decoded positions, and the call to commit after planning. This excludes camera, video decoding and network delays.

The [first recording](../benchmarks/act-packets.json) and [four repeated clock traces](../benchmarks/act-clocks.json) share identical predicted arrays. The repeats store `[observed_at, now, ready_at]` for each packet. Measurements used four PyTorch CPU threads on an Arm64 host under variable load. Median arrival times ranged from 300.8 to 369.7 ms across runs. These are example timings, with no claim about normal deployment speed.

We added 25 ms before the planner receives each packet, then repeated the comparison with those 25 ms after receipt. Both schedules finish at **identical publication times**. The underlying predictions and all observation timestamps are fixed. The planner's free terminal mode uses 20 ms knots, a 1.98 s horizon, 20 ms lead, 350 ms age budget, smoothness 64 and illustrative derivative limits of 2 rad/s, 12 rad/s² and 160 rad/s³.

| First trace | Accepted | Lost coverage vs recorded | Largest position difference vs recorded |
| --- | ---: | ---: | ---: |
| Recorded | 12/16 | 0 s | 0 rad |
| Arrival +25 ms | 1/16 | 7.52 s | 0.950 rad |
| Publication only +25 ms | 5/16 | 3.22 s | 0.235 rad |

For packet 5, both shifted decisions occur at 2.834002 s. Moving receipt to 2.832320 s moves the splice to 2.86 s, exceeding the age budget by 9.93 ms. Keeping receipt at 2.807320 s preserves the 2.84 s splice, with 6.00 ms left for publication. Both versions still have 83 target rows at decision time. Try shifting only that packet and inspecting 3.05 s.

```sh
chunkservo compare benchmarks/act-packets.json --packet 5 --arrival-ms 25 --at 3.05
```

A [direct run of LeRobot 0.7.1's replacement queue](../benchmarks/queue_probe.py) gave identical commands in both shifted schedules for all 475 ticks on each recording. This is expected. We passed the same decoded actions to [`ActionQueue.merge`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/rtc/action_queue.py) at the same completion time with `real_delay = ceil((ready_at - observed_at) × 50)`. We popped one action per 20 ms tick and retained the last command if none was available. All 16 replacements per run had rows left. We did not use snapshot correction, a learned continuation or [RTC inpainting](https://arxiv.org/abs/2506.07339).

A few lines checking the splice grid, publication and age deadlines also reproduced **every acceptance decision** in these recordings. The planner calls did not overlap. The [delay report](compare.md) also explains how prior plans continue, when a packet loses influence and how far the reference changes between ticks. [JitterVLA](https://arxiv.org/abs/2610.13628) studies paired replay across controllers. Here the planner stays fixed while we change the delay stage.

The fixed schedules keep every prediction. After the 25 ms shift, **seven** subsequent observations across two recordings occur before the previous result finishes. A single busy worker could skip or queue those requests. A rule that skips observations until the preceding result is ready retains 16, 12, 16, 15 and 16 requests. Treat this as a counterfactual using saved outputs, with no prediction of a live worker's throughput.

### Sensitivity to the age budget

| Maximum age at splice | Recorded | Arrival +25 ms | Publication only +25 ms |
| --- | ---: | ---: | ---: |
| 250 ms | 0/80 | 0/80 | 0/80 |
| 350 ms | 47/80 | 16/80 | 27/80 |
| 500 ms | 75/80 | 73/80 | 48/80 |

All five clock traces are included. They replay the same scene and outputs. The ordering reverses under the larger budget. Changing the threshold after recording reuses the original solve durations even for packets that would now require a different solve. A live worker could take more or less time.

## Closed-loop task results

We used the same [trained ACT](https://arxiv.org/abs/2304.13705) on `gym_aloha/AlohaTransferCube-v0`. The simulator's [standard limit](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/__init__.py) is 300 ticks at 50 Hz. The [reward code](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/tasks/sim.py) awards success for left-finger contact with the cube while it is off the table. It requires no sustained grasp. We ran each condition on seeds 0 through 19.

- **Full chunk** requests ACT every 100 ticks at zero delay, consuming the entire prediction.
- **Queue** requests ACT every 25 ticks. A reply arrives after 0, 5 or 10 ticks. The LeRobot queue replaces pending actions and skips that many rows. At arrival the next command uses the row due on the current tick.
- **Spline** uses the same schedule. It submits the full 100-row prediction at arrival to Chunkservo with the derivative limits above. Solving adds zero simulated time and no lead is reserved. The first position at the splice inherits the earlier reference. Each fitted curve plans a hold by the last timestamp. Later predictions can override it.

In every condition, the simulator starts from its own initial pose and holds until the first reply. Both grippers use the decoded queue directly. Both arms receive new commands on the same ticks. The twelve arm positions determine the step metrics, excluding grippers. Each run receives its own new 640 × 480 top images and measured state. Simulation time advances only with physics. Real CPU time spent rendering, running ACT and fitting a curve does not add to the configured delay.

| Method | Delay | Success | Median largest arm command step | Median largest simulated joint step |
| --- | ---: | ---: | ---: | ---: |
| Full chunk | 0 ms | 14/20 | 73.57 mrad | 65.49 mrad |
| Queue | 0 ms | 8/20 | 119.57 mrad | 106.33 mrad |
| Spline | 0 ms | 4/20 | 40.00 mrad | 41.71 mrad |
| Queue | 100 ms | 6/20 | 142.46 mrad | 128.27 mrad |
| Spline | 100 ms | 7/20 | 40.00 mrad | 41.47 mrad |
| Queue | 200 ms | 7/20 | 188.49 mrad | 206.47 mrad |
| Spline | 200 ms | 7/20 | 40.00 mrad | 41.46 mrad |

Each maximum spans axes and consecutive 20 ms steps, including the transition from the initial pose until success or timeout. All 60 paired spline runs had smaller maximum command changes. The speed limit alone implies a step no larger than 40 mrad. The simulator can move differently.

The task result was mixed. At zero delay, switching to the spline turned five successes into failures and one failure into a success. At 100 ms four improved and three worsened. At 200 ms two changed each way. No packet was rejected. Changing action cadence or smoothing changes the subsequent policy inputs too, so these outcomes do not isolate a single cause.

### Separate seeds and timeout sensitivity

After the first comparison we fixed a 100 ms delay and tested seeds 20 through 39. Two changes were tested separately. Removing the third-difference penalty leaves derivative limits and continuity intact. Requesting a new prediction every 90 ticks leaves five ticks for inference and five more overlapping rows from a 100-row chunk. This cadence changes the policy inputs and the number of inference requests.

The simulator allows 300 ticks by default. The training episode used for our timing check contains 400 ticks. After seeing many timeouts we repeated the 100 cases with the deadline extended to 400 ticks. This exploratory comparison changes the evaluation budget. It does not revise the original result.

| Method | Query interval | Success by 6 s | Success by 8 s | Median extra time among late successes |
| --- | ---: | ---: | ---: | ---: |
| Queue | 25 ticks | 4/20 | 18/20 | 0.81 s |
| Spline | 25 ticks | 4/20 | 17/20 | 1.08 s |
| Spline, no penalty | 25 ticks | 4/20 | 14/20 | 1.03 s |
| Queue | 90 ticks | 12/20 | 19/20 | 0.80 s |
| Spline | 90 ticks | 11/20 | 18/20 | 0.86 s |

The 300-tick prefix of every extended run matched its shorter counterpart on the five recorded checks — step count, success, peak reward, maximum command step and maximum measured joint step. The score gap between queue cadences went from eight successes at 6 s to one at 8 s. **Report the timeout and query interval whenever comparing controllers.** Choose a time limit from the actual task. The extra two seconds may be unacceptable in deployment.

These paired trials cover one simulator and one checkpoint. Neither smoothing nor cadence has a demonstrated general task-success advantage here.

### Stronger controller comparisons

We added [160 closed-loop runs with Ruckig, a step clip and LeRobot aligned replacement with and without blending](../benchmarks/controls/README.md) to the original 340. Ruckig matched both six-second spline counts and made smaller median peak command and joint steps. The step clip matched the 40 mrad median peak arm command step, but all 40 clip runs required jerk above the example cap even with 0.01 rad error. Six-second success counts for the clip were 5/20 and 12/20. No method has a demonstrated general advantage. These 500 runs reuse seeds and include the extended evaluations above.

### Which commands conflict with the limits?

For each of the 20 separate seeds we applied [motion requirements](requirements.md) to the commands sent before the 300-tick cutoff, with a tolerance of 0.01 rad per sample and per arm joint. The stored results use the original powers-of-two and widest strides. The current default adds stride 3. All 20 queue runs with 25-tick queries required a peak above 2 rad/s somewhere, a peak above 12 rad/s² somewhere and a peak above 160 rad/s³ somewhere. At 90-tick queries those counts were 19, 20 and 20. These are lower bounds for a smooth curve that would track the requested samples, independent of the simulator's actual interpolation.

We then asked how much a smoother could change the result **while preserving the current splice state**. At each accepted handoff with a subsequent command tick, we checked the requested arm positions 20 ms later. The [integrated bounds](compare.md#can-smoothing-alone-remove-a-miss) quantify an unavoidable position discrepancy on the worst axis.

| Spline setting | Handoffs with error floor above 0.01 rad | Median floor |
| --- | ---: | ---: |
| 25-tick queries | 231/235 | 0.04789 rad |
| 25-tick queries, no smoothing penalty | 230/235 | 0.04775 rad |
| 90-tick queries | 74/74 | 0.04969 rad |

For those particular starting states, changing the smoothing penalty alone cannot make the next target fit the stated tolerance. A different feedback policy could produce new splice states and targets. A positive error floor does not predict task failure. Many of these episodes still reached the goal given enough time.

## Reproduce

From the repository root, the standard installation is sufficient to inspect the [recorded predictions](../benchmarks/act-packets.json) and summarize [the published runs](rollouts/). The recorder and closed-loop benchmark are optional.

```sh
python -m pip install .
chunkservo compare benchmarks/act-packets.json --arrival-ms 25 --out delay
chunkservo compare benchmarks/act-packets.json --publish-ms 25 --out dispatch
python benchmarks/rollout_summary.py
```

To obtain fresh CPU timings, use a separate environment. The first recording downloads about 275 MB into the chosen cache, including the public weights, Parquet data and AV1 video. The script checks file hashes and loads only local model files with strict tensor matching. Its output file must be new. New measurements depend on hardware and load.

```sh
python -m pip install . 'numpy==2.5.5' 'daqp==0.12.1' 'lerobot==0.7.1' 'torch==2.15.0' 'torchvision==0.29.2' 'av==19.1.0' 'pyarrow==27.0.0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/act_record.py --cache /tmp/act-cache --out recorded.json
chunkservo compare recorded.json --arrival-ms 25 --out local-replay
python benchmarks/queue_probe.py
```

`queue_probe.py` always uses the bundled packets and four sets of repeated clocks, so it reproduces the table independently of your CPU. It checks the real queue against direct timestamp skipping, compares all commands from the two schedules, and checks planner admission against the simple grid calculation.

The [closed-loop script](../benchmarks/act_rollout.py) uses the model from the same cache. Our environment used CPython 3.12 on Linux Arm64 with Mesa software rendering. Use an available MuJoCo rendering backend. For `osmesa` install the system OSMesa runtime. The commands below assume a new `runs` directory.

```sh
python -m pip install 'gym-aloha==0.1.5' 'gymnasium==1.4.0' 'mujoco==3.8.1' 'dm-control==1.0.41'
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2
mkdir runs
python benchmarks/act_rollout.py --cache /tmp/act-cache --out runs/main.jsonl
python benchmarks/act_rollout.py --cache /tmp/act-cache --out runs/holdout.jsonl \
  --first-seed 20 --seeds 20 --delays 5 --methods queue spline no_penalty queue_90 spline_90 --audit
python benchmarks/act_rollout.py --cache /tmp/act-cache --out runs/extended.jsonl \
  --first-seed 20 --seeds 20 --delays 5 --methods queue spline no_penalty queue_90 spline_90 --steps 400
python benchmarks/rollout_summary.py runs
```

The script skips rendering unused views and frames. It still runs physics and reward evaluation every tick. A stock-render check on seed 0 with full chunks at zero delay, queue and spline at 100 ms matched all three output rows exactly. To repeat that check, run twice with `--seeds 1 --methods full_chunk queue spline --delays 5`, adding `--full-render` to one run. Use different output files. Other platforms, rendering backends and tensor libraries may give different outputs. The [summary script](../benchmarks/rollout_summary.py) checks group completeness and the matching 300-tick results across the deadline experiment.

The recordings contain computed outputs and relative times. They exclude camera frames, model weights and hidden state. Original sources include the [checkpoint card](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) and [dataset card](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human).
