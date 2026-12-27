# Where does an extra 25 ms matter?

The same end-to-end delay can affect a controller differently depending on where it occurs. Arrival time determines which future handoff the planner prepares. Publication time determines whether a prepared handoff can still be used.

Start with the [offline two-axis example](https://github.com/sige0002/chunkservo/raw/main/docs/delay-demo.zip). Extract the ZIP and open `report.html`, or generate it locally.

```sh
chunkservo compare --demo --arrival-ms 100 --out later
chunkservo compare --demo --arrival-ms 100 --at 1.3
```

All 14 synthetic packets still have targets left after the shift. Accepted packets drop from 11 to 7. At 1.3 s the recorded schedule follows packet 5 while the shifted one holds packet 4's final position. Coverage falls by 400 ms, including an extra 100 ms of startup wait. The 1.3 s point and the largest position differences are computed from the active cubics, even between servo ticks.

![Local comparison with both reference curves and the time covered by each plan](delay.png)

## Replay your packets

Use the [existing trace format](integration.md#replay-a-trace) or the [bundled ACT recording](../benchmarks/act-packets.json). Keep one monotonic clock in seconds. Convert normalized actions, unwrap angular positions and remove discrete gripper channels before building the trace. Use software reference limits that match your application. To start from just timed positions see [motion requirements](requirements.md).

```sh
chunkservo compare benchmarks/act-packets.json --arrival-ms 25 --out receive
chunkservo compare benchmarks/act-packets.json --publish-ms 25 --out handoff
chunkservo compare benchmarks/act-packets.json --packet 5 --arrival-ms 25 --at 3.05
chunkservo compare benchmarks/act-packets.json --arrival-ms 25 --from 1.8 --to 2.1 --step 0.01 > window.json
```

- `--arrival-ms` adds milliseconds to `now` and `ready_at` together. Use it for extra inference or transport time before the planner sees a packet.
- `--publish-ms` adds milliseconds only to `ready_at`. Use it for extra computation or dispatch after arrival. The original lead reservation stays fixed.
- Combine the two shifts or use negative values to model a faster path. A shift must preserve `start_time <= now <= ready_at` and `observed_at <= now`. An omitted `ready_at` starts equal to `now`.
- The default selects all packets. Repeat `--packet N` to select zero-based input rows. A shift can change an unselected packet's result by reordering events or overlapping two solves.
- `--strict` returns 3 if any previously accepted packet is rejected. Existing rejections alone do not trigger this comparison check. Processing errors return 2.
- Without `--out` the CLI writes JSON to stdout. Use repeated `--at` or a regular `--from / --to / --step` window for paired samples in place of the packet list.

A replay fixes every observation, action, target time and policy query. It re-runs the actual planner on both schedules. A different proposal can take a different amount of CPU time in a live system. The replay uses the supplied durations and does not model CPU contention. A new controller can change what the camera sees and what a policy predicts next. Test that separately in a [closed-loop environment](latency.md).

## Python

```python
from pathlib import Path
import json
from chunkservo import DelayComparison

trace = json.loads(Path("benchmarks/act-packets.json").read_text())
test = DelayComparison(trace, arrival_ms=25)
print(test.summary["new_rejections"])
print(test.summary["lost_coverage"])
axis = test.axes.index("right_wrist_rotate")
peak = test.summary["position_difference"][axis]
point = test.at(peak["at"])
print(peak, point["delta_q"][axis])
print(test.decisions[1]["shifted"]["reason"])
```

`test.recorded` and `test.shifted` are ordinary [timelines](integration.md#time-queries). `test.window(1.8, 2.1, 0.01)` samples both. Call `test.write("new-path")` to save a report. Each timeline retains accepted plans, target rows and polynomial pieces, so use short diagnostic windows for very long logs. Include the preceding packets necessary to reproduce the boundary state. Starting a new trace resets the reference to rest.

## Read the report

| Output | Contents |
| --- | --- |
| `summary.json` | Accepted and rejected IDs that changed, coverage, first and last handoffs, and per-axis position differences |
| `packets.json` | Recorded and shifted decisions joined by original packet ID, margins and error witnesses |
| `shifted.json` | Full predictions and modified clocks, suitable for `chunkservo replay` |
| `report.html` | Standalone viewer with peak, gap and handoff navigation and all-axis point export |

Files contain motion data. Keep them local when the source is private. Existing outputs are preserved.

**Packet timing.** `rows_at_ready` counts original targets at or after publication, before age, order and fitting checks. A packet can have remaining rows and still miss its deadline. `age_margin_s` is the configured maximum age minus the interval from observation to splice. `publication_margin_s` is splice minus publication. Negative values indicate overruns, subject to floating-point rounding. Margins describe that proposal only. An earlier gate can take precedence.

**Coverage.** `packet` names the published plan. `coverage_packet` names the packet whose active interval supplies its reference. A new plan follows its predecessor until the splice. A later publication with a shorter lead can remove an earlier scheduled splice entirely. A packet covers the half-open interval from effective splice to rest, clipped by the next effective splice. A stationary target can be covered. Initial and terminal holds have no covering packet. Expiry still leaves a position command.

`lost_coverage` contains intervals covered only by the original, `gained_coverage` only by the shifted run. Both can be positive. `internal_gaps` exclude leading and trailing holds. Counts of accepted packets alone cannot recover these durations.

**Continuous position change.** Each run is a sequence of active cubic pieces. The common time range begins at the configured start and ends at the later final decision or rest across both runs. We split at both sets of knots and publications. On each interval the position difference is cubic. Its largest absolute value occurs at an endpoint or a zero of its quadratic derivative. Four-point Gauss–Legendre quadrature integrates the squared difference, a polynomial of degree at most six. RMS is time-weighted. Roundoff can leave tiny differences between identical curves. The values describe the difference between two commanded references, with no tracking feedback.

## Can smoothing alone remove a miss?

For each accepted packet with retained targets after the splice, the report checks rows strictly inside its effective interval. At the boundary, position $q$, velocity $v$ and acceleration $a$ come from the active reference. If those conditions must be inherited, after $h$ seconds a curve respecting the chosen limits $V,A,J$ must lie inside **all three** intervals

$$
q \pm Vh,\quad q + vh \pm Ah^2/2,\quad q+vh+ah^2/2 \pm Jh^3/6.
$$

These follow by [integrating the derivative bounds](https://dlmf.nist.gov/1.4#vi). The largest distance from a target to the individual intervals is a lower bound on its unavoidable position error for that handoff. Each `handoff.error_floor` entry identifies a row, time, derivative limit, target and fitted position for one axis. `null` means no positive witness was found, or no interior rows were available if the handoff itself is null. The calculation allows for floating-point roundoff. It cannot establish joint feasibility.

Use this to identify rows that require changing timing, the inherited state or tracking tolerance. The inputs are **reference** limits. The calculation cannot identify motor limits, establish a safe setting or quantify physical stopping distance.
