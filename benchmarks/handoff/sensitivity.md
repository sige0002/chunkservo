# Can rounding change a whole joint?

**Yes.** The same quintic can give slightly different numbers depending on how its coefficients are calculated. Near a peak limit, one evaluation may pass the check and another may make the whole axis revert. Changing the evaluator had a maximum effect of 4.82 native position units on SO and 0.0382 on OpenArm with the default. Both outputs passed all checks against their own proposals.

For a new integration we recommend testing `limit_rms_d3=True` first, at the precision of the actual queue. It changes both the [objective and the acceptance check](../../docs/handoff.md#computation). It also tries small changes before rejecting an axis. This reduced sensitivity here. The option still allows jumps, as the second experiment shows. Inspect changes between consecutive calls before publishing any result.

[All 30 rows](sensitivity.csv) · [Benchmark](sensitivity.py) · [Input recordings and clocks](README.md#what-was-actually-fed-to-the-library) · [Other trade-offs](rms.md)

## Reproduce a large difference with the included recording

Run from the checkout after `python -m pip install .`. No ACT inference is needed for the ALOHA recording.

```python
from benchmarks.handoff import sensitivity
from chunkservo import refine_handoff

_, frame, h, b, y, _ = next(sensitivity.rms.inputs("aloha", None, "intervals"))
alternative = sensitivity.hermite(h, y)
for flag in (False, True):
    a = refine_handoff(h, b[:5], y, limit_rms_d3=flag)
    z = refine_handoff(h, alternative, y, limit_rms_d3=flag)
    print(frame, flag, abs(a.baseline - z.baseline).max(), abs(a.commands - z.commands).max())
    print(a.fallback_axes, z.fallback_axes)
```

At frame 25 on the reference system, the largest proposal difference was 2.22e−16. By default the two fallback lists were `(3, 8)` and `()`. Axis 8 at tick 1 changed from 1.178060 to 1.182347. With the option both lists were empty and the largest command difference was 4.44e−16. The particular switches that change can depend on numerical libraries, processor and compiler.

## Equivalent formulas

The [six-interval proposal](duration.md) solves a linear system for the coefficients of the quintic. We independently evaluated its Hermite basis at the same normalized times, using the same endpoint derivatives and the same final crossfade. In exact arithmetic only the last editable row is blended back toward its target, with weight 4/9. The script checks that the two proposals agree within 1e−11 absolute tolerance, then refines each in float64. It checks each result with no tolerance on its own peak and position limits, and also on its squared Δ³ sums in the optional mode.

Each difference is the maximum absolute change across selected axes and ticks on the same switch, in the source's own units. The counts use the same absolute 1e−7 threshold as the initial investigation. It is a diagnostic threshold, unrelated to any robot limits. In this comparison the counts matched the number of switches with different fallback lists.

| Input | Switches | Largest proposal difference | Largest output difference, default | Default >1e−7 | Largest output difference, option | Option >1e−7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SO | 427 | 3.55e−14 | 4.82 | 106 | 2.56e−13 | 0 |
| OpenArm | 188 | 8.88e−16 | 0.0382 | 107 | 8.22e−15 | 0 |
| ALOHA | 15 | 4.44e−16 | 0.00429 | 9 | 1.33e−15 | 0 |

This was a development case. It motivated setting tiny normalized corrections to zero, leaving room for rounding and retrying small edits after rejection. We retained the earlier default for reproducibility. The two modes have different objectives. This comparison cannot isolate the effect of any one numerical change.

## Moving each proposed position by one representable value

We left the history and targets unchanged. On each of the five editable rows, we used `np.nextafter` in the selected queue precision to move each position one representable value toward its target. Equal entries stayed equal. The input here is the rounded proposal, so the perturbation can be much larger in float32.

The counts below use a separate relative diagnostic. For each switch we compare the largest output difference to **100 times the largest input difference**. The last two columns are maxima in native units. Both modes use identical pairs of inputs.

| Source | Blend | Queue | Default >100× | Option >100× | Maximum, default | Maximum, option |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SO | Linear | float64 | 52 | 1 | 2.89 | 0.297 |
| SO | Linear | float32 | 52 | 0 | 2.98 | 0.000324 |
| SO | 6Δt | float64 | 157 | 0 | 6.96 | 2.56e−13 |
| SO | 6Δt | float32 | 161 | 0 | 7.08 | 0.000162 |
| OpenArm | Linear | float64 | 56 | 0 | 0.0666 | 1.78e−15 |
| OpenArm | Linear | float32 | 51 | 0 | 0.0375 | 1.43e−6 |
| OpenArm | 6Δt | float64 | 123 | 0 | 0.0380 | 7.99e−15 |
| OpenArm | 6Δt | float32 | 130 | 2 | 0.0416 | 0.00166 |

Over the 615 SO and OpenArm switches reused in four configurations, **782 of 2,460** comparisons exceeded this ratio by default and **3 of 2,460** did so with the option. The set of axes with a fallback changed in 785 and 2 comparisons respectively. Output amplification and fallback changes are different events.

### Remaining jumps with the option

All three cases above the 100× threshold are listed below. Episodes, frames, ticks within the five edited commands and indices within the selected axes are zero-based. The two largest changes coincided with a different fallback decision.

| Source | Blend | Queue | Episode | Frame | Tick | Axis | Input difference | Output difference | Fallback changed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SO | Linear | float64 | 7 | 150 | 4 | 2 | 1.42e−14 | 0.297 | Yes |
| OpenArm | 6Δt | float32 | 3 | 225 | 1 | 10 | 2.38e−7 | 0.00166 | Yes |
| OpenArm | 6Δt | float32 | 13 | 25 | 3 | 10 | 1.19e−7 | 0.0000139 | No |

These are observations on recorded predictions. The checks give no bound on output changes when a prediction, clock, queue cursor, rounding operation or solver changes. They also do not establish stability of any feedback loop.

## Reproduce all cases

```sh
python -m pip install .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/handoff/sensitivity.py
```

The command above uses the bundled recording. To include SO and OpenArm, follow the [recording instructions](README.md#reproduce) through `record.py`. Supply its cache and a new path for the optional diagnostic rows.

```sh
python benchmarks/handoff/sensitivity.py --cache "$cache" \
  --rows "$cache/perturbations.jsonl" > "$cache/perturbations.csv"
```
