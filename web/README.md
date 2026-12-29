# Reproduce the interactive action chunk replay

[Launch the demo](https://sige0002.github.io/chunkservo/). All plots use precomputed solver results. The controls select a motion, policy frequency and inference delay. Exported traces contain seconds, degrees, degrees per second and radians per second cubed. After expiry the target column is blank.

From the repository root, use Python 3.12 and Node 24.

```sh
python -m pip install '.[replay]'
python web/generate.py
node web/check.js
mkdir -p out
cp web/index.html web/style.css web/app.js web/runs.js out/
cp docs/demo.html out/packets.html
python -m http.server --bind 127.0.0.1 --directory out 8080
```

Open [the replay](http://127.0.0.1:8080/). The check recomputes metrics from the exported curves and verifies that the reference holds after the deadline. [The multi-robot table](../docs/multi-robot-results.json) feeds the separate transfer experiment. The browser bundles no recorded joint logs. Its examples are synthetic, without physical feedback, control hardware or a model of the robot.

Use `?at=0.42` to open the comparison at the nearest stored 150 Hz tick. The separate two-joint packet log accepts `packets.html#at=0.539&axis=1` and evaluates active spline pieces between ticks. Regenerate that page by running `chunkservo demo --out run`, copying `run/report.html` to `docs/demo.html`, then replacing the sole `demo.html` member in `docs/demo.zip` with the same file.

## Handoff viewer

Run `python web/build_handoff.py` with the standard package installed to embed [ACT predictions](../benchmarks/act-packets.json) and [paired simulation trials](../benchmarks/handoff/trials.jsonl) in `docs/handoff.html`. The page works offline. The template is `web/handoff.html`. Run `node web/check.js` to verify the payload against both sources, recompute all three peak constraints and check that the viewer includes ties and increases in RMS third differences.

Open [a queue replacement](https://sige0002.github.io/chunkservo/handoff.html#case=1&axis=0&mode=equal&tick=1&order=0&seed=35&stride=90) to compare one joint. The address tracks the switch, joint, original blend, tick, difference order and simulation pair. Select **Save this case** to export all 12 arm coordinates for that window.
