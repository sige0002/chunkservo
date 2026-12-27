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
