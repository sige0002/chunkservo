// Validate the data shown in the static replay without loading a browser.
const assert = require("node:assert/strict");
global.window = {};
require("./runs.js");
const measured = require("../docs/multi-robot-results.json");
assert.deepEqual(window.chunkBench, measured);
const data = window.chunkRuns;
assert.equal(Object.keys(data).length, 42);
let failedTargets = 0;
for (const [key, r] of Object.entries(data)) {
  const delay = Number(key.split("-")[2]);
  assert.deepEqual(
    r.arrivals,
    [0, 30, 60].map((n) => n + delay * 0.15),
  );
  assert.equal(r.positions.length, 151);
  for (const [mode, out] of Object.entries(r.runs)) {
    for (const key of ["p", "v", "j"]) {
      assert.equal(out[key].length, 211);
      assert.ok(out[key].every(Number.isFinite));
    }
    const sq = out.p
      .slice(0, 151)
      .reduce((s, x, i) => s + (x - r.positions[i]) ** 2, 0);
    const msj = out.j.slice(1, 151).reduce((s, x) => s + x * x, 0) / 150;
    assert.ok(Math.abs(Math.sqrt(sq / 151) - out.rmse) < 0.00002);
    assert.ok(Math.abs(Math.sqrt(msj) - out.jerk) < 0.0002);
    assert.ok(
      Math.abs(out.miss - Math.abs(out.p[150] - r.positions[150])) < 0.00002,
    );
    if (mode !== "guard") {
      assert.ok(out.held);
      assert.ok(out.v.slice(150).every((x) => Math.abs(x) < 0.0001));
      assert.ok(
        out.p.slice(150).every((x) => Math.abs(x - out.p[150]) < 0.00002),
      );
    }
    if (mode === "target" && out.miss > 0.1) failedTargets++;
  }
}
assert.ok(failedTargets > 0 && failedTargets < 42);
console.log("42 synthetic scenarios checked with four methods.");

require("./check_handoff.js");
