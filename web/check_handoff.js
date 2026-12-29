// Independent checks on the numbers that ship in the offline handoff viewer.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = (name) =>
  fs.readFileSync(path.join(__dirname, "..", name), "utf8");
const input = JSON.parse(read("benchmarks/act-packets.json"));
const page = read("docs/handoff.html");
const match = page.match(
  /<script id="payload" type="application\/json">([\s\S]*?)<\/script>/,
);
assert.ok(match);
const data = JSON.parse(match[1]);
const expected = read("web/handoff.html").replace(
  "<!-- DATA -->",
  match[1].trim(),
);
assert.equal(page === expected, true, "rebuild docs/handoff.html");
new vm.Script(page.match(/<script>([\s\S]*?)<\/script>/)[1]);
assert.deepEqual(data.axes, input.axes);
assert.equal(data.cases.length, 15);
assert.deepEqual(
  data.trials,
  read("benchmarks/handoff/trials.jsonl")
    .trim()
    .split("\n")
    .map((s) => JSON.parse(s)),
);
assert.equal(data.trials.length, 80);
const diff = (a) => a.slice(1).map((v, i) => v - a[i]);
const absmax = (a) => Math.max(...a.map(Math.abs));
let higherRMS = 0,
  ties = 0,
  improved = 0;
for (const [i, item] of data.cases.entries()) {
  const old = input.chunks[i].positions;
  assert.deepEqual(item.past, old.slice(27, 30));
  assert.deepEqual(item.new, input.chunks[i + 1].positions.slice(5, 13));
  assert.equal(item.tick, (i + 1) * 25 + 5);
  for (const profile of ["equal", "linear", "quintic"]) {
    const { original, revised } = item[profile];
    assert.equal(original.length, 5);
    assert.equal(revised.length, 5);
    for (let j = 0; j < 12; j++) {
      for (let k = 0; k < 5; k++) {
        const u = (k + 1) / 6;
        const w =
          profile === "equal"
            ? 0.5
            : profile === "quintic"
              ? 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
              : u;
        const target = item.new[k][j];
        const blend = old[30 + k][j] * (1 - w) + w * target;
        assert.ok(Math.abs(blend - original[k][j]) <= 1e-13);
        assert.ok(
          Math.abs(revised[k][j] - target) <= Math.abs(original[k][j] - target),
        );
      }
      let [a, b] = [original, revised].map((rows) =>
        item.past.concat(rows, item.new.slice(5)).map((row) => row[j]),
      );
      for (let k = 1; k <= 3; k++) {
        a = diff(a);
        b = diff(b);
        assert.ok(absmax(b.slice(3 - k, 8)) <= absmax(a.slice(3 - k, 8)));
      }
      const sumsq = (q) => q.reduce((s, x) => s + x * x, 0);
      if (sumsq(b) > 1.021 * sumsq(a)) higherRMS++;
      if (absmax(b) < 0.99 * absmax(a)) improved++;
      if (absmax(b) === absmax(a)) ties++;
    }
  }
}
assert.ok(higherRMS > 0 && ties > 0 && improved > 0);
console.log("45 ACT handoffs and 80 simulator trial records checked.");
