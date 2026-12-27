"use strict";
const $ = (id) => document.getElementById(id);
const chart = $("chart");
const colors = { primary: "#007465", other: "#8550bc" };
const names = {
  target: "Chunkservo · target",
  free: "Chunkservo · free",
  strict: "Chunkservo · 0.1° limit",
  guard: "Ruckig · filtered backup",
};
const units = { p: "°", v: "°/s", j: " rad/s³" };
const rate = 150,
  deadline = 150,
  last = 210;
let tick = deadline,
  property = "p",
  run,
  another,
  playing = false,
  lastTime = 0;
const fmt = (x, n = 2) =>
  Math.abs(x) < 0.5 * 10 ** -n ? (0).toFixed(n) : x.toFixed(n);
const show = (v) => fmt(v, property === "p" ? 2 : 1) + units[property];

function controls() {
  const key = $("case").value + "-" + $("rate").value + "-" + $("delay").value;
  run = window.chunkRuns[key];
  another = $("compare").value;
  $("lag").textContent = $("delay").value + " ms";
  $("other").textContent = names[another];
  const end = run.runs.target;
  const reference = run.positions[deadline];
  const finalArrival = run.arrivals.at(-1);
  const note =
    "The third prediction arrives at " +
    Math.round((1000 * finalArrival) / rate) +
    " ms. " +
    Math.round((1000 * (deadline - finalArrival)) / rate) +
    " ms remain to reach " +
    fmt(reference) +
    "°.";
  $("note").textContent =
    note +
    " " +
    (end.miss > 0.1
      ? "Target mode stops " + fmt(end.miss) + "° short."
      : "Target mode reaches the last point within 0.1°.");
  $("rows").replaceChildren();
  for (const key of ["target", "guard", "free", "strict"]) {
    const r = run.runs[key],
      tr = document.createElement("tr");
    [
      names[key],
      r.held ? "At rest" : "Moving",
      fmt(r.miss) + "°",
      fmt(r.rmse) + "°",
      fmt(r.jerk, 1) + " rad/s³",
      key === "guard" ? "—" : r.rejected.length + " / 3",
    ].forEach((value, i) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      cell.dataset.label = [
        "Method",
        "At 1.000 s",
        "End error",
        "Path RMSE",
        "RMS jerk",
        "Rejected",
      ][i];
      if (i === 0)
        cell.className =
          key === "target" ? "primary" : key === another ? "other" : "";
      if (i === 1) cell.className = r.held ? "rest" : "late";
      tr.append(cell);
    });
    $("rows").append(tr);
  }
  const rejects = run.runs.strict.rejected;
  $("explain").textContent = rejects.length
    ? "The admission limit rejects " +
      rejects.length +
      " of three updates. A rejected update leaves the previous plan active. The table still scores the final requested position."
    : "All three updates passed the admission limit. Try Fast reach at 200 ms to see the effect of rejecting an update.";
  for (const button of document.querySelectorAll("[data-show]"))
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.show === property),
    );
  $("unit").textContent = { p: "degrees", v: "degrees/s", j: "rad/s³" }[
    property
  ];
  $("goal").hidden = property !== "p";
  if (/^https?:$/.test(location.protocol)) {
    const query = new URLSearchParams({
      case: $("case").value,
      rate: $("rate").value,
      delay: $("delay").value,
      compare: another,
      plot: property,
      at: String(tick / rate),
    });
    try {
      history.replaceState(null, "", "?" + query);
    } catch {
      /* The offline report can be sandboxed. */
    }
  }
  plot();
}
function plot() {
  if (!run) return;
  const w = chart.clientWidth,
    h = chart.clientHeight;
  const ratio = Math.min(devicePixelRatio, 2);
  chart.width = w * ratio;
  chart.height = h * ratio;
  const c = chart.getContext("2d");
  c.scale(ratio, ratio);
  const target = run.runs.target[property],
    baseline = run.runs[another][property];
  const values = [
    ...target,
    ...baseline,
    0,
    ...(property === "p" ? run.positions : []),
  ];
  const max = Math.max(...values),
    min = Math.min(...values),
    span = Math.max(max - min, 0.01);
  const x = (i) => 44 + ((w - 61) * i) / last;
  const y = (v) => h - 30 - (h - 81) * (0.07 + (0.86 * (v - min)) / span);
  const line = (x1, y1, x2, y2, color, width = 1) => {
    c.strokeStyle = color;
    c.lineWidth = width;
    c.beginPath();
    c.moveTo(x1, y1);
    c.lineTo(x2, y2);
    c.stroke();
  };
  function label(str, u, v, color = "#506379", align = "center") {
    c.font = "11px ui-monospace,monospace";
    c.textAlign = align;
    c.fillStyle = color;
    c.fillText(str, u, v);
  }
  c.fillStyle = "#eef5f9";
  c.fillRect(x(0), 29, x(last) - x(0), 14);
  c.fillStyle = "#f3f6f9";
  c.fillRect(x(deadline), 26, x(last) - x(deadline), h - 56);
  label(w < 430 ? "Expired" : "After expiry", x(180), 18);
  label(
    w < 430 ? "Arrivals" : "Prediction arrivals",
    x(0),
    18,
    "#47637b",
    "left",
  );
  for (const arrival of run.arrivals) {
    c.fillStyle = "#43657d";
    c.fillRect(x(arrival) - 2, 29, 4, 14);
    line(x(arrival), 46, x(arrival), h - 30, "#e5ebf0");
  }
  for (let i = 0; i < 5; i++) {
    const v = min + (i * span) / 4;
    label(
      fmt(v, property === "p" ? 1 : 0),
      x(0) - 7,
      y(v) + 4,
      "#62778a",
      "right",
    );
    line(x(0), y(v), x(last), y(v), "#e2e9ef");
  }
  for (const i of [0, 60, 120, 150, 210])
    label((i / rate).toFixed(1) + (i === last ? " s" : ""), x(i), h - 10);
  function trace(series, color, width, dash = []) {
    c.strokeStyle = color;
    c.lineWidth = width;
    c.lineJoin = "round";
    c.setLineDash(dash);
    c.beginPath();
    series.forEach((v, i) => c.lineTo(x(i), y(v)));
    c.stroke();
    c.setLineDash([]);
  }
  if (property === "p") trace(run.positions, "#788999", 2, [5, 4]);
  trace(baseline, colors.other, 2.5);
  trace(target, colors.primary, 2.5);
  c.setLineDash([4, 3]);
  line(x(deadline), 25, x(deadline), h - 28, "#66788f", 1.25);
  c.setLineDash([]);
  line(x(tick), 28, x(tick), h - 28, "#183449", 1.3);
  for (const [path, color] of [
    [baseline, colors.other],
    [target, colors.primary],
  ]) {
    c.fillStyle = color;
    c.strokeStyle = "white";
    c.lineWidth = 1.7;
    c.beginPath();
    c.arc(x(tick), y(path[tick]), 5, 0, 2 * Math.PI);
    c.fill();
    c.stroke();
  }
  $("clock").value = tick;
  $("time").textContent = (tick / rate).toFixed(3) + " s";
  $("jumpTime").value = String(Number((tick/rate).toFixed(6)));
  $("values").replaceChildren();
  for (const [kind, labelText, v] of [
    ["primary", "Target", target[tick]],
    [
      "other",
      another === "guard"
        ? "Ruckig"
        : another === "strict"
          ? "0.1° limit"
          : "Free",
      baseline[tick],
    ],
  ]) {
    const el = document.createElement("span");
    el.className = kind;
    el.textContent = labelText + "  " + show(v);
    $("values").append(el);
  }
}
function pause() {
  playing = false;
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "Play");
}
function play(now) {
  if (!playing) return;
  tick = Math.min(last, Math.floor(((now - lastTime) * rate) / 2000));
  plot();
  if (tick === last) pause();
  else requestAnimationFrame(play);
}
$("play").onclick = () => {
  if (playing) {
    pause();
    return;
  }
  if (tick >= deadline) tick = 0;
  lastTime = performance.now() - (tick * 2000) / rate;
  playing = true;
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "Pause");
  requestAnimationFrame(play);
};
$("end").onclick = () => {
  pause();
  tick = deadline;
  plot();
  saveTime();
};
$("clock").oninput = (e) => {
  pause();
  tick = Number(e.target.value);
  plot();
};
for (const key of ["rate", "delay", "case", "compare"])
  $(key).oninput = () => {
    pause();
    controls();
  };
for (const button of document.querySelectorAll("[data-show]"))
  button.onclick = () => {
    property = button.dataset.show;
    controls();
  };
function scrub(e) {
  const box = chart.getBoundingClientRect();
  pause();
  tick = Math.max(
    0,
    Math.min(
      last,
      Math.round(((e.clientX - box.left - 44) / (box.width - 61)) * last),
    ),
  );
  plot();
}
chart.onpointerdown = (e) => {
  chart.setPointerCapture(e.pointerId);
  scrub(e);
};
chart.onpointermove = (e) => {
  if (chart.hasPointerCapture(e.pointerId)) scrub(e);
};
function saveTime() {
  if (!/^https?:$/.test(location.protocol)) return;
  const locationAtTick = new URL(location.href);
  locationAtTick.searchParams.set("at", String(tick / rate));
  try {
    history.replaceState(null, "", locationAtTick);
  } catch {
    // The offline report can be sandboxed.
  }
}
$("jump").onsubmit = (event) => {
  event.preventDefault();
  pause();
  tick = Math.round($("jumpTime").valueAsNumber * rate);
  plot();
  saveTime();
};
$("jumpTime").onfocus = pause;
$("clock").onchange = saveTime;
chart.onpointerup = saveTime;
new ResizeObserver(plot).observe(chart);
$("download").onclick = () => {
  const entries = Object.entries(run.runs);
  const lines = [
    [
      "time_s",
      "input_deg",
      ...entries.flatMap(([key]) => [
        key + "_deg",
        key + "_deg_s",
        key + "_rad_s3",
      ]),
    ].join(","),
  ];
  for (let i = 0; i <= last; i++)
    lines.push(
      [
        (i / rate).toFixed(8),
        run.positions[i] ?? "",
        ...entries.flatMap(([, r]) => [r.p[i], r.v[i], i ? r.j[i] : ""]),
      ].join(","),
    );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([lines.join("\n") + "\n"], { type: "text/csv" }),
  );
  a.download =
    [
      "chunkservo",
      $("case").value,
      $("rate").value + "hz",
      $("delay").value + "ms",
    ].join("-") + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
for (const [name, key] of [
  ["SO follower · 5 axes", "so101"],
  ["Anvil OpenArm · 7 axes", "openarm"],
  ["OpenArm sim · 14 axes", "sim"],
]) {
  const data = window.chunkBench[key];
  const ratio =
    1 - data.methods.target.rms_jerk / data.methods.independent.rms_jerk;
  const row = document.createElement("div");
  row.className = "bench-row";
  row.innerHTML =
    '<span></span><div class="track"><div></div></div><span class="primary"></span><small></small>';
  row.children[0].textContent = name;
  row.children[1].firstChild.style.width = (100 * ratio) / 0.25 + "%";
  row.children[2].textContent = "−" + fmt(100 * ratio, 1) + "%";
  row.children[3].textContent = data.episodes + " episodes";
  $("bench").append(row);
}
const params = new URLSearchParams(location.search);
if (["p", "v", "j"].includes(params.get("plot"))) property = params.get("plot");
for (const key of ["case", "compare", "delay", "rate"]) {
  const t = params.get(key);
  if (
    key === "delay"
      ? t !== null &&
        String(Number(t)) === t &&
        t >= 0 &&
        t <= 240 &&
        t % 40 === 0
      : [...$(key).options].some((o) => o.value === t)
  )
    $(key).value = t;
}
const at = params.get("at");
if (at !== null && at.trim() && Number(at) >= 0 && Number(at) <= last / rate) {
  tick = Math.round(Number(at) * rate);
}
controls();
