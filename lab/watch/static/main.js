// Connects to the session, keeps the charts' history, and wires up the controls.

import { drawChart } from "./charts.js";
import { drawWires, wiresHeight } from "./wires.js";
import { drawWorld, facts, trailPoint } from "./worlds.js";

const $ = (id) => document.getElementById(id);
const SPEED_LABELS = { 1: "1×", 4: "4×", 16: "16×", 0: "max" };
const SPANS = [
  [60, "1 min"],
  [600, "10 min"],
  [0, "all"],
];
const TRAIL = 45; // most points in the trail behind the body
const TRAIL_SECONDS = 1.5; // and no older than this in simulated time

let ws = null;
let frame = null;
let fine = [];
let coarse = [];
let events = [];
let span = 60;
let trail = [];
let trailKey = "";
let dirty = false;
let lastMenu = "";
let lastBodies = "";
let lastStats = "";
let quadView = null; // the 3D stage, loaded the first time a quad body shows up

// ---------- canvases ----------

function fit(canvas, height) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = height ?? canvas.clientHeight;
  if (height !== undefined) canvas.style.height = `${h}px`;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return [ctx, w, h];
}

function render() {
  requestAnimationFrame(render);
  if (!dirty || !frame) return;
  dirty = false;
  const [wctx, ww, wh] = fit($("world"));
  drawWorld(wctx, ww, wh, frame.view, trail);
  const [rctx, rw] = fit($("wires"), wiresHeight(frame.wires));
  drawWires(rctx, rw, frame.wires);
  const [cctx, cw, ch] = fit($("chart"));
  drawChart(cctx, cw, ch, span && span <= 600 ? fine : coarse, events, frame.t, span);
}

// ---------- incoming ----------

function clock(t) {
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = Math.floor(t % 60);
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${m}:${ss}`;
}

function signed(v, digits = 2) {
  return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(digits);
}

function formatStat(value) {
  if (Number.isInteger(value)) return value.toLocaleString("en-US");
  const size = Math.abs(value);
  if (size >= 1e6 || size < 1e-3) return value.toExponential(2);
  return value.toPrecision(4);
}

function onFrame(f) {
  if (f.fine_reset) fine = [];
  fine.push(...f.fine);
  const keepFrom = fine.findIndex((p) => p[0] >= f.t - 600);
  if (keepFrom > 0) fine.splice(0, keepFrom);
  if (f.coarse_reset) coarse = [];
  coarse.push(...f.coarse);
  if (f.events_reset) events = [];
  events.push(...f.events);

  const key = `${f.brain.spec}|${f.body.key}`;
  if (key !== trailKey || f.t < (frame ? frame.t : 0)) {
    trail = [];
    trailKey = key;
  }
  const point = trailPoint(f.view);
  if (point) {
    trail.push([point[0], point[1], f.t]);
    while (trail.length > TRAIL || (trail.length && trail[0][2] < f.t - TRAIL_SECONDS)) trail.shift();
  } else trail = [];

  frame = f;
  dirty = true;
  updatePanels(f);
  stage3d(f);
}

// The quad world is drawn in 3D on its own canvas; every other world on the 2D one.
function stage3d(f) {
  const quad = f.view.world === "quad";
  if (quad && !quadView) quadView = import("./quad3d.js").then((m) => new m.QuadView($("world").parentElement));
  if (quadView) quadView.then((view) => (quad ? view.push(f) : view.hide()));
}

function updatePanels(f) {
  const state = f.brain.error ? "error" : f.running ? "live" : "paused";
  $("status").dataset.state = state;
  $("status-text").textContent = f.brain.error ? "brain stopped" : f.running ? "running" : "paused";
  $("stat-perf").textContent = f.perf === null ? "–" : f.perf.toFixed(2);
  $("stat-valence").textContent = signed(f.smooth[0]);
  $("stat-time").textContent = clock(f.t);
  $("stat-tps").textContent = f.running ? Math.round(f.tps).toString() : "0";
  $("stat-speed").textContent = SPEED_LABELS[f.speed] ?? "";
  $("stat-brain").textContent = f.brain.spec;
  $("stat-seed").textContent = `seed ${f.brain.seed}`;
  $("stat-body").textContent = f.body.label;
  $("world-title").textContent = f.body.label;
  $("world-facts").textContent = facts(f.view);
  $("badge-expert").hidden = !f.expert;
  $("badge-paused").hidden = f.running;
  $("life-slot").hidden = !f.saved;
  if (f.saved) {
    const { label, active, tick, error } = f.saved;
    $("save-life").hidden = !active;
    $("save-life").disabled = !!f.brain.error;
    const detail = error ? "Save failed. " + error
      : tick == null ? "Saves every minute" : "Saved at tick " + tick.toLocaleString();
    const text = label + " · " + detail + (active ? "" : ". This new life is temporary.");
    if ($("save-state").textContent !== text) $("save-state").textContent = text;
    $("save-state").className = error ? "error" : "hint";
  }

  const v = Math.max(-1, Math.min(1, f.valence));
  $("meter-value").textContent = signed(f.valence);
  $("meter-value").style.color = f.valence >= 0 ? "var(--text)" : "var(--danger)";
  const fill = $("meter-fill");
  fill.style.left = v >= 0 ? "50%" : `${50 + 50 * v}%`;
  fill.style.width = `${50 * Math.abs(v)}%`;
  fill.style.background = v >= 0 ? "var(--good)" : "var(--danger)";

  $("btn-run").textContent = f.running ? "Pause" : "Run";
  for (const b of $("speeds").children) b.setAttribute("aria-pressed", String(Number(b.dataset.value) === f.speed));
  $("expert").checked = f.expert;

  const err = $("error");
  err.hidden = !f.brain.error;
  err.textContent = f.brain.error;
  if (document.activeElement !== $("spec") && document.activeElement !== $("seed")) {
    $("spec").value = f.brain.spec;
    $("seed").value = f.brain.seed;
  }

  const stats = JSON.stringify(f.brain.stats);
  if (stats !== lastStats) {
    lastStats = stats;
    const dl = $("brain-stats");
    dl.replaceChildren();
    for (const [k, value] of Object.entries(f.brain.stats)) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      dt.title = k;
      const dd = document.createElement("dd");
      dd.textContent = formatStat(value);
      dl.append(dt, dd);
    }
  }

  const bodies = JSON.stringify([f.bodies, f.body.key]);
  if (bodies !== lastBodies) {
    lastBodies = bodies;
    const box = $("bodies");
    box.replaceChildren();
    for (const b of f.bodies) {
      const chip = document.createElement("button");
      chip.className = "chip" + (b.visited && b.key !== f.body.key ? " visited" : "");
      chip.textContent = b.label;
      chip.title = b.visited ? `${b.key} (visited: resumes where it was)` : b.key;
      chip.setAttribute("aria-pressed", String(b.key === f.body.key));
      chip.onclick = () => send({ type: "body", key: b.key });
      box.append(chip);
    }
  }

  const menu = JSON.stringify(f.menu);
  if (menu !== lastMenu) {
    lastMenu = menu;
    const faults = $("faults");
    const world = $("world-events");
    faults.replaceChildren();
    world.replaceChildren();
    for (const item of f.menu) {
      const chip = document.createElement("button");
      chip.className = "chip" + (item.group === "world" ? " chip-world" : "") + (item.on ? " is-on" : "");
      chip.textContent = item.label;
      chip.dataset.event = item.name;
      chip.onclick = () => send({ type: "event", name: item.name });
      (item.group === "world" ? world : faults).append(chip);
    }
    if (!world.children.length) {
      const note = document.createElement("span");
      note.className = "chips-empty";
      note.textContent = "none in this body";
      world.append(note);
    }
  }
}

// ---------- outgoing ----------

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

let toastTimer = 0;
function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 4000);
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "frame") onFrame(msg);
    else if (msg.type === "notice") toast(msg.text);
  };
  ws.onopen = () => {
    fine = [];
    coarse = [];
    events = [];
  };
  ws.onclose = () => {
    $("status").dataset.state = "offline";
    $("status-text").textContent = "offline, retrying…";
    setTimeout(connect, 1500);
  };
}

function setup() {
  for (const value of [1, 4, 16, 0]) {
    const b = document.createElement("button");
    b.textContent = SPEED_LABELS[value];
    b.dataset.value = value;
    b.onclick = () => send({ type: "speed", value });
    $("speeds").append(b);
  }
  for (const [value, text] of SPANS) {
    const b = document.createElement("button");
    b.textContent = text;
    b.setAttribute("aria-pressed", String(value === span));
    b.onclick = () => {
      span = value;
      for (const c of $("spans").children) c.setAttribute("aria-pressed", String(c === b));
      dirty = true;
    };
    $("spans").append(b);
  }
  $("btn-run").onclick = () => send({ type: "run", running: !(frame && frame.running) });
  $("btn-step").onclick = () => send({ type: "step", ticks: 1 });
  $("save-life").onclick = () => send({ type: "save" });
  $("expert").onchange = (e) => send({ type: "expert", on: e.target.checked });
  $("fresh").onsubmit = (e) => {
    e.preventDefault();
    send({ type: "fresh", spec: $("spec").value, seed: Number($("seed").value) || 0 });
    $("spec").blur();
    $("seed").blur();
  };
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === "Space") {
      e.preventDefault();
      $("btn-run").click();
    } else if (e.key === "e" || e.key === "E") send({ type: "expert", on: !(frame && frame.expert) });
    else if (["1", "2", "3", "4"].includes(e.key)) send({ type: "speed", value: [1, 4, 16, 0][Number(e.key) - 1] });
  });
  window.addEventListener("resize", () => (dirty = true));
  connect();
  requestAnimationFrame(render);
}

setup();
