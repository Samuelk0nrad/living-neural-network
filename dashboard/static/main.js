import { Charts, MAX_WINDOW } from "./charts.js";
import { decode } from "./protocol.js";
import { Scene3D } from "./scene.js";
import { Settings } from "./settings.js";

const $ = (id) => document.getElementById(id);

// ---- settings that live in the browser ----

const VIEW_CONTROLS = [
  { key: "fibersPerNeuron", label: "Fibers per neuron", min: 0, max: 10, step: 1, default: 3 },
  { key: "fiberLength", label: "Longest fiber shown", min: 0.05, max: 1.75, step: 0.05, default: 0.3, unit: "× edge" },
  { key: "fiberBrightness", label: "Fiber brightness", min: 0, max: 3, step: 0.05, default: 1 },
  { key: "weightContrast", label: "Learned weight contrast", min: 0, max: 20, step: 0.5, default: 3, unit: "×" },
  { key: "neuronSize", label: "Neuron size", min: 0.4, max: 2.5, step: 0.05, default: 1 },
  { key: "bloom", label: "Glow", min: 0, max: 2.5, step: 0.05, default: 1 },
  { key: "afterglow", label: "Spike afterglow", min: 60, max: 1500, step: 20, default: 360, unit: "ms" },
  { key: "window", label: "Chart window", min: 50, max: MAX_WINDOW, step: 50, default: 200, unit: "ms" },
  { key: "showPotential", label: "Show membrane potential", toggle: true, default: true },
  {
    key: "autoRotate",
    label: "Auto-rotate",
    toggle: true,
    default: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  },
  { key: "dust", label: "Floating particles", toggle: true, default: true },
];

const STIMULUS_CONTROLS = [
  { key: "amplitude", label: "Current", min: 0.5, max: 20, step: 0.5, default: 5, unit: "nA" },
  { key: "radius", label: "Radius", min: 0, max: 0.5, step: 0.01, default: 0.15, unit: "× edge" },
  { key: "duration", label: "Duration", min: 0.5, max: 50, step: 0.5, default: 5, unit: "ms" },
];

function loadLocal(name, controls) {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(name)) ?? {};
  } catch {
    // unreadable storage: fall back to the defaults
  }
  const values = {};
  for (const control of controls) {
    const value = saved[control.key];
    values[control.key] = typeof value === typeof control.default ? value : control.default;
  }
  return values;
}

const view = loadLocal("lnn.view", VIEW_CONTROLS);
const stimulus = loadLocal("lnn.stimulus", STIMULUS_CONTROLS);

// ---- state ----

const scene = new Scene3D($("scene"));
const charts = new Charts({ raster: $("raster"), rate: $("rate"), trace: $("trace") });
scene.setView(view);

let socket = null;
let topology = null;
let theta = null; // every neuron's own spike threshold (homeostasis), from the server
let params = {}; // network settings as the server holds them
let running = false;
let selected = null;
let serverControls = null; // name -> slider, built from the first hello

// The simulation clock. Frames arrive ~30 times a second; `shown` follows
// `latest` smoothly and a little behind, so spikes and pulses move evenly.
let latest = 0; // newest simulated time received (ms)
let shown = 0; // simulated time currently on screen (ms)
let rate = 0; // simulated ms per real ms, measured from arriving frames
const arrivals = []; // [real ms, simulated ms] of recent frames
const pending = []; // frames whose spikes are not all on screen yet
let potentialFrom = null; // membrane potentials of the two newest frames
let potentialTo = null;

function send(message) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

// ---- connection ----

function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onmessage = (event) => {
    if (typeof event.data === "string") onState(JSON.parse(event.data));
    else {
      const message = decode(event.data);
      if (message?.type === "topology") onTopology(message);
      else if (message?.type === "frame") onFrame(message);
      else if (message?.type === "weights") onWeights(message);
    }
  };
  socket.onclose = () => {
    setStatus("offline", "server not reachable, retrying…");
    setTimeout(connect, 1500);
  };
}

function onState(state) {
  params = state.values;
  running = state.running;
  if (state.type === "hello" && !serverControls) buildServerControls(state);
  for (const [name, value] of Object.entries(params)) serverControls[name]?.set(value);
  serverControls.delay_steps.refresh(); // its label shows milliseconds, which depend on dt
  serverControls.speed.set(state.speed);
  $("btn-run").textContent = running ? "Pause" : "Run";
  setStatus(running ? "live" : "paused", running ? "live" : "paused");
  $("toast").hidden = !state.diverged;
  $("toast").textContent = "The simulation diverged (membrane potentials are no longer finite). Press Restart.";
}

function onTopology(message) {
  topology = message;
  theta = null;
  select(null);
  scene.setTopology(topology);
  charts.setTopology(topology);
  pending.length = 0;
  potentialFrom = potentialTo = null;
  $("stat-exc").textContent = (topology.n - topology.nInhibitory).toLocaleString("en-US");
  $("stat-inh").textContent = topology.nInhibitory.toLocaleString("en-US");
  $("stat-synapses").textContent = topology.synapses.toLocaleString("en-US");
}

function onWeights(message) {
  if (!topology || message.version !== topology.version) return;
  scene.setWeights(message.strength);
  theta = message.theta;
  const { ee, ei, ie } = message.means;
  $("stat-w-ee").textContent = ee.toFixed(3);
  $("stat-w-ei").textContent = ei.toFixed(3);
  $("stat-w-ie").textContent = ie.toFixed(2);
}

function onFrame(frame) {
  if (!topology || frame.version !== topology.version) return;
  if (frame.t < latest) {
    // the clock went backwards: the simulation was restarted
    latest = shown = frame.t;
    arrivals.length = 0;
    pending.length = 0;
    potentialTo = null;
    scene.clearActivity();
    charts.reset();
  }
  latest = frame.t;
  arrivals.push([performance.now(), frame.t]);
  pending.push({ frame, next: 0 });
  if (pending.length > 600) pending.shift(); // tab was in the background for a while
  potentialFrom = potentialTo ?? frame;
  potentialTo = frame;
  if (frame.trace.length) charts.addTrace(frame.t, frame.dt, frame.trace);
}

function setStatus(state, text) {
  $("status").dataset.state = state;
  $("status-text").textContent = text;
}

// ---- settings panel ----

function buildServerControls(hello) {
  const settings = new Settings($("controls"));
  serverControls = {};

  const [minSpeed, maxSpeed] = hello.speed_range;
  serverControls.speed = settings.slider(
    settings.group("Simulation"),
    {
      label: "Speed",
      min: minSpeed,
      max: maxSpeed,
      log: true,
      value: hello.speed,
      default: hello.default_speed,
      unit: "ms/s",
      format: (v) => (v < 10 ? v.toFixed(1) : v.toFixed(0)),
    },
    { onInput: (value) => send({ type: "speed", value }) },
  );

  const closed = new Set(["Membrane", "Structure", "Homeostasis"]);
  const notes = { Structure: "Changing these rebuilds the network." };
  for (const param of hello.params) {
    const body = settings.group(param.group, { open: !closed.has(param.group), note: notes[param.group] });
    const spec = { ...param, value: hello.values[param.name] };
    if (param.toggle) {
      serverControls[param.name] = settings.toggle(body, spec, (value) =>
        send({ type: "set", name: param.name, value }),
      );
      continue;
    }
    if (param.name === "delay_steps") {
      spec.unit = "";
      spec.format = (v) => `${v} steps · ${(v * params.dt).toFixed(2)} ms`;
    }
    const apply = throttle((value) => send({ type: "set", name: param.name, value }), 70);
    // Rewiring is the expensive kind of change: only do it when the slider is released.
    const handlers = param.kind === "structure" ? { onChange: apply } : { onInput: apply };
    serverControls[param.name] = settings.slider(body, spec, handlers);
  }

  addLocalControls(settings, "Stimulus", STIMULUS_CONTROLS, stimulus, "lnn.stimulus", () => {}, false);
  addLocalControls(settings, "View", VIEW_CONTROLS, view, "lnn.view", (key) => scene.setView(view, key), true);
}

const localResets = []; // put the browser-side settings back to their defaults

function addLocalControls(settings, title, controls, values, storageKey, onChange, open) {
  const body = settings.group(title, { open });
  for (const control of controls) {
    const update = (value) => {
      values[control.key] = value;
      localStorage.setItem(storageKey, JSON.stringify(values));
      onChange(control.key);
    };
    const spec = { ...control, value: values[control.key] };
    const widget = control.toggle
      ? settings.toggle(body, spec, update)
      : settings.slider(body, spec, { onInput: update });
    localResets.push(() => {
      widget.set(control.default);
      update(control.default);
    });
  }
}

// Calls fn at most once per `wait` ms, always with the newest arguments.
function throttle(fn, wait) {
  let timer = null;
  let queued = null;
  return (...args) => {
    queued = args;
    if (timer !== null) return;
    fn(...queued);
    queued = null;
    timer = setTimeout(() => {
      timer = null;
      if (queued) fn(...queued);
      queued = null;
    }, wait);
  };
}

$("btn-run").addEventListener("click", () => send({ type: "run", running: !running }));
$("btn-step").addEventListener("click", () => send({ type: "step" }));
$("btn-restart").addEventListener("click", () => send({ type: "restart" }));
$("btn-defaults").addEventListener("click", () => {
    send({ type: "defaults" });
    for (const reset of localResets) reset();
  });
$("btn-stimulate").addEventListener("click", () => stimulate(selected));

// ---- selecting and stimulating neurons ----

function select(neuron) {
  selected = neuron;
  if (topology) scene.setSelected(neuron);
  charts.setProbe(neuron);
  send({ type: "probe", neuron });
  $("btn-stimulate").hidden = neuron === null;
  $("trace-empty").hidden = neuron !== null;
  $("trace").style.visibility = neuron === null ? "hidden" : "visible";
  const info = $("neuron-info");
  info.replaceChildren();
  if (neuron === null) return;
  const outputs = topology.outStart[neuron + 1] - topology.outStart[neuron];
  const inputs = topology.inStart[neuron + 1] - topology.inStart[neuron];
  const name = document.createElement("b");
  name.textContent = `#${neuron}`;
  info.append(name, ` ${kindOf(neuron)} · ${outputs} outputs · ${inputs} inputs`);
}

const millivolts = (v) => `${v.toFixed(1).replace("-", "−")} mV`;

function kindOf(neuron) {
  return topology.inhibitory[neuron] ? "inhibitory" : "excitatory";
}

function stimulate(neuron) {
  if (neuron === null) return;
  send({ type: "stimulate", neuron, ...stimulus });
  scene.showStimulus(neuron, stimulus.radius);
}

const canvas = $("scene");
let press = null; // where the pointer went down, to tell a click from a drag

canvas.addEventListener("pointerdown", (event) => {
  press = { x: event.clientX, y: event.clientY };
});

canvas.addEventListener("pointermove", (event) => {
  if (event.buttons) return hover(null); // orbiting
  hover(scene.pick(event.clientX, event.clientY), event);
});

canvas.addEventListener("pointerleave", () => hover(null));

canvas.addEventListener("pointerup", (event) => {
  if (!press || Math.hypot(event.clientX - press.x, event.clientY - press.y) > 4) return;
  select(scene.pick(event.clientX, event.clientY));
});

canvas.addEventListener("dblclick", (event) => {
  const neuron = scene.pick(event.clientX, event.clientY);
  if (neuron === null) return;
  select(neuron);
  stimulate(neuron);
});

function hover(neuron, event) {
  scene.setHovered(neuron);
  canvas.style.cursor = neuron === null ? "" : "pointer";
  if (neuron === null) return hideTooltip("scene");
  const potential = potentialTo ? ` · ${millivolts(potentialTo.v[neuron])}` : "";
  showTooltip("scene", event.clientX, event.clientY, [[`#${neuron}`, ` ${kindOf(neuron)}${potential}`]]);
}

window.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.code === "Space") {
    if (event.target.closest("button, summary")) return; // Space already activates those
    event.preventDefault();
    send({ type: "run", running: !running });
  } else if (event.key === "s") stimulate(selected);
  else if (event.key === "Escape") select(null);
  else if (event.key === "h") {
    document.body.classList.toggle("ui-hidden");
    layout();
  }
});

// ---- tooltip ----

const tooltip = $("tooltip");
let tooltipOwner = null;

// rows: [bold text, plain text, optional line-key color]
function showTooltip(owner, x, y, rows) {
  tooltipOwner = owner;
  tooltip.replaceChildren(
    ...rows.map(([strong, text, key]) => {
      const row = document.createElement("div");
      row.className = "row";
      if (key) {
        const swatch = document.createElement("i");
        swatch.className = "line-key";
        swatch.style.background = key;
        row.append(swatch);
      }
      const value = document.createElement("b");
      value.textContent = strong;
      row.append(value, text);
      return row;
    }),
  );
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  tooltip.style.left = `${Math.min(x + 14, window.innerWidth - box.width - 8)}px`;
  tooltip.style.top = `${Math.max(y - box.height - 10, 8)}px`;
}

function hideTooltip(owner) {
  if (tooltipOwner !== owner) return;
  tooltip.hidden = true;
  tooltipOwner = null;
}

let chartPointer = null;
for (const plot of ["raster", "rate", "trace"]) {
  const element = $(plot);
  element.addEventListener("pointermove", (event) => {
    charts.hover = { plot, x: event.offsetX, y: event.offsetY };
    chartPointer = { x: event.clientX, y: event.clientY };
  });
  element.addEventListener("pointerleave", () => {
    charts.hover = null;
    hideTooltip("chart");
  });
}
$("raster").addEventListener("click", () => {
  if (chartHover?.neuron !== undefined) select(chartHover.neuron);
});

let chartHover = null;

function showChartTooltip(info) {
  chartHover = info;
  if (!info) return hideTooltip("chart");
  const rows = [[`${info.time.toFixed(1)} ms`, ""]];
  if (info.plot === "raster" && info.neuron !== undefined) {
    rows.push([`#${info.neuron}`, ` ${kindOf(info.neuron)} · click to select`]);
  }
  if (info.plot !== "trace" && info.rates) {
    rows.push([`${info.rates[0].toFixed(1)} Hz`, " excitatory", "var(--exc)"]);
    rows.push([`${info.rates[1].toFixed(1)} Hz`, " inhibitory", "var(--inh)"]);
  }
  if (info.plot === "trace" && info.potential !== undefined) {
    rows.push([millivolts(info.potential), ` neuron #${selected}`]);
  }
  showTooltip("chart", chartPointer.x, chartPointer.y, rows);
}

// ---- layout ----

function layout() {
  const hidden = document.body.classList.contains("ui-hidden");
  const right = hidden ? 0 : window.innerWidth - $("settings").getBoundingClientRect().left;
  const bottom = hidden ? 0 : window.innerHeight - document.querySelector(".dock").getBoundingClientRect().top;
  scene.setInsets(right, bottom);
}

window.addEventListener("resize", layout);
layout();

// ---- frame loop ----

function advanceClock(dt, now) {
  while (arrivals.length > 2 && now - arrivals[0][0] > 1000) arrivals.shift();
  const flowing = arrivals.length >= 2 && now - arrivals.at(-1)[0] < 250;
  if (flowing) {
    const [real0, sim0] = arrivals[0];
    const [real1, sim1] = arrivals.at(-1);
    rate = (sim1 - sim0) / (real1 - real0);
    // Run at the measured speed, about 45 ms of real time behind the newest frame.
    shown += rate * dt * 1000;
    const target = latest - rate * 45;
    if (Math.abs(target - shown) > rate * 500) shown = target;
    else shown += (target - shown) * (1 - Math.exp(-dt * 5));
  } else {
    rate = 0; // paused or single-stepping: glide to the newest state
    shown += (latest - shown) * (1 - Math.exp(-dt * 14));
    if (latest - shown < 1e-3) shown = latest;
  }
  shown = Math.min(shown, latest);
}

// Hand every spike that happened up to `shown` to the scene and the charts.
function releaseSpikes() {
  const recent = Math.max(rate * 300, 2 * scene.uDelay.value); // older ones only go to the charts
  while (pending.length) {
    const { frame } = pending[0];
    while (pending[0].next < frame.spikeIds.length) {
      const t = frame.t + frame.spikeOffsets[pending[0].next];
      if (t > shown) return;
      const neuron = frame.spikeIds[pending[0].next++];
      charts.addSpike(neuron, t);
      if (shown - t <= recent) scene.spike(neuron, t);
    }
    pending.shift();
  }
}

function updatePotentials() {
  if (!potentialTo) return;
  const span = potentialTo.t - potentialFrom.t;
  const blend = span > 0 ? Math.min(Math.max((shown - potentialFrom.t) / span, 0), 1) : 1;
  const from = potentialFrom.v;
  const to = potentialTo.v;
  const scale = 1 / (params.v_threshold - params.v_reset || 1);
  for (let i = 0; i < topology.n; i++) {
    const v = from[i] + (to[i] - from[i]) * blend;
    scene.setPotential(i, (v - params.v_reset) * scale);
  }
}

let lastFrame = performance.now();
let lastStats = 0;

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - lastFrame) / 1000, 0.1);
  lastFrame = now;

  if (topology) {
    advanceClock(dt, now);
    releaseSpikes();
    updatePotentials();
    scene.setTiming(params.delay_steps * params.dt, rate * 1000);
  }
  scene.render(dt, shown, rate > 0);
  // The trace's threshold line follows the probed neuron's own threshold.
  const ownThreshold = selected !== null && theta ? theta[selected] : null;
  const chartParams = ownThreshold === null ? params : { ...params, v_threshold: ownThreshold };
  showChartTooltip(charts.draw(shown, view.window, chartParams));

  if (topology && now - lastStats > 150) {
    lastStats = now;
    // averaged over about two seconds of real time, so it follows the sliders
    const span = Math.min(Math.max(rate * 2000, 25), 250);
    $("stat-rate").textContent = charts.meanRate(shown, span).toFixed(1);
    $("stat-time").textContent = shown.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    const speed = rate * 1000;
    $("stat-speed").textContent = speed < 10 ? speed.toFixed(1) : speed.toFixed(0);
  }
}

connect();
requestAnimationFrame(frame);
