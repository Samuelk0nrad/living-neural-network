import {
  Playback,
  clamp,
  signed,
  clock,
  modelGroups,
  researchDemo,
  directReadout,
  researchTrials,
  bodyOptions,
  referenceOptions,
  specification,
  setMotorDelay,
  physical,
  distance,
  compareOutcomes,
} from "./live-core.js";
import { FlatView, roomMap } from "./live-flat.js";

const el = (id) => document.getElementById(id);
const show = (id, value) => {
  const field = el(id);
  if (field.textContent !== value) field.textContent = value;
};
const paths = {
  chart: "M3 3v18h18M7 16l4-6 4 3 6-8",
  classic: "M3 4h18v13H3zM8 21h8M12 17v4M10 8l4 2.5L10 13z",
  help: "M22 12a10 10 0 1 1-20 0a10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.2Q12 12 12 14M12 17h.01",
  shuffle: "M3 6h2q3 0 5 4l4 6q1 2 4 2h3m-3-3 3 3-3 3M3 18h2q3 0 5-4m4-5q1-3 4-3h3m-3-3 3 3-3 3",
  cube: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  focus: "M8 3H3v5M3 16v5h5m8 0h5v-5M21 8V3h-5M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  expand: "M4 10V4h6M4 4l6 6m4 10h6v-6m0 6-6-6M14 4h6v6M4 14v6h6",
  shrink: "M10 4v6H4m10 10v-6h6M4 4l6 6m10 10-6-6",
  move: "M12 2v20M2 12h20M8 6l4-4 4 4m0 12-4 4-4-4M6 8l-4 4 4 4m12 0 4-4-4-4",
  pause: "M7 5h3v14H7zM14 5h3v14h-3z",
  play: "M7 4v16l13-8z",
  step: "M5 5v14l11-7zM19 5v14",
  restart: "M4 10a8.5 8.5 0 1 1 2 8M4 4v6h6",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  close: "M6 6l12 12M18 6 6 18",
};
function icon(node, key) {
  if (node.dataset.active === key) return;
  node.dataset.active = key;
  node.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
}
for (const i of document.querySelectorAll("i[data-icon]")) icon(i, i.dataset.icon);

const tasks = {
  wheel: "Keep the arm upright by turning the wheel at its tip.",
  tanks: "Use the two pumps to match both water levels to the orange marks. The targets swap after ten seconds.",
  crane: "Move the trolley to bring its swinging load to the orange target.",
  tray: "Tilt the tray to roll the ball onto the orange target.",
  polar: "Move the sliding tip along the rotating boom to the target.",
  arm: "Reach the orange target with the tip of the arm.",
  tracker: "Keep the puck on the moving target.",
  hidden: "The orange goal moves after 10 s. Only the reward reveals the change.",
  rover: "Drive the axle midpoint to the target.",
  cartpole: "Keep the pole upright and the cart near the center.",
  raw_drone: "Stay airborne and reach the target using two raw rotors.",
  quad: "Reach the target while avoiding obstacles using four raw rotors.",
};

function choices(id, keys, value, preferred) {
  const box = el(id);
  if (id === "body") box.replaceChildren(...keys.map((key) => new Option(menu.worlds[key], key)));
  else {
    const groups = [];
    for (const [label, items] of modelGroups(menu, keys, preferred)) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const key of items) {
        const model = menu.models[key];
        const option = new Option(menu.controls[key] || model.label, key);
        if (model?.research) option.title = model.description || model.info;
        group.append(option);
      }
      groups.push(group);
    }
    box.replaceChildren(...groups);
    box.title = menu.controls[value] || menu.models[value].label;
  }
  box.value = value;
}
const params = new URLSearchParams(location.search);
let menu,
  config,
  run,
  socket,
  stage,
  scene,
  latestPose,
  ready = false;
let frames = [],
  rounds = [],
  firstPose,
  elapsedTicks = 0;
let savedParams = params,
  playingOnReady = params.get("paused") !== "1";
let isFlat = false,
  reviewing = false,
  inspectWhenPaused = false;
let currentIndex = -1;
const experiments = {
  ...Object.fromEntries(
    Object.entries(researchTrials).map(([model, trial]) => [model, { model, seed: 44004, stop: 1, ...trial }]),
  ),
  hiddenGoal: { body: "hidden-slide", model: "r12-changing", reference: "r12-visible", seed: 460000, stop: 1 },
  oldFeedback: { body: "hidden-slide", model: "r12-changing", reference: "previous", seed: 460000, stop: 1 },
  frequentFeedback: { body: "hidden-contact", model: "r12-long-changing", reference: "r12-long-mixed", seed: 1120005, stop: 1 },
  longFeedback: { body: "hidden-slide", model: "r12-long-mixed", reference: "previous", seed: 1090000, stop: 1 },
  flightTray: { body: "tray", model: "r12-focus", reference: "r12-lag", seed: 1300000, stop: 1 },
  flightGoal: { body: "hidden-slide", model: "r12-focus", reference: "r12-lag", seed: 1300000, stop: 1 },
  preserveTray: { body: "tray", model: "r12-preserve", reference: "r12-extended", seed: 1380000, stop: 1 },
  preserveGoal: { body: "hidden-slide", model: "r12-preserve", reference: "r12-extended", seed: 1380000, stop: 1 },
  wheel: { body: "wheel", model: "effect", reference: "original480", seed: 60000, stop: 1 },
  gpu: { body: "rover", model: "gpu", reference: "adaptive", seed: 95000, stop: 1 },
  adaptive: { body: "rover", model: "adaptive", reference: "candidate", seed: 66000, stop: 1 },
  selected: { body: "rover", model: "selected", reference: "candidate", seed: 62000, stop: 1 },
  files: { body: "tanks", model: "candidate", reference: "immediate", seed: 58000, stop: 1 },
  tanks: { body: "tanks", model: "candidate", reference: "original460", seed: 56000, stop: 1 },
  sampling: { body: "cartpole", model: "candidate", reference: "parent", seed: 56000, stop: 1 },
  latency: { body: "rover", model: "variable", reference: "original440", seed: 54000, stop: 1, delay: 60, onset: 10 },
  timing: { body: "cartpole", model: "faster", reference: "original", seed: 52000, stop: 1 },
  timingDelay: { body: "polar", model: "faster", reference: "original", seed: 52000, stop: 1, delay: 40 },
  crane: { body: "crane", model: "practice", reference: "base", seed: 50000, stop: 1 },
  immediate: { body: "rover", model: "immediate", reference: "scheduled", seed: 48000, stop: 1 },
  transfer: { body: "polar", model: "transfer", reference: "baseline", seed: 46000, stop: 1 },
  tray: { body: "tray", model: "transfer", reference: "baseline", seed: 46000, stop: 1 },
  arm: { body: "arm" },
  tracker: { body: "tracker" },
  rover: { body: "rovers", model: "learned", reference: "fixed", method: "slow", seed: 24000 },
  lab: { body: "lab", model: "wire", reference: "frozen", method: "slow", seed: 14000 },
  quad: { body: "quad" },
  ranking: { body: "cartpole", model: "ranking", seed: 41000, stop: 1 },
  switch: { body: "tracker", model: "switched", reference: "steady", seed: 40000, reverseAt: 101, stop: 1 },
  polar: { body: "polar", model: "path", reference: "teacher", seed: 42000, stop: 1 },
};
function reversalStep() {
  const value = savedParams.get("reverseAt");
  if (value === "1") return 1;
  // Both link formats describe a switch after exactly ten seconds.
  return ["101", "126"].includes(value) ? menu.steps / 2 + 1 : null;
}

// Playback holds this same menu object through every visit. The comparison
// supplies one pose per physics tick even when it decides at a different rate.
function setTiming(info) {
  const model = menu.models[config.model];
  menu.ticks = info.ticks ?? model.ticks ?? menu.ticks;
  menu.steps = info.steps ?? model.steps ?? menu.steps;
  menu.referenceTicks = info.referenceTicks ?? menu.models[config.reference]?.ticks ?? menu.ticks;
}
const decisionMs = () => menu.tickMs * menu.ticks;
const referenceMs = () => menu.tickMs * menu.referenceTicks;

function experimentParams() {
  const url = new URLSearchParams(config);
  const reverse = reversalStep();
  if (reverse) url.set("reverseAt", reverse);
  if (el("pauseEnd").checked) url.set("stop", "1");
  return url;
}
function replaceUrl() {
  const url = location.pathname + "?" + experimentParams();
  if (location.pathname + location.search !== url && location.protocol.startsWith("http"))
    window.history.replaceState(null, "", url);
}
const modeText = () => (config.method === "slow" ? "Updating weights" : "Fixed weights");
const comparisonName = () => menu.controls[config.reference] || menu.models[config.reference].label;
const hiddenGoal = () => physical(config.body) === "hidden";
const timedChange = () => config.onset || config.body === "tanks" || hiddenGoal();

function studyFor(id, model) {
  if (id === "gpu" || config.reference === "gpu")
    return !config.onset && (!config.delay || config.delay === 40) ? "gpu" : null;
  if (id === "adaptive" || config.reference === "adaptive") {
    const other = id === "adaptive" ? config.reference : id;
    return ["candidate", "selected"].includes(other) && !config.onset && (!config.delay || config.delay === 40)
      ? "adaptive"
      : null;
  }
  if (id === "selected" || config.reference === "selected")
    return ((id === "selected" && ["candidate", "immediate"].includes(config.reference)) || id === "candidate") &&
      !config.onset &&
      (!config.delay || config.delay === 40)
      ? "files"
      : null;
  if (model.effects) return "movement";
  if (config.body === "wheel") return null;
  if (id === "candidate" && config.reference === "immediate") return "checkpoints";
  if (model.control) return "sampling";
  if (config.body === "tanks") return null;
  if (model.latency) return "latency";
  if (model.timing) return "timing";
  if (model.practice) return "practice";
  if (["immediate", "scheduled"].includes(id)) return "planning";
  if (model.study === "round-6") return "transfer";
  if (["switched", "steady"].includes(id)) return "motor-switch";
  if (["path", "teacher"].includes(id)) return "center-path";
  return id === "ranking" ? "candidates" : null;
}

const findings = {
  gpu: "Large 341 has 277,818 weights. Adaptive 341 and fit 460 each have 4,058. All three choose a command every 80 ms. A single live run shows one starting condition.",
  adaptive:
    "Adaptive 341 used older rewards when they helped predict two recent outcomes. It improved average control and response to goal reversals compared with fit 460, with more drone crashes. Compare with Selected fit 341 to isolate the change in memory.",
  movement:
    "These models have identical inputs, training worlds and 80 ms timing. One also learned to predict the extra movement caused by a command compared with sending zero.",
  files:
    "We ranked six 80 ms models on identical starts and picked fit 341. The saved comparison uses another 96 starts for each body. Scaled proposals is fit 460. Plan immediately is the earlier 100 ms file.",
  checkpoints:
    "These exact files controlled ten bodies on 96 fresh starts. The 80 ms model led with 40 ms of motor delay. Without delay the average was close, and the 100 ms file drove the rover better. The saved comparison covers those two timings.",
  sampling:
    "The two 80 ms policies have identical weights. Scaled proposals include more small motor commands, while Uniform proposals keep the original distribution. Compare either against the retrained 100 ms planner.",
  latency:
    "The variable-delay model trained on equal numbers of episodes with no added delay and with 40 ms of delay. Neither controller receives a delay signal. A 60 ms delay tests a condition outside that training range.",
  timing:
    "Across seven bodies, the 80 ms controller beat the 100 ms controller on average in all 12 training runs. With a 40 ms motor delay, it lost in 11 of 12.",
  practice:
    "These models come from the first practice experiment. Compare Self-directed with Before training to see what the extra 512 updates changed.",
  planning:
    "Planning immediately improved the average in 11 of 12 training runs. Compare Plan immediately and Explore first with fixed weights to isolate the effect of forced exploration.",
  transfer:
    "This is the first of 12 training runs in the training study. These controllers start with eight random commands and explore on about 15% of later decisions.",
  candidates:
    "On the cart, the model chose worse commands than a random nonzero proposal in all six fits. Pause and check other commands to inspect one choice.",
  "motor-switch":
    "Across three bodies, reversal training improved the first two seconds after a switch in four of six training runs. The test required five.",
  "center-path":
    "Two-step training improved average reward on the new arm in all six training runs. The quadcopter crashed four more times across 24 trials.",
};

function studyLink(study) {
  if (study === "checkpoints") return "dashboard.html#notes?file=round-6/checkpoints.md";
  if (
    ![
      "gpu",
      "adaptive",
      "files",
      "sampling",
      "movement",
      "latency",
      "timing",
      "transfer",
      "planning",
      "practice",
    ].includes(study)
  )
    return "dashboard.html#experiments?study=" + study;
  const query = new URLSearchParams({ set: study, body: config.body });
  if (study === "gpu") {
    if (config.delay === 40) query.set("delay", "40");
    if (config.reference === "candidate" || config.model === "candidate") query.set("against", "candidate");
  } else if (study === "adaptive") {
    if (config.delay === 40) query.set("delay", "40");
    if (config.reference === "selected" || config.model === "selected") query.set("against", "selected");
  } else if (study === "files") {
    if (config.delay === 40) query.set("delay", "40");
    if (config.reference === "immediate") query.set("against", "immediate");
  } else if (study === "movement") {
    if (config.delay) query.set("delay", config.delay);
    if (config.onset) query.set("onset", config.onset);
    if (config.model === "effect" && config.reference === "neutral" && !config.delay) query.set("against", "neutral");
  } else if (study === "sampling") {
    if (config.delay) query.set("delay", config.delay);
    if (config.onset) query.set("onset", config.onset);
    const other =
      config.model === "candidate" ? config.reference : config.reference === "candidate" ? config.model : null;
    if ((other === "parent" && config.delay !== 60) || (other === "neutral" && !config.delay))
      query.set("against", other);
  } else if (study === "latency") {
    if (config.delay) query.set("delay", config.delay);
    if (config.onset) query.set("onset", config.onset);
    const other =
      config.model === "variable" ? config.reference : config.reference === "variable" ? config.model : null;
    // The study pairs Variable with Original by default. Some combinations
    // can be tried live but have no saved study row at this delay.
    const against = {
      original440: "original",
      fast440: "fast",
      constant: "constant",
      joint440: "joint",
      neutral: "neutral",
    }[other];
    if (
      against === "fast" ||
      against === "constant" ||
      (against === "joint" && config.delay !== 60) ||
      (against === "neutral" && !config.delay)
    )
      query.set("against", against);
  } else if (study === "timing") {
    const other = config.model === "faster" ? config.reference : config.reference === "faster" ? config.model : null;
    if (config.delay && other === "original") query.set("delay", config.delay);
    const against = { short_training: "training", short_control: "control", wide: "wide", neutral: "neutral" }[other];
    if (against && !config.delay) query.set("against", against);
  } else if (config.reference === "neutral") query.set("against", "neutral");
  if (study === "practice" && ["base", "matched", "more_random", "cautious"].includes(config.reference))
    query.set("against", config.reference === "more_random" ? "random" : config.reference);
  return "dashboard.html#overview?" + query;
}

function delayOptions() {
  const model = menu.models[config.model];
  el("delayOption").hidden = hiddenGoal() || !model.timing || Boolean(model.latency);
  el("delay").checked = !model.latency && config.delay === 40;
  el("latencyOption").hidden = hiddenGoal() || !model.latency;
  el("motorDelay").value = config.onset ? "change" : String(config.delay ?? 0);
}

function showStudy() {
  const demo = researchDemo(menu, config);
  const study = demo ? null : studyFor(config.model, menu.models[config.model]);
  el("trialStudy").hidden = !demo && !study;
  if (demo || study) {
    show("trialFinding", demo?.text ?? findings[study]);
    show("trialLink", hiddenGoal() ? "Compare all runs ↗" : demo ? "Open training study ↗" : "See the full study ↗");
    el("trialLink").href = demo?.href ?? studyLink(study);
  }
}

function fillOptions() {
  const m = menu.models[config.model];
  const research = m.research || menu.models[config.reference]?.research;
  choices("model", Object.keys(menu.models), config.model);
  choices("body", bodyOptions(m), config.body);
  const refs = referenceOptions(m, config.body, config.method);
  choices("reference", refs, config.reference, m.research ? refs[0] : undefined);
  el("seed").value = config.seed;
  el("learn").checked = config.method === "slow";
  el("learn").disabled = Boolean(research) || !m.slow?.length;
  el("learnOption").title = el("learn").disabled
    ? "This comparison uses frozen weights. Both models can still adapt to their recent observations."
    : "Update a private copy after each command. Changing this setting restarts the trial.";
  delayOptions();
  el("reverse").checked = false;
  el("settings").disabled = false;
  show("modelLabel", research ? m.label : "Model");
  show("modelKey", research ? m.label : "Model");
  show("referenceLabel", comparisonName());
  show("controlKey", comparisonName());
  show("modelTitle", m.label);
  show("modelDetails", m.description || m.info);
  showStudy();
  el("example").disabled = false;
  el("example").value = "";
  el("pauseOption").hidden = hiddenGoal();
  el("pauseEnd").checked = savedParams.get("stop") === "1";
  for (const opt of el("example").options) {
    const trial = experiments[opt.value];
    if (trial?.model) {
      const model = menu.models[trial.model];
      opt.disabled =
        !model ||
        !bodyOptions(model).includes(trial.body) ||
        !referenceOptions(model, trial.body, trial.method || "frozen").includes(trial.reference || "neutral");
    }
  }
  replaceUrl();
}

function buttonState() {
  const available = ready && run && !run.finished;
  const playing = available && run.playing;
  const label = run?.finished ? "Run again" : playing ? "Pause" : "Play";
  el("play").disabled = !ready;
  el("step").disabled = !available || (!playing && run.waiting);
  el("restart").disabled = !menu;
  el("reverse").disabled = !available || reviewing;
  el("scrub").hidden = !ready || playing || !frames.length;
  el("cursor").disabled = !!run?.waiting;
  el("latest").disabled = !reviewing;
  el("audit").disabled = !ready || !frames.some((f) => f.model.chosen != null) || (!playing && !!run?.waiting);
  show("auditLabel", playing ? "Pause & check other commands" : "Check other commands");
  if (reviewing) {
    el("step").disabled = !ready;
    el("step").title = "Next recorded decision";
  } else el("step").title = "One decision (→)";
  el("play").setAttribute("aria-label", label);
  el("play").title = label + " (Space)";
  icon(el("play").firstElementChild, playing ? "pause" : "play");
  if (!ready) return;
  const status = reviewing ? "Review" : run.finished ? "Finished" : playing ? "Live" : "Paused";
  el("status").dataset.state = status.toLowerCase();
  show("status", status);
}

function fail(text) {
  ready = false;
  reviewing = inspectWhenPaused = false;
  run = null;
  el("notice").hidden = false;
  show("warning", text);
  show("status", "Offline");
  el("status").dataset.state = "error";
  el("load").hidden = !!scene;
  if (!scene) show("load", "No simulation connected");
  buttonState();
}

function setCamera(name) {
  if (!isFlat && scene) {
    stage.cameraView(name);
    el("camera").value = name;
    mapView();
  }
}
function mapView() {
  const showMap = scene?.name === "quad" && !isFlat && ["follow", "manual"].includes(stage.mode);
  el("roomOverview").hidden = !showMap;
  if (showMap) {
    const [model, other] = latestPose;
    roomMap(el("roomMap"), scene.scene, model, el("ghost").checked ? other : null);
    show("altitude", model.pos[2].toFixed(2) + " m high");
  }
}
function layers() {
  if (!scene) return;
  stage.display(el("ghost").checked, el("trail").checked);
  el("controlKey").hidden = !el("ghost").checked;
  mapView();
}

function flat() {
  if (isFlat) return;
  isFlat = true;
  const canvas = el("scene");
  if (stage) stage.dispose();
  const replacement = canvas.cloneNode(false);
  canvas.replaceWith(replacement);
  stage = new FlatView(replacement);
  el("renderer").hidden = false;
  el("camera").parentElement.hidden = true;
  el("home").hidden = true;
  el("dragHint").hidden = true;
  if (scene) {
    stage.setup(scene);
    if (latestPose) stage.setPose(...latestPose);
    layers();
  }
}

async function setupRenderer() {
  try {
    const { Stage } = await import("./live-3d.js");
    stage = new Stage(el("scene"), flat);
    stage.onOrbit = () => {
      el("camera").value = "manual";
      mapView();
    };
  } catch (error) {
    console.warn("3D unavailable. Showing live projected poses.", error);
    flat();
  }
}

function prepareChart() {
  if (!menu || !config) return;
  const canvas = el("rewardChart");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  const scale = Math.min(2, window.devicePixelRatio || 1);
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = 1;
  ctx.font = "11px Arial, sans-serif";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  // Sample n summarizes the interval from x(n - 1) to x(n). Its reward
  // is first known at the right edge, as is the corresponding ghost reward.
  const x = (i) => 23 + ((w - 29) * i) / menu.steps;
  const y = (v) => 9 + ((h - 36) * (1 - v)) / 2;
  // Target and delay changes occur only once in the first round.
  if (timedChange() && !frames[0]?.visit) {
    const change = x(((config.onset ?? 10) * 1000) / decisionMs());
    ctx.save();
    ctx.fillStyle = "#d3923314";
    ctx.fillRect(change, y(1), x(menu.steps) - change, y(-1) - y(1));
    ctx.strokeStyle = "#ad782eab";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(change, y(1));
    ctx.lineTo(change, y(-1));
    ctx.stroke();
    ctx.restore();
  }
  for (const n of [1, 0, -1]) {
    ctx.strokeStyle = n === 0 ? "#ccd8d4" : "#e4eae6";
    ctx.fillStyle = "#65766e";
    ctx.beginPath();
    ctx.moveTo(x(0), y(n));
    ctx.lineTo(w - 5, y(n));
    ctx.stroke();
    ctx.fillText(n === 0 ? "  0" : n > 0 ? "+1" : "−1", 0, y(n));
  }
  for (let quarter = 0; quarter <= 4; quarter++) {
    const step = (quarter * menu.steps) / 4;
    ctx.textAlign = quarter === 0 ? "left" : quarter === 4 ? "right" : "center";
    ctx.fillText((step * decisionMs()) / 1000 + "s", x(step), h - 7);
  }
  if (!frames.length) return;
  if (reviewing) {
    ctx.fillStyle = "#415c5980";
    ctx.fillRect(x(currentIndex + 1), y(1), 1.5, y(-1) - y(1));
  }
  ctx.fillStyle = "#c4612026";
  for (const [i, f] of frames.entries()) if (f.reversed) ctx.fillRect(x(i), y(1), x(1) - x(0), y(-1) - y(1));
  for (const [key, color] of [
    ["reference", "#8591bd"],
    ["model", "#087958"],
  ]) {
    ctx.beginPath();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    frames.forEach((f, i) => ctx.lineTo(x(i + 1), y(f[key].reward)));
    ctx.strokeStyle = color;
    ctx.lineWidth = key === "model" ? 1.94 : 1.55;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x(frames.length), y(frames.at(-1)[key].reward), 2.6, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
  }
}
new ResizeObserver(prepareChart).observe(el("rewardChart"));

function instruments(info) {
  function row(index) {
    const motor = document.createElement("div");
    motor.className = "motor";
    motor.innerHTML = `<span>Motor ${index + 1}</span><div class="track"><span></span></div><b>—</b>`;
    return motor;
  }
  const nodes = (n) => Array.from({ length: n }, (_, i) => i);
  el("motors").replaceChildren(...nodes(info.motors).map(row));
  el("sensors").replaceChildren(
    ...nodes(info.sensors).map((i) => {
      const cell = document.createElement("div");
      cell.className = "wire";
      cell.innerHTML = `<span>S${i + 1}</span><strong>—</strong>${menu.models[config.model].kind === "centered" ? '<div class="gain"><span></span></div>' : ""}`;
      return cell;
    }),
  );
  show("sensorsLabel", info.sensors + " inputs");
  const offset = config.model === "switch";
  const model = menu.models[config.model];
  const direct = model.kind === "loop";
  el("forecast").hidden = offset || (direct && !model.online);
  el("audit").hidden = direct;
  el("firstOutcome").hidden = true;
  show("actualLabel", hiddenGoal() ? "Feedback at 40 ms" : model.online ? "Actual · 40 ms" : "Actual reward");
  show("choicesLabel", direct ? "Motor output" : "Action selection");
  el("plans").setAttribute("aria-label", direct ? "Motor commands in time order" : "Total predicted reward for each proposed command");
  el("rewardMix").hidden = true;
  show(
    "wiresNote",
    menu.models[config.model].kind === "centered"
      ? "Readings before the command. The bars show the learned weight on each signal, from 0 to 2."
      : offset
        ? "Two scrambled readings give the goal offset before the command."
        : "Values before the command, in the order the model saw them.",
  );
  show(
    "memoryNote",
    config.method === "slow"
      ? "This copy updates its weights after each outcome. Restart to discard the changes."
      : menu.models[config.model].research
        ? menu.models[config.model].description || menu.models[config.model].info
        : "Only the model’s memory changes. Its pretrained weights stay fixed.",
  );
}

function proposalLabel(model, index) {
  if (!model.proposalSource) return "";
  return " · " + (index === 0 ? "Zero" : index < model.retained ? "Probe" : model.proposalSource);
}

function updateDetails(f) {
  const m = f.model;
  el("rewardMix").hidden = !Object.hasOwn(m, "longFraction") && !Object.hasOwn(m, "correctionFraction");
  if (Object.hasOwn(m, "correctionFraction")) {
    const percent = 100 * m.correctionFraction;
    const fraction =
      percent > 0 && percent < 0.01 ? "<0.01" : percent < 100 && percent > 99.99 ? ">99.99" : percent.toFixed(2);
    const adjustment = m.rankAdjustment ? ` Added rank adjustment ${signed(m.rankAdjustment, 5)}.` : "";
    show(
      "rewardMix",
      m.scoreKind === "rank"
        ? `Chosen command · ${fraction}% weight on the correction before ranking.${adjustment}`
        : `All commands · ${fraction}% weight on the correction. The remaining weight goes to the initial estimate.`,
    );
  } else if (Object.hasOwn(m, "longFraction")) {
    const long = Math.round(100 * m.longFraction);
    show(
      "rewardMix",
      m.longFraction === null
        ? "Using up to 8 outcomes while collecting enough evidence to compare the two histories."
        : `Reward estimate · ${100 - long}% from up to 8 outcomes and ${long}% from up to 16. The mix comes from prediction errors on the last two observations.`,
    );
  }
  for (const [i, value] of m.readings.entries()) {
    const cell = el("sensors").children[i];
    cell.children[1].textContent = signed(value, 3);
    if (m.gains) {
      cell.querySelector(".gain span").style.width = 50 * m.gains[i] + "%";
      cell.title = `Signal ${i + 1} · weight ${m.gains[i].toFixed(3)}`;
    }
  }
  const chart = el("plans");
  el("projectionTable").hidden = !m.pathBefore;
  if (m.direct) {
    const output = directReadout(m);
    show("selection", output.selection);
    show("planNote", output.summary);
    show("plans", output.commands);
    if (output.paths) {
      const body = el("projectionRows");
      for (const [i, values] of output.paths.entries()) {
        const row = body.rows[i] || body.insertRow();
        for (const [j, value] of values.entries()) {
          const cell = row.cells[j] || row.insertCell();
          cell.textContent = value;
        }
      }
    }
    return;
  }
  if (m.explore || !m.scores) {
    show("selection", m.explore ? "Exploring" : "Goal supplied");
    show(
      "planNote",
      m.explore
        ? "The experiment draws a random action on exploration steps."
        : "This model forecasts changes in two offsets. The planner minimizes predicted distance after two commands.",
    );
    show("plans", m.explore ? "No candidate comparison on this step." : m.count + " candidate commands");
    return;
  }
  show("selection", `Choice ${m.chosen + 1} of ${m.count}${proposalLabel(m, m.chosen)}`);
  const ranks = m.adjusted || m.scores;
  const unit = m.adjusted
    ? "adjusted rank score"
    : m.scoreKind === "rank"
      ? "rank score"
      : m.scoreKind === "mean"
        ? "mean predicted reward"
        : "total predicted reward";
  chart.setAttribute("aria-label", `Each proposed command’s ${unit}`);
  let note = `Each bar shows the predicted reward over two commands (${2 * decisionMs()} ms). The model chose the highest total.`;
  if (m.adjusted) {
    note =
      "These scores include a cost for large commands when past forecasts were inaccurate. Check other commands to see the raw reward predictions.";
  } else if (m.scoreKind === "rank") {
    note = `Bars rank commands relative to the other options. The highest score wins. Base forecast shows the original model’s corrected reward estimate for the next ${decisionMs()} ms.`;
  } else if (m.scoreKind === "mean") {
    note = `Each bar shows the mean predicted reward over two commands (${2 * decisionMs()} ms). The model chose the highest mean.`;
  }
  if (m.proposalSource) {
    const kept = m.retained === 1 ? "zero" : "zero and eight probe commands";
    note =
      `The first ${m.retained === 1 ? "bar shows" : "nine bars show"} ${kept}. ${m.proposalSource} proposals fill the remaining ${m.count - m.retained} bars. ` +
      note;
  }
  show("planNote", note);
  if (chart.children.length !== m.count) {
    chart.replaceChildren(
      ...m.scores.map(() => {
        const bar = document.createElement("span");
        bar.append(document.createElement("i"));
        return bar;
      }),
    );
  }
  const lo = Math.min(...ranks),
    hi = Math.max(...ranks);
  ranks.forEach((v, i) => {
    const node = chart.children[i];
    node.className = i === m.chosen ? "selected" : "";
    node.title = `Command ${i + 1}${proposalLabel(m, i)} · ${signed(v, 5)} ${unit}`;
    node.firstChild.style.height = `${hi === lo ? 100 : (100 * (v - lo)) / (hi - lo)}%`;
  });
}

function updateHistory() {
  const tour = menu.tours[config.body];
  show("historyTitle", tour ? "Circuit visits" : "Completed rounds");
  show(
    "historyNote",
    hiddenGoal()
      ? "The experiment ends after 20 seconds. Run again to start fresh with the same wiring and target."
      : tour
      ? "Each visit lasts 20 seconds. The learner continues across bodies. When it returns to a body, the simulation picks up where it left off."
      : "The same simulation and memory continue across 20-second rounds. The table keeps the most recent 30. Changing the setup starts a fresh run.",
  );
  el("historyRows").replaceChildren(
    ...rounds
      .slice()
      .reverse()
      .map((values) => {
        const tr = document.createElement("tr");
        for (const value of values) {
          const td = document.createElement("td");
          td.textContent = value;
          tr.append(td);
        }
        return tr;
      }),
  );
}

function pose(primary, control, tick) {
  latestPose = [primary, control];
  elapsedTicks = tick;
  stage.setPose(primary, control);
  show("elapsed", clock((tick * menu.tickMs) / 1000));
  if (hiddenGoal()) {
    const pending = tick * menu.tickMs <= 10000;
    el("delayBadge").dataset.state = pending ? "pending" : "active";
    show("delayBadge", pending ? "Goal moves at 10 s" : "Goal moved · reward only");
  } else if (config.delay) {
    // Tick 500 is the last ordinary measurement. Scrubbing uses this same
    // clock, rather than the time of the latest packet received.
    const pending = config.onset && tick * menu.tickMs <= config.onset * 1000;
    el("delayBadge").dataset.state = pending ? "pending" : "active";
    show(
      "delayBadge",
      pending
        ? `No added delay · +${config.delay} ms at ${config.onset} s`
        : `${config.delay} ms delay${config.onset ? " active" : ""}`,
    );
  }
  const balance = ["cartpole", "wheel"].includes(scene.name);
  const status = distance(scene.name, primary);
  if (scene.name === "quad") {
    show("reached", primary.reached + " vs " + control.reached);
    mapView();
  }
  show("distance", balance ? status.toFixed(1) + "°" : status.toFixed(3) + (hiddenGoal() ? "" : " m"));
  el("fallen").hidden = !primary.down;
}

function result(f, fromHistory = false) {
  if (!fromHistory) {
    reviewing = false;
    el("auditPanel").hidden = true;
    if (f.step === 1) {
      firstPose =
        frames.length && !f.transition
          ? [{ ...scene.scene, ...frames.at(-1).model.poses.at(-1) }, frames.at(-1).reference.poses.at(-1)]
          : [scene.scene, scene.other];
      frames = [];
    }
    frames.push(f);
    currentIndex = frames.length - 1;
  }
  el("cursor").max = String(frames.length);
  el("cursor").value = String(currentIndex + 1);
  show("cursorNumber", String(currentIndex + 1));
  const a = f.model,
    b = f.reference;
  const tour = menu.tours[config.body];
  const delta = a.mean - b.mean;
  const label = tour ? `Visit ${f.visit + 1} / ${tour.length}` : `Round ${f.visit + 1}`;
  show("round", label + (f.altered ? " · modified" : ""));
  show("modelMean", signed(a.mean, 3));
  show("controlMean", signed(b.mean, 3));
  if (timedChange()) {
    const end = ((f.visit + 1) * menu.steps * decisionMs()) / 1000;
    show("lateHeading", `Mean reward · ${end - 10}–${end} s`);
    show("modelLate", signed(a.late, 3));
    show("controlLate", signed(b.late, 3));
  }
  show("advantage", signed(delta, 3));
  el("advantage").dataset.tone = Math.abs(delta) < 0.0005 ? "" : delta > 0 ? "good" : "bad";
  show("compared", "Mean reward difference");
  show("progress", f.step + " / " + menu.steps);
  show("crashes", `${a.crashes} vs ${b.crashes}`);
  show("reward", signed(a.firstReward ?? a.reward, 3));
  el("firstOutcome").hidden = !a.firstAction;
  if (a.firstAction) show("firstOutcome", "Full 80 ms reward " + signed(a.reward, 3) + " · " + directReadout(a).selection);
  if (a.commandChange != null) {
    show("predictionLabel", "Command change");
    show("prediction", a.commandChange.toFixed(3));
  } else {
    show("predictionLabel", a.privateCalls ? "Private updates" : a.firstAction ? "Predicted · 40 ms" : a.scoreKind === "rank" ? "Base forecast" : "Predicted reward");
    show("prediction", a.privateCalls ? a.privateCalls.join(" + ") : signed(a.prediction, 3));
  }
  show("decisionMode", a.privateCalls ? a.calls + " calls" : a.direct ? (a.pathBefore ? a.calls + " rounds" : a.calls === 2 ? "Two updates" : "One update") : a.explore ? "Exploring" : a.count + " proposals");
  el("reversal").hidden = !f.reversed;
  a.action.forEach((value, i) => {
    const motor = el("motors").children[i],
      bar = motor.querySelector(".track span");
    motor.querySelector("b").textContent = signed(value);
    bar.style.width = 50 * Math.abs(value) + "%";
    bar.style.left = 50 + Math.min(0, value) * 50 + "%";
  });
  if (!fromHistory && f.step === menu.steps) {
    rounds.push([
      f.visit + 1,
      menu.worlds[scene.name],
      signed(a.mean, 3),
      signed(b.mean, 3),
      signed(delta, 3),
      `${a.crashes} vs ${b.crashes}`,
      frames.some((step) => step.reversed) ? "Reversed" : f.altered ? "Restored" : "Original",
    ]);
    if (rounds.length > 30) rounds.shift();
    updateHistory();
  }
  if (!el("inside").hidden) updateDetails(f);
  prepareChart();
  el("save").disabled = false;
  buttonState();
  if (inspectWhenPaused && !fromHistory) inspectDecision();
}

function timingLabels() {
  const model = menu.models[config.model];
  const reference = menu.models[config.reference];
  const ms = decisionMs(),
    other = referenceMs();
  const comparison =
    {
      neutral: "The comparison sends zero on every wire. This can still produce thrust or motion.",
      random: "The comparison sends random commands without planning.",
      frozen: "The comparison starts from the same checkpoint and never updates its weights. Its memory still changes.",
      previous: "The ghost runs the same weights and receives feedback for the old goal. Both scores use the actual goal.",
    }[config.reference] ||
    (reference?.research
      ? `${comparisonName()} · ${reference.parameters.toLocaleString("en-US")} fixed weights. ${reference.description || reference.info}`
      : `${comparisonName()} starts with the same body and wiring. Both runs use the same weight update setting.`);
  const alignment = hiddenGoal()
    ? "Every 20 ms tick counts toward the score. Each controller receives only its command’s final reward." +
      (config.reference === "r10-rank"
        ? " Rank acts every 80 ms. The recurrent network acts every 40 ms."
        : " Both act every 40 ms.")
    : model.online || reference?.online
    ? "Both scores cover 80 ms. The streaming controller can update its motors halfway through."
    : ms === other
      ? `Both runs choose a command every ${ms} ms.`
      : `The comparison chooses every ${other} ms. Both rewards cover the same ${ms} ms interval, which can include parts of two comparison commands.`;
  const planning = model.kind === "loop"
    ? model.info
    : model.immediate
    ? `The model plans all ${menu.steps} commands.`
    : `Each round has ${menu.steps} decisions. The run starts with eight random moves and about 15% exploration after that.`;
  const delay = config.onset
    ? ` Both bodies start without added delay. After ${config.onset} seconds, each motor receives its commands ${config.delay} ms late without warning. The extra scores average the final ten seconds of each round.`
    : config.delay
      ? ` Both bodies receive commands ${config.delay} ms after the controllers send them.`
      : "";
  const tour = menu.tours[config.body];
  const next = hiddenGoal()
    ? "The hidden target changes once at 10 s. This experiment ends at 20 s."
    : tour
    ? `The circuit stops after ${tour.length} visits.`
    : "The next round continues with the same body and memory.";
  show("comparisonInfo", `${comparison} ${alignment}${delay}`);
  show(
    "protocol",
    model.kind === "loop" ? `Seed ${config.seed} · ${menu.steps} intervals of ${ms} ms per round. ${planning} ${next}` :
      `Seed ${config.seed} · ${menu.ticks} ticks of ${menu.tickMs} ms per command · ${1000 / ms} decisions per second. ${planning} ${next}`,
  );
  show("guideCadence", `One step advances the model by ${ms} ms.`);
  const choices = model.timing ? model.description || model.info || planning : planning;
  show("guideProtocol", `${alignment}${delay} ${choices} The chart shows measured rewards.`);
  show("rewardWindow", `Reward per ${ms} ms`);
  el("rewardChart").setAttribute("aria-label", `Measured reward from −1 to +1 per ${ms} ms. ${alignment}${delay}`);
  show("historyModel", `Model · ${ms} ms`);
  show("historyReference", `Comparison · ${other} ms`);
  show("auditFirst", `First ${ms} ms`);
  show("auditNext", `Next ${ms} ms`);
  el("save").title = `Download up to ${menu.steps} model decisions and the comparison over the same time`;
}

function beginScene(info) {
  setTiming(info);
  const model = menu.models[config.model];
  setMotorDelay(config, model, info.delay, info.onset);
  delayOptions();
  el("delayBadge").hidden = !config.delay && !hiddenGoal();
  el("lateScores").hidden = !timedChange();
  show("lateHeading", "Mean reward · 10–20 s");
  show("modelLate", "—");
  show("controlLate", "—");
  showStudy();
  timingLabels();
  scene = info;
  latestPose = [info.scene, info.other];
  stage.setup(info);
  if (!isFlat) el("camera").value = stage.mode;
  layers();
  instruments(info);
  const kind = physical(info.name),
    label = menu.worlds[info.name];
  show("bodyName", label);
  show("bodyTitle", label);
  show("task", tasks[kind]);
  show(
    "setupInfo",
    `${info.parameters.toLocaleString("en-US")} weights · ${modeText()} · ${info.sensors} sensors · ${info.motors} motor${info.motors === 1 ? "" : "s"} · ${decisionMs()} ms per ${menu.models[config.model].online ? "interval" : "command"}`,
  );
  show(
    "weights",
    `${menu.models[config.model].file} · ${info.parameters.toLocaleString("en-US")} parameters · ${modeText()}`,
  );
  show(
    "taskInfo",
    tasks[kind] +
      " " +
      (kind === "hidden"
        ? "Five shuffled sensor wires and the last reward reach the network. The marker is for the viewer only. " +
          ({
            "hidden-slide": "The puck slides under forces from three motors.",
            "hidden-contact": "A second puck can knock the driven puck away.",
            "hidden-lattice": "The connecting lines show springs between moving masses.",
            "hidden-rotors": "The puck’s two coordinates represent coupled angles.",
          })[info.name]
        : kind === "quad"
        ? "The quad flies in a three-dimensional room. When the targets differ, the ghost’s target is violet."
        : kind === "wheel"
          ? "The pivot is passive. Spinning the wheel one way pushes the arm the other way. The simulation continues if the arm falls."
          : kind === "tanks"
            ? "Water flows through the lower connecting pipe toward the lower level. The violet markers show the comparison levels."
            : kind === "crane"
              ? "The motor drives the trolley along a rail. The suspended load can keep swinging after the trolley stops."
              : kind === "tray"
                ? "The ball rolls under gravity on a tilting surface. Both trays start with the same target, motor response and wiring."
                : "The physics run in a plane. The 3D geometry illustrates that motion.") +
      (info.name.startsWith("delayed") ? " The motors receive each command one decision later." : ""),
  );
  show(
    "distanceLabel",
    kind === "cartpole"
      ? "Pole tilt"
      : kind === "wheel"
        ? "Tilt from upright"
        : kind === "tanks"
          ? "Combined level error"
          : "Distance to target",
  );
  show("targetKey", hiddenGoal() ? "Hidden goal" : ["cartpole", "wheel"].includes(kind) ? "Upright" : "Target");
  show("crashLabel", kind === "cartpole" ? "Falls · model vs comparison" : "Crashes · model vs comparison");
  el("arrivals").hidden = kind !== "quad";
  el("resets").hidden = !["raw_drone", "cartpole", "quad"].includes(kind);
  el("fallen").hidden = !info.scene.down;
  el("load").hidden = true;
  pose(info.scene, info.other, elapsedTicks);
}

function begin(ws, info) {
  frames = [];
  rounds = [];
  elapsedTicks = 0;
  currentIndex = -1;
  reviewing = inspectWhenPaused = false;
  el("auditPanel").hidden = true;
  run = new Playback(menu, {
    send: (message) => {
      if (ws.readyState === 1) ws.send(JSON.stringify(message));
    },
    scene: beginScene,
    pose,
    result,
    intervention: () => {
      el("reverse").checked = true;
      el("plannedFlip").hidden = true;
    },
  });
  run.speed = Number(el("speed").value);
  run.visible = !document.hidden;
  run.pauseAtEnd = el("pauseEnd").checked;
  beginScene(info);
  run.reverseAt = reversalStep();
  replaceUrl();
  show("plannedFlip", run.reverseAt === 1 ? "Motors reverse on start" : "Motors reverse at 10 s");
  el("plannedFlip").hidden = !run.reverseAt;
  ready = true;
  updateHistory();
  prepareChart();
  for (const id of ["modelMean", "controlMean", "advantage", "reward", "prediction", "crashes", "selection"])
    show(id, "—");
  show("predictionLabel", "Predicted reward");
  show("plans", "Waiting for the first command.");
  el("projectionTable").hidden = true;
  show("planNote", "");
  show("decisionMode", "Waiting");
  show("progress", "0 / " + menu.steps);
  show("round", menu.tours[config.body] ? "Visit 1 / 6" : "Round 1");
  el("advantage").dataset.tone = "";
  el("reversal").hidden = true;
  el("save").disabled = true;
  run.play(playingOnReady);
  buttonState();
}

function connect(options, play = true) {
  ready = false;
  run = null;
  frames = [];
  rounds = [];
  currentIndex = -1;
  reviewing = inspectWhenPaused = false;
  el("save").disabled = true;
  el("auditPanel").hidden = true;
  playingOnReady = play;
  savedParams = options;
  socket?.close();
  el("load").hidden = false;
  show("load", "Loading a fresh model…");
  show("status", "Connecting");
  el("status").dataset.state = "";
  el("notice").hidden = true;
  el("settings").disabled = true;
  buttonState();
  const url = new URL("/ws/experiment", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = (socket = new WebSocket(url));
  ws.onmessage = (e) => {
    if (socket !== ws) return;
    try {
      const data = JSON.parse(e.data);
      if (data.type === "hello") {
        menu = data;
        config = specification(menu, savedParams);
        setTiming({});
        const requested = savedParams.get("model");
        fillOptions();
        if (requested && requested !== config.model) {
          savedParams = experimentParams();
          fail(
            "The requested checkpoint is unavailable. Select another model or start again with " +
              menu.models[config.model].label +
              ".",
          );
          return;
        }
        ws.send(JSON.stringify({ type: "start", ...config }));
      } else if (data.type === "ready") begin(ws, data);
      else if (data.type === "step") run?.receive(data);
      else if (data.type === "inspection" && run) showAudit(data);
      else if (data.type === "error") fail(data.text);
    } catch (error) {
      console.error(error);
      fail("The viewer could not show this run. " + error.message);
    }
  };
  ws.onclose = () => {
    if (socket !== ws) return;
    fail("The live connection closed. Reconnecting starts a fresh run with this seed.");
  };
}

function restart(overrides = {}) {
  if (config) connect(new URLSearchParams({ ...Object.fromEntries(experimentParams()), ...overrides }));
  else connect(savedParams);
}

el("play").onclick = () => {
  if (!run) return;
  if (run.finished) return restart();
  if (reviewing) seek(frames.length - 1);
  el("auditPanel").hidden = true;
  run.play(!run.playing);
  buttonState();
};
el("step").onclick = () => {
  if (reviewing) return seek(currentIndex + 1);
  if (!run || run.finished) return;
  const inFlight = run.waiting || run.frame;
  run.play(false);
  if (!inFlight) run.request();
  buttonState();
};
el("restart").onclick = () => restart();
el("retry").onclick = () => connect(savedParams);
el("speed").onchange = () => {
  if (run) run.speed = Number(el("speed").value);
};
el("ghost").onchange = el("trail").onchange = layers;
el("delay").onchange = () => restart({ delay: el("delay").checked ? 40 : 0 });
el("motorDelay").onchange = () => {
  const setting = el("motorDelay").value;
  restart(setting === "change" ? { delay: 60, onset: 10 } : { delay: Number(setting), onset: 0 });
};
el("reverse").onchange = () => {
  if (!run) return;
  run.reverse = el("reverse").checked;
  if (run.reverseAt && run.completed < run.reverseAt) {
    run.reverseAt = null;
    savedParams.delete("reverseAt");
    el("plannedFlip").hidden = true;
    replaceUrl();
  }
};
el("pauseEnd").onchange = () => {
  if (!run) return;
  run.pauseAtEnd = el("pauseEnd").checked;
  replaceUrl();
};
el("example").onchange = () => {
  const selected = experiments[el("example").value];
  if (selected) connect(new URLSearchParams(selected));
};
el("camera").onchange = () => setCamera(el("camera").value);
el("home").onclick = () => setCamera(scene?.name === "quad" ? "follow" : "auto");
el("setup").onsubmit = (e) => {
  e.preventDefault();
  const seed = Number(el("seed").value);
  restart({ seed: seed === config.seed ? (seed + 1) % 2147483648 : seed });
};
el("seed").onchange = () => {
  if (el("seed").checkValidity() && Number(el("seed").value) !== config.seed)
    restart({ seed: Number(el("seed").value) });
};
for (const id of ["learn", "body", "model", "reference"]) {
  el(id).onchange = () => {
    const model = menu.models[el("model").value];
    restart({
      model: el("model").value,
      body: el("body").value,
      reference: id === "model" && model.research ? model.frozen[0] : el("reference").value,
      method: el("learn").checked ? "slow" : "frozen",
    });
  };
}
el("help").onclick = () => el("guide").showModal();

function fullscreenState() {
  const expanded = !!document.fullscreenElement || document.body.classList.contains("expanded");
  const button = el("expand");
  button.title = expanded ? "Exit expanded view (F)" : "Expand viewer (F)";
  button.setAttribute("aria-label", button.title);
  icon(button.firstElementChild, expanded ? "shrink" : "expand");
}
el("expand").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (document.body.classList.contains("expanded")) document.body.classList.remove("expanded");
  else {
    try {
      await el("workspace").requestFullscreen();
    } catch {
      document.body.classList.add("expanded");
    }
  }
  fullscreenState();
};
document.addEventListener("fullscreenchange", fullscreenState);
document.addEventListener("visibilitychange", () => {
  run?.visibility(!document.hidden);
  buttonState();
});
document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey || el("guide").open)
    return;
  if (event.key === "Escape" && document.body.classList.contains("expanded")) {
    document.body.classList.remove("expanded");
    fullscreenState();
    return;
  }
  if (event.target.matches?.("input,select,textarea") || (event.key === " " && event.target.matches?.("button,a")))
    return;
  const id = { " ": "play", arrowright: "step", r: "restart", c: "home", f: "expand" }[event.key.toLowerCase()];
  if (id) {
    event.preventDefault();
    el(id).click();
  }
});
for (const button of document.querySelectorAll("[data-panel]"))
  button.onclick = () => {
    for (const tab of document.querySelectorAll("[data-panel]")) {
      tab.setAttribute("aria-pressed", String(tab === button));
      el(tab.dataset.panel).hidden = tab !== button;
    }
    if (button.dataset.panel === "inside" && frames.length) updateDetails(frames[currentIndex]);
  };
el("save").onclick = () => {
  if (!frames.length) return;
  const comparison = ["frozen", "previous"].includes(config.reference) ? config.model : config.reference;
  const data = {
    config,
    modelLabel: menu.models[config.model].label,
    referenceLabel: comparisonName(),
    checkpoint: menu.models[config.model].file,
    referenceCheckpoint: menu.models[comparison]?.file ?? null,
    calibration: menu.models[config.model].calibration,
    rewardHistory: menu.models[config.model].rewardHistory ?? null,
    referenceRewardHistory: menu.models[comparison]?.rewardHistory ?? null,
    referenceCalibration: menu.models[comparison]?.calibration ?? null,
    tickMs: menu.tickMs,
    ticksPerDecision: menu.ticks,
    referenceTicksPerDecision: menu.referenceTicks,
    motorDelayMs: config.delay ?? 0,
    motorDelayOnsetSeconds: config.onset ?? 0,
    steps: menu.steps,
    referenceSteps: (menu.steps * menu.ticks) / menu.referenceTicks,
    round: frames.at(-1).visit + 1,
    body: scene.name,
    initial: firstPose,
    frames,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
  const link = document.createElement("a");
  const delay = config.delay ? `-delay${config.delay}` : "";
  const onset = config.onset ? `-at${config.onset}s` : "";
  link.download = `living-lab-${config.seed}-${config.model}${delay}${onset}-${data.round}.json`;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
};

function seek(index) {
  if (!run || run.playing || run.waiting || !frames.length) return;
  el("auditPanel").hidden = true;
  currentIndex = clamp(index, 0, frames.length - 1);
  reviewing = currentIndex < frames.length - 1;
  const f = frames[currentIndex];
  stage.rewind(frames.slice(0, currentIndex));
  for (let i = 0; i < menu.ticks; i++)
    pose(f.model.poses[i], f.reference.poses[i], (f.number - 1) * menu.ticks + i + 1);
  result(f, true);
}
el("cursor").oninput = () => seek(Number(el("cursor").value) - 1);
el("latest").onclick = () => seek(frames.length - 1);
el("closeAudit").onclick = () => {
  el("auditPanel").hidden = true;
  el("audit").focus();
};

function inspectDecision() {
  inspectWhenPaused = false;
  if (!run || !frames.length) return;
  run.play(false);
  if (run.waiting) {
    inspectWhenPaused = true;
    buttonState();
    return;
  }
  // Exploration bypasses selection. Prefer the most recent ranked choice.
  let index = currentIndex;
  while (index >= 0 && frames[index].model.explore) index--;
  if (index < 0) index = frames.findIndex((f) => !f.model.explore);
  if (index < 0) {
    buttonState();
    return;
  }
  if (currentIndex !== index) seek(index);
  const f = frames[index];
  buttonState();
  el("auditPanel").hidden = false;
  el("auditTable").hidden = true;
  el("auditTable").open = false;
  el("auditPlot").replaceChildren();
  show("auditCaption", "");
  show("auditTitle", `Alternatives at decision ${f.step}`);
  show("auditSummary", `Testing ${f.model.count} commands on separate copies of the body…`);
  el("auditTitle").focus({ preventScroll: true });
  el("auditPanel").scrollIntoView({ block: "nearest" });
  if (f.inspection) showAudit(f.inspection);
  else socket.send(JSON.stringify({ type: "inspect", number: f.number }));
}
el("audit").onclick = inspectDecision;

function showAudit(data) {
  const f = frames[currentIndex];
  if (!f || run.playing || el("auditPanel").hidden) return;
  if (data.error) {
    show("auditSummary", data.error);
    return;
  }
  if (f.number !== data.number) return;
  f.inspection = data;
  const { proposals, outcomes } = data;
  const ms = decisionMs();
  const values = outcomes.map(([a, b]) => (a + b) / 2);
  const chosen = f.model.chosen;
  const zero = proposals.findIndex((row) => row.every((x) => x === 0));
  const { best, winners, message: comparison } = compareOutcomes(values, chosen);
  show(
    "auditSummary",
    `${comparison} Each copy started just before this decision and held its command for ${2 * ms} ms. Scores are the means of both outcomes.`,
  );
  const highlights = [
    ["Model choice " + (chosen + 1), values[chosen]],
    ["Best of " + values.length, best],
  ];
  if (zero >= 0) highlights.push(["Zero command", values[zero]]);
  el("auditPlot").replaceChildren(
    ...highlights.map(([name, value]) => {
      const row = document.createElement("div");
      row.className = "audit-row";
      row.innerHTML = `<span>${name}</span><div class="track"><span style="left:${50 + Math.min(0, value) * 50}%;width:${50 * Math.abs(value)}%"></span></div><strong>${signed(value, 3)}</strong>`;
      return row;
    }),
  );
  const start = (f.number - 1) * ms;
  const onset = (config.onset ?? 0) * 1000;
  const delay =
    config.delay && start >= onset
      ? ` Each copy applied the queued command for the first ${config.delay} ms.`
      : config.onset && start + 2 * ms > onset
        ? ` The ${config.delay} ms motor delay starts between these outcomes.`
        : "";
  show(
    "auditCaption",
    `The live decision covers ${ms} ms.${delay} These extra simulations cannot change the run or train the network.`,
  );
  show("auditPrediction", f.model.scoreKind === "rank" ? "Rank score" : "Predicted mean");
  // Older controllers send sums. Round 10 sends two-step means or ranking scores.
  const divisor = f.model.scoreKind ? 1 : 2;
  const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
  el("auditRows").replaceChildren(
    ...order.map((i) => {
      const row = document.createElement("tr");
      row.classList.toggle("selected", i === chosen);
      row.classList.toggle("best", winners[i] && !winners.every(Boolean));
      const prediction = f.model.scores ? signed(f.model.scores[i] / divisor, 4) : "—";
      const text = [
        String(i + 1) + proposalLabel(f.model, i) + (i === chosen ? " · chosen" : ""),
        proposals[i].map((v) => signed(v, 2)).join(" / "),
        prediction,
        ...outcomes[i].map((v) => signed(v, 4)),
        signed(values[i], 4),
      ];
      for (const value of text) {
        const td = document.createElement("td");
        td.textContent = value;
        row.append(td);
      }
      return row;
    }),
  );
  el("auditTable").hidden = false;
  el("auditPanel").scrollIntoView({ block: "nearest" });
}

function animate(now) {
  run?.animate(now);
  stage?.render();
  requestAnimationFrame(animate);
}
async function boot() {
  await setupRenderer();
  requestAnimationFrame(animate);
  if (location.protocol === "file:")
    fail("Start the local lab with python -m lab.watch --live-3d and open its HTTP address.");
  else connect(params, playingOnReady);
}
boot().catch((error) => fail(error.message));
