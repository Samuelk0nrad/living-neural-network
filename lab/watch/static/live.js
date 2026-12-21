import { Playback, clamp, signed, clock, specification, physical, distance, compareOutcomes } from "./live-core.js";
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
  polar: "Move the sliding tip along the rotating boom to the target.",
  arm: "Reach the orange target with the tip of the arm.",
  tracker: "Keep the puck on the moving target.",
  rover: "Drive the axle midpoint to the target.",
  cartpole: "Keep the pole upright and the cart near the center.",
  raw_drone: "Stay airborne and reach the target using two raw rotors.",
  quad: "Reach the target while avoiding obstacles using four raw rotors.",
};

function choices(id, entries, value) {
  const box = el(id);
  box.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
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
  arm: { body: "arm" },
  tracker: { body: "tracker" },
  rover: { body: "rovers", model: "learned", reference: "fixed", method: "slow", seed: 24000 },
  lab: { body: "lab", model: "wire", reference: "frozen", method: "slow", seed: 14000 },
  quad: { body: "quad" },
  ranking: { body: "cartpole", model: "ranking", seed: 41000, stop: 1 },
  switch: { body: "tracker", model: "switched", reference: "steady", seed: 40000, reverseAt: 101, stop: 1 },
  polar: { body: "polar", model: "path", reference: "teacher", seed: 42000, stop: 1 },
};
function experimentParams() {
  const url = new URLSearchParams(config);
  if (["1", "101"].includes(savedParams.get("reverseAt"))) url.set("reverseAt", savedParams.get("reverseAt"));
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

function fillOptions() {
  const m = menu.models[config.model];
  choices(
    "model",
    Object.entries(menu.models).map(([k, v]) => [k, v.label]),
    config.model,
  );
  choices(
    "body",
    m.bodies.map((k) => [k, menu.worlds[k]]),
    config.body,
  );
  choices(
    "reference",
    m[config.method].map((k) => [k, menu.controls[k] || menu.models[k].label]),
    config.reference,
  );
  el("seed").value = config.seed;
  el("learn").checked = config.method === "slow";
  el("reverse").checked = false;
  el("settings").disabled = false;
  show("referenceLabel", comparisonName());
  show("controlKey", comparisonName());
  show("modelTitle", m.label);
  show("modelDetails", m.info);
  const study = ["switched", "steady"].includes(config.model)
    ? "motor-switch"
    : ["path", "teacher"].includes(config.model)
      ? "center-path"
      : config.model === "ranking"
        ? "candidates"
        : null;
  el("trialStudy").hidden = !study;
  if (study) {
    show(
      "trialFinding",
      study === "candidates"
        ? "On the cart, the model chose worse commands than a random nonzero proposal in all six fits. Pause and check other commands to inspect one choice."
        : study === "motor-switch"
          ? "Across three bodies, reversal training improved the first two seconds after a switch in four of six training runs. The test required five."
          : "Two-step training improved average reward on the new arm in all six training runs. The quadcopter crashed four more times across 24 trials.",
    );
    el("trialLink").href = "dashboard.html#experiments?study=" + study;
  }
  show(
    "comparisonInfo",
    {
      neutral: "The comparison sends zero on every wire. This can still produce thrust or motion.",
      random: "The comparison sends every command from the same random schedule, without planning.",
      frozen: "The comparison starts from the same checkpoint and never updates its weights. Its memory still changes.",
    }[config.reference] ||
      `${comparisonName()} starts with the same body, wiring and candidate actions. Both use the same weight update setting.`,
  );
  el("example").disabled = false;
  el("example").value = "";
  el("pauseEnd").checked = savedParams.get("stop") === "1";
  for (const opt of el("example").options) {
    const trial = experiments[opt.value];
    if (trial) opt.disabled = !!trial.model && !menu.models[trial.model];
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
  el("audit").disabled = !ready || !frames.some((f) => !f.model.explore) || (!playing && !!run?.waiting);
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
  const x = (i) => 23 + ((w - 29) * i) / ((menu?.steps || 200) - 1);
  const y = (v) => 9 + ((h - 36) * (1 - v)) / 2;
  for (const n of [1, 0, -1]) {
    ctx.strokeStyle = n === 0 ? "#ccd8d4" : "#e4eae6";
    ctx.fillStyle = "#65766e";
    ctx.beginPath();
    ctx.moveTo(x(0), y(n));
    ctx.lineTo(w - 5, y(n));
    ctx.stroke();
    ctx.fillText(n === 0 ? "  0" : n > 0 ? "+1" : "−1", 0, y(n));
  }
  for (const t of [0, 5, 10, 15, 20]) {
    ctx.textAlign = t === 0 ? "left" : t === 20 ? "right" : "center";
    ctx.fillText(t + "s", x((t / 20) * 199), h - 7);
  }
  if (!frames.length) return;
  if (reviewing) {
    ctx.fillStyle = "#415c5980";
    ctx.fillRect(x(currentIndex), y(1), 1.5, y(-1) - y(1));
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
    frames.forEach((f, i) => ctx.lineTo(x(i), y(f[key].reward)));
    ctx.strokeStyle = color;
    ctx.lineWidth = key === "model" ? 1.94 : 1.55;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x(frames.length - 1), y(frames.at(-1)[key].reward), 2.6, 0, 2 * Math.PI);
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
  el("forecast").hidden = offset;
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
      : "Only the model’s memory changes. Its pretrained weights stay fixed.",
  );
}

function updateDetails(f) {
  const m = f.model;
  for (const [i, value] of m.readings.entries()) {
    const cell = el("sensors").children[i];
    cell.children[1].textContent = signed(value, 3);
    if (m.gains) {
      cell.querySelector(".gain span").style.width = 50 * m.gains[i] + "%";
      cell.title = `Signal ${i + 1} · weight ${m.gains[i].toFixed(3)}`;
    }
  }
  const chart = el("plans");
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
  show("selection", `Choice ${m.chosen + 1} of ${m.count}`);
  show("planNote", "Each bar shows relative predicted reward over two commands. The model chose the highest total.");
  if (chart.children.length !== m.count) {
    chart.replaceChildren(
      ...m.scores.map(() => {
        const bar = document.createElement("span");
        bar.append(document.createElement("i"));
        return bar;
      }),
    );
  }
  const lo = Math.min(...m.scores),
    hi = Math.max(...m.scores);
  m.scores.forEach((v, i) => {
    const node = chart.children[i];
    node.className = i === m.chosen ? "selected" : "";
    node.title = `Command ${i + 1} · ${signed(v, 5)} total predicted reward`;
    node.firstChild.style.height = `${hi === lo ? 100 : (100 * (v - lo)) / (hi - lo)}%`;
  });
}

function updateHistory() {
  const tour = menu.tours[config.body];
  show("historyTitle", tour ? "Circuit visits" : "Completed rounds");
  show(
    "historyNote",
    tour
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
  const balance = scene.name === "cartpole";
  const status = distance(scene.name, primary);
  if (scene.name === "quad") {
    show("reached", primary.reached + " vs " + control.reached);
    mapView();
  }
  show("distance", balance ? status.toFixed(1) + "°" : status.toFixed(3) + " m");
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
  show("advantage", signed(delta, 3));
  el("advantage").dataset.tone = Math.abs(delta) < 0.0005 ? "" : delta > 0 ? "good" : "bad";
  show("compared", "Mean reward difference");
  show("progress", f.step + " / " + menu.steps);
  show("crashes", `${a.crashes} vs ${b.crashes}`);
  show("reward", signed(a.reward, 3));
  show("prediction", signed(a.prediction, 3));
  show("decisionMode", a.explore ? "Exploring" : a.count + " proposals");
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

function beginScene(info) {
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
    `${info.parameters.toLocaleString("en-US")} weights · ${modeText()} · ${info.sensors} sensors · ${info.motors} motor${info.motors === 1 ? "" : "s"}`,
  );
  show(
    "weights",
    `${menu.models[config.model].file} · ${info.parameters.toLocaleString("en-US")} parameters · ${modeText()}`,
  );
  show(
    "taskInfo",
    tasks[kind] +
      " " +
      (kind === "quad"
        ? "The quad flies in a three-dimensional room. When the targets differ, the ghost’s target is violet."
        : "The physics run in a plane. The 3D geometry illustrates that motion.") +
      (info.name.startsWith("delayed") ? " The motors receive each command one decision later." : ""),
  );
  show(
    "protocol",
    `Seed ${config.seed} · 50 ticks per second · 10 decisions per second. Each round measures 200 commands, including exploration.${menu.tours[config.body] ? " The circuit stops after six visits." : " The next round continues with the same body and memory."}`,
  );
  show("distanceLabel", kind === "cartpole" ? "Pole tilt" : "Distance to target");
  show("targetKey", kind === "cartpole" ? "Upright" : "Target");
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
  run.reverseAt = ["1", "101"].includes(savedParams.get("reverseAt")) ? Number(savedParams.get("reverseAt")) : null;
  run.pauseAtEnd = el("pauseEnd").checked;
  show("plannedFlip", run.reverseAt === 1 ? "Motors reverse on start" : "Motors reverse at 10 s");
  el("plannedFlip").hidden = !run.reverseAt;
  ready = true;
  beginScene(info);
  updateHistory();
  prepareChart();
  for (const id of ["modelMean", "controlMean", "advantage", "reward", "prediction", "crashes", "selection"])
    show(id, "—");
  show("plans", "Waiting for the first command.");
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
  el(id).onchange = () =>
    restart({
      model: el("model").value,
      body: el("body").value,
      reference: el("reference").value,
      method: el("learn").checked ? "slow" : "frozen",
    });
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
  const comparison = config.reference === "frozen" ? config.model : config.reference;
  const data = {
    config,
    checkpoint: menu.models[config.model].file,
    referenceCheckpoint: menu.models[comparison]?.file ?? null,
    tickMs: menu.tickMs,
    ticksPerDecision: menu.ticks,
    round: frames.at(-1).visit + 1,
    body: scene.name,
    initial: firstPose,
    frames,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
  const link = document.createElement("a");
  link.download = `living-lab-${config.seed}-${config.model}-${data.round}.json`;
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
  const values = outcomes.map(([a, b]) => (a + b) / 2);
  const chosen = f.model.chosen;
  const zero = proposals.findIndex((row) => row.every((x) => x === 0));
  const { best, winners, message: comparison } = compareOutcomes(values, chosen);
  show(
    "auditSummary",
    `${comparison} Each copy started just before this decision and held its command for 200 ms. Scores are the means of both outcomes.`,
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
  show(
    "auditCaption",
    "The original run took just the first 100 ms before choosing again. These extra simulations cannot change it or train the network.",
  );
  const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
  el("auditRows").replaceChildren(
    ...order.map((i) => {
      const row = document.createElement("tr");
      row.classList.toggle("selected", i === chosen);
      row.classList.toggle("best", winners[i] && !winners.every(Boolean));
      const prediction = f.model.scores ? signed(f.model.scores[i] / 2, 4) : "—";
      const text = [
        String(i + 1) + (i === chosen ? " · chosen" : ""),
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
