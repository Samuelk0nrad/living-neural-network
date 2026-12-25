import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { test } from "node:test";

import { specification } from "../watch/static/live-core.js";

const ids = ["faster", "original", "short_training", "short_control", "wide"];
const latency = ["variable", "original440", "fast440", "constant", "joint440"];
const menu = {
  type: "hello",
  ticks: 5,
  steps: 200,
  tickMs: 20,
  worlds: { cartpole: "Cart & pole", polar: "Telescoping arm", rover: "Rover" },
  tours: {},
  controls: { neutral: "Zero commands" },
  models: {},
};
for (const id of [...ids, ...latency, "immediate"]) {
  const ticks = ["faster", "short_control", "wide", "variable", "fast440", "constant"].includes(id) ? 4 : 5;
  const group = latency.includes(id) ? latency : ids;
  menu.models[id] = {
    label: id + " label",
    info: id + " information",
    ticks,
    steps: 1000 / ticks,
    timing: group.includes(id),
    latency: latency.includes(id),
    immediate: true,
    bodies: Object.keys(menu.worlds),
    frozen: ["neutral", ...group.filter((other) => id !== other)],
  };
}

test("only timing links send a numeric 40 ms delay and ordinary requests keep their old shape", () => {
  for (const model of Object.keys(menu.models)) {
    for (const delay of ["40", "0", "20", "40.0", "bad"]) {
      const trial = specification(menu, new URLSearchParams({ model, delay }));
      if (model !== "immediate" && delay === "40") assert.equal(trial.delay, 40);
      else assert.ok(!("delay" in trial));
    }
  }
});

test("only the delay study supports 60 ms and onset is accepted only with 60 ms", () => {
  for (const model of Object.keys(menu.models)) {
    for (const delay of ["0", "40", "60", "bad"]) {
      for (const onset of ["0", "10", "20", "bad"]) {
        const request = specification(menu, new URLSearchParams({ model, delay, onset }));
        const scheduled = latency.includes(model) && delay === "60";
        assert.equal(request.delay === 60, scheduled);
        assert.equal(request.onset, scheduled && onset === "10" ? 10 : undefined);
      }
    }
  }
});

// Run the actual page handlers and Playback with an in-memory server, DOM
// and renderer. No browser, real connections, model checkpoints or downloads.
class Element {
  children = [];
  classList = { toggle() {} };
  dataset = {};
  style = {};
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = nodes;
  }
  querySelector() {
    return new Element();
  }
  setAttribute() {}
  focus() {}
  click() {}
  scrollIntoView() {}
  get firstElementChild() {
    return (this.children[0] ??= new Element());
  }
  get firstChild() {
    return this.firstElementChild;
  }
}

let fixture = 0;
async function viewer(t, reverseAt = 101) {
  const html = readFileSync(new URL("../watch/static/live.html", import.meta.url), "utf8");
  const ui = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(([, id]) => [id, new Element()]));
  ui.speed.value = "1";
  ui.example.options = [...html.matchAll(/<option value="(timing\w*|latency|gpu|r(?:[789]|10|11)-[\w-]+)"/g)].map(
    ([, value]) => ({
      value,
    }),
  );
  const chart = new Proxy(
    {
      fillText(label, x) {
        if (label.endsWith("s")) ui.axis.set(label, x);
      },
      arc(x) {
        ui.dot = x;
      },
    },
    { get: (obj, key) => obj[key] ?? (() => {}) },
  );
  ui.axis = new Map();
  Object.assign(ui.rewardChart, { clientWidth: 329, clientHeight: 128, getContext: () => chart });
  const connected = Promise.withResolvers();
  const url = new URL("https://example.invalid/?body=cartpole&model=faster&reference=original&stop=1");
  url.searchParams.set("reverseAt", reverseAt);
  const stubs = {
    document: {
      getElementById: (id) => ui[id],
      createElement: () => new Element(),
      querySelectorAll: () => [],
      addEventListener() {},
    },
    location: url,
    window: {
      history: {
        replaceState(_state, _title, path) {
          url.search = new URL(path, url).search;
        },
      },
    },
    Option: class {
      constructor(label, value) {
        Object.assign(this, { label, value });
      }
    },
    ResizeObserver: class {
      observe() {}
    },
    requestAnimationFrame(fn) {
      ui.animate = fn;
    },
    WebSocket: class {
      readyState = 1;
      sent = [];
      constructor() {
        ui.socket = this;
        connected.resolve();
      }
      send(s) {
        this.sent.push(JSON.parse(s));
      }
      close() {}
    },
  };
  for (const [key, value] of Object.entries(stubs)) {
    const prev = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => (prev ? Object.defineProperty(globalThis, key, prev) : delete globalThis[key]));
  }
  t.mock.method(URL, "createObjectURL", (blob) => {
    ui.download = blob;
    return "blob:test";
  });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (specifier === "./live-3d.js")
        return {
          shortCircuit: true,
          url: "data:text/javascript,export class Stage { setup(){} display(){} render(){} setPose(){} rewind(){} }",
        };
      return next(specifier, context);
    },
  });
  t.after(() => hooks.deregister());
  await import(`../watch/static/live.js?fixture=${++fixture}`);
  await connected.promise;
  ui.receive = (packet) => ui.socket.onmessage({ data: JSON.stringify(packet) });
  ui.begin = (ready = {}) => {
    ui.receive(menu);
    const start = ui.socket.sent[0];
    const { ticks, steps } = menu.models[start.model];
    const referenceTicks = menu.models[start.reference]?.ticks ?? 5;
    const pose = { x: 0, angle: 0, pos: [0, 0], hand: [0, 0], puck: [0, 0], target: [0, 0], levels: [0.2, 0.3] };
    ui.receive({
      type: "ready",
      ticks,
      steps,
      referenceTicks,
      delay: start.delay ?? 0,
      onset: start.onset ?? 0,
      name: start.body,
      scene: pose,
      other: pose,
      parameters: 4058,
      motors: 1,
      sensors: 1,
      ...ready,
    });
    assert.equal(ui.notice.hidden, true, ui.warning.textContent);
    return start;
  };
  return ui;
}

function frame(n, ticks, count) {
  const poses = Array.from({ length: ticks }, () => ({ x: 0, angle: 0, pos: [0, 0], target: [0.5, 0.5] }));
  const common = { poses, crashes: 0, reward: 0.21, mean: 0.22 };
  const steps = 1000 / ticks;
  return {
    type: "step",
    number: n,
    step: ((n - 1) % steps) + 1,
    visit: Math.floor((n - 1) / steps),
    finished: false,
    model: { ...common, count, chosen: 0, action: [0], readings: [], scores: Array(count).fill(0.1) },
    reference: { ...common, started: [{ tickOffset: 0, action: [0.2] }] },
  };
}

test("both rates cover 20 seconds, reverse after 10, inspect two commands and export both clocks", async (t) => {
  const ui = await viewer(t);
  for (const ticks of [4, 5]) {
    const ms = ticks * 20,
      steps = 1000 / ticks,
      other = 9 - ticks;
    if (ticks === 5) {
      ui.model.value = "original";
      ui.reference.value = "faster";
      ui.model.onchange();
    }
    const start = ui.begin();
    assert.equal(start.model, ticks === 4 ? "faster" : "original");
    assert.equal(ui.model.children.find((g) => g.label === "Timing").children.length, 5);
    assert.equal(location.searchParams.get("reverseAt"), String(steps / 2 + 1));
    assert.equal(ui.progress.textContent, "0 / " + steps);
    assert.equal(ui.rewardWindow.textContent, "Reward per " + ms + " ms");
    assert.match(ui.guideProtocol.textContent, new RegExp("every " + other * 20 + " ms"));
    assert.deepEqual(
      [...ui.axis],
      [
        ["0s", 23],
        ["5s", 98],
        ["10s", 173],
        ["15s", 248],
        ["20s", 323],
      ],
    );
    ui.animate(0);
    for (let n = 1; n <= steps; n++) {
      const count = ticks === 4 ? (n % 2 ? 19 : 21) : 25;
      assert.deepEqual(ui.socket.sent.at(-1), { type: "step", reverse: n > steps / 2 });
      ui.receive(frame(n, ticks, count));
      ui.animate(n * ms);
      assert.equal(ui.plans.children.length, count);
    }
    assert.equal(ui.socket.sent.length, steps + 1);
    assert.equal(ui.status.textContent, "Paused");
    assert.equal(ui.elapsed.textContent, "00:20.00");
    assert.equal(ui.dot, 323);
    ui.cursor.value = "1";
    ui.cursor.oninput();
    assert.equal(ui.elapsed.textContent, ticks === 4 ? "00:00.08" : "00:00.10");
    ui.audit.onclick();
    const count = ticks === 4 ? 19 : 25;
    ui.receive({
      type: "inspection",
      number: 1,
      proposals: Array(count).fill([0]),
      outcomes: Array(count).fill([0, 0]),
    });
    assert.match(ui.auditSummary.textContent, new RegExp(2 * ms + " ms"));
    assert.equal(ui.auditFirst.textContent, "First " + ms + " ms");
    assert.equal(ui.auditNext.textContent, "Next " + ms + " ms");
    assert.equal(ui.auditRows.children.length, count);
    ui.save.onclick();
    const data = JSON.parse(await ui.download.text());
    assert.equal(data.ticksPerDecision, ticks);
    assert.equal(data.referenceTicksPerDecision, other);
    assert.equal(data.referenceLabel, menu.models[start.reference].label);
    assert.equal(data.referenceSteps, 1000 / other);
    assert.equal(data.frames.length, steps);
    assert.equal(data.frames[0].reference.started[0].action[0], 0.2);
  }
});

test("quick trials restart the pair and clear delay when disabled or leaving Timing", async (t) => {
  const ui = await viewer(t);
  ui.begin();
  assert.deepEqual(
    ui.example.options.map((o) => o.value).filter((value) => !/^r(?:[789]|10|11)-/.test(value)),
    ["gpu", "latency", "timing", "timingDelay"],
  );
  assert.equal(ui.example.options.find((item) => item.value === "gpu").disabled, true);
  assert.ok(ui.example.options.filter((item) => /^r(?:[789]|10|11)-/.test(item.value)).every((item) => item.disabled));
  ui.example.value = "timing";
  ui.example.onchange();
  assert.deepEqual(ui.begin(), {
    type: "start",
    body: "cartpole",
    model: "faster",
    reference: "original",
    method: "frozen",
    seed: 52000,
  });
  assert.equal(ui.pauseEnd.checked, true);
  ui.example.value = "timingDelay";
  ui.example.onchange();
  assert.equal(ui.begin().delay, 40);
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=timing&body=polar&delay=40");
  assert.equal(ui.delayBadge.hidden, false);
  assert.equal(ui.delay.checked, true);
  ui.delay.checked = false;
  ui.delay.onchange();
  assert.ok(!("delay" in ui.begin()));
  assert.ok(!location.searchParams.has("delay"));
  ui.delay.checked = true;
  ui.delay.onchange();
  assert.equal(ui.begin().delay, 40);
  ui.model.value = "immediate";
  ui.model.onchange();
  assert.ok(!("delay" in ui.begin()));
  assert.ok(!location.searchParams.has("delay"));
  assert.equal(ui.delayOption.hidden, true);
  assert.equal(ui.delayBadge.hidden, true);
});

test("a reversal at start survives an 80 ms trial and the export reflects server timing and delay", async (t) => {
  const ui = await viewer(t, 1);
  ui.begin({ delay: 40, referenceTicks: 4 });
  assert.deepEqual(ui.socket.sent.at(-1), { type: "step", reverse: true });
  assert.equal(location.searchParams.get("reverseAt"), "1");
  assert.equal(location.searchParams.get("delay"), "40");
  assert.match(ui.guideProtocol.textContent, /Both runs.*80 ms.*40 ms/);
  ui.animate(0);
  ui.receive(frame(1, 4, 19));
  ui.animate(80);
  ui.save.onclick();
  const data = JSON.parse(await ui.download.text());
  assert.equal(data.config.delay, 40);
  assert.equal(data.motorDelayMs, 40);
  assert.equal(data.referenceTicksPerDecision, 4);
  assert.equal(data.referenceSteps, 250);
});

async function delayedRover(t) {
  const ui = await viewer(t);
  ui.begin();
  ui.example.value = "latency";
  ui.example.onchange();
  assert.deepEqual(ui.begin(), {
    type: "start",
    body: "rover",
    model: "variable",
    reference: "original440",
    method: "frozen",
    seed: 54000,
    delay: 60,
    onset: 10,
  });
  assert.equal(ui.pauseEnd.checked, true);
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=latency&body=rover&delay=60&onset=10");
  assert.equal(ui.model.children.find((g) => g.label === "Motor delay").children.length, 5);
  assert.equal(ui.delayOption.hidden, true);
  assert.equal(ui.latencyOption.hidden, false);
  assert.equal(ui.motorDelay.value, "change");
  return ui;
}

test("delay starts after the 500th tick, replays at the right time and persists into round two", async (t) => {
  const ui = await delayedRover(t);
  assert.equal(ui.lateScores.hidden, false);
  assert.match(ui.delayBadge.textContent, /No added delay.*10 s/);
  assert.match(ui.guideProtocol.textContent, /without added delay.*10 seconds.*60 ms/);
  ui.animate(0);
  for (let n = 1; n <= 250; n++) {
    const next = frame(n, 4, n % 2 ? 19 : 21);
    next.model.late = n <= 125 ? null : n === 126 ? 0 : 0.125;
    next.reference.late = n <= 125 ? null : -0.084;
    ui.receive(next);
    if (n === 126) {
      ui.animate(10020);
      assert.equal(ui.delayBadge.textContent, "60 ms delay active");
      assert.equal(ui.modelLate.textContent, "—");
    }
    ui.animate(n * 80);
    if (n === 125) {
      assert.equal(ui.elapsed.textContent, "00:10.00");
      assert.equal(ui.delayBadge.dataset.state, "pending");
      assert.equal(ui.controlLate.textContent, "—");
    }
    if (n === 126) assert.equal(ui.modelLate.textContent, "+0.000");
  }
  assert.equal(ui.status.textContent, "Paused");
  assert.equal(ui.modelMean.textContent, "+0.220");
  assert.equal(ui.modelLate.textContent, "+0.125");
  assert.equal(ui.controlLate.textContent, "−0.084");
  assert.match(ui.lateHeading.textContent, /10–20 s/);
  ui.save.onclick();
  const data = JSON.parse(await ui.download.text());
  assert.equal(data.motorDelayMs, 60);
  assert.equal(data.motorDelayOnsetSeconds, 10);
  assert.equal(data.frames[124].model.late, null);
  assert.equal(data.frames[125].reference.late, -0.084);

  // The command inspector spans two decisions and can straddle the change.
  for (const n of [124, 125, 126]) {
    ui.cursor.value = String(n);
    ui.cursor.oninput();
    assert.equal(ui.delayBadge.dataset.state, n > 125 ? "active" : "pending");
    assert.equal(ui.modelLate.textContent, n > 125 ? "+0.000" : "—");
    ui.audit.onclick();
    const count = n % 2 ? 19 : 21;
    ui.receive({
      type: "inspection",
      number: n,
      proposals: Array(count).fill([0]),
      outcomes: Array(count).fill([0, 0]),
    });
    assert.equal(ui.auditCaption.textContent.includes("queued command"), n === 126);
    assert.equal(ui.auditCaption.textContent.includes("between these outcomes"), n === 125);
  }
  ui.latest.onclick();
  ui.step.onclick();
  ui.receive(frame(251, 4, 19));
  assert.equal(ui.elapsed.textContent, "00:20.08");
  assert.equal(ui.delayBadge.dataset.state, "active");
  assert.match(ui.lateHeading.textContent, /30–40 s/);
  assert.equal(ui.modelLate.textContent, "—");
});

test("changing the delay restarts both controllers with only supported study links", async (t) => {
  const ui = await delayedRover(t);
  for (const setting of ["60", "40", "0", "change"]) {
    ui.motorDelay.value = setting;
    ui.motorDelay.onchange();
    const trial = ui.begin();
    const delay = setting === "change" ? 60 : Number(setting);
    assert.equal(trial.delay, delay || undefined);
    assert.equal(trial.onset, setting === "change" ? 10 : undefined);
    assert.equal(ui.lateScores.hidden, setting !== "change");
    assert.equal(ui.delayBadge.hidden, !delay);
    assert.equal(location.searchParams.has("onset"), setting === "change");
    for (const [id, key] of [
      ["fast440", "fast"],
      ["constant", "constant"],
      ["joint440", "joint"],
      ["neutral", "neutral"],
    ]) {
      ui.reference.value = id;
      ui.reference.onchange();
      assert.equal(ui.begin().reference, id);
      const query = new URLSearchParams(ui.trialLink.href.split("?")[1]);
      const unsupported = (id === "joint440" && delay === 60) || (id === "neutral" && delay !== 0);
      assert.equal(query.get("against"), unsupported ? null : key);
      assert.equal(query.get("delay"), delay ? String(delay) : null);
      assert.equal(query.get("onset"), setting === "change" ? "10" : null);
    }
  }
  ui.model.value = "faster";
  ui.model.onchange();
  const start = ui.begin();
  assert.ok(!("delay" in start || "onset" in start));
  assert.equal(ui.latencyOption.hidden, true);
  assert.equal(ui.delayOption.hidden, false);
  assert.equal(ui.delay.checked, false);
  assert.equal(ui.lateScores.hidden, true);
});

test("adaptive history displays the measured mix, switches comparison and exports the calibration", async (t) => {
  const keys = ["adaptive", "selected", "candidate"];
  for (const id of keys) {
    menu.models[id] = {
      ...menu.models.variable,
      control: true,
      rewardHistory: id === "adaptive" ? "last16-check2" : null,
      frozen: ["neutral", ...keys.filter((k) => k !== id)],
    };
  }
  t.after(() => {
    for (const id of keys) delete menu.models[id];
  });
  const ui = await viewer(t);
  ui.begin();
  ui.example.value = "adaptive";
  ui.example.onchange();
  const trial = ui.begin();
  assert.equal(trial.model, "adaptive");
  assert.equal(trial.reference, "candidate");
  assert.equal(trial.seed, 66000);
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=adaptive&body=rover");
  ui.animate(0);
  for (let n = 1; n <= 12; ++n) {
    const next = frame(n, 4, n % 2 ? 19 : 21);
    next.model.longFraction = n <= 11 ? null : 0.875;
    ui.receive(next);
    ui.animate(n * 80);
    assert.equal(ui.rewardMix.hidden, false);
    assert.match(ui.rewardMix.textContent, n <= 11 ? /enough evidence/ : /12%.*8 outcomes.*88%.*16/);
  }
  ui.save.onclick();
  const saved = JSON.parse(await ui.download.text());
  assert.equal(saved.rewardHistory, "last16-check2");
  assert.equal(saved.frames.at(-1).model.longFraction, 0.875);
  ui.reference.value = "selected";
  ui.reference.onchange();
  assert.equal(ui.begin().reference, "selected");
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=adaptive&body=rover&against=selected");
  ui.motorDelay.value = "40";
  ui.motorDelay.onchange();
  assert.equal(ui.begin().delay, 40);
  assert.match(ui.trialLink.href, /delay=40&against=selected/);
  ui.motorDelay.value = "60";
  ui.motorDelay.onchange();
  ui.begin();
  assert.equal(ui.trialStudy.hidden, true);
});

test("Large 341 has a fixed-weight research trial and links only to matched comparisons", async (t) => {
  const keys = ["gpu", "adaptive", "candidate"];
  for (const id of keys) {
    menu.models[id] = {
      ...menu.models.variable,
      control: true,
      label: id === "gpu" ? "Large 341" : id,
      frozen: id === "gpu" ? ["adaptive", "candidate"] : ["neutral", "gpu"],
      slow: id === "gpu" ? [] : ["neutral"],
    };
  }
  t.after(() => {
    for (const id of keys) delete menu.models[id];
  });
  const ui = await viewer(t);
  ui.begin();
  assert.equal(ui.example.options.find((item) => item.value === "gpu").disabled, false);
  ui.example.value = "gpu";
  ui.example.onchange();
  const trial = ui.begin({ parameters: 277818 });
  assert.deepEqual(trial, {
    type: "start",
    body: "rover",
    model: "gpu",
    reference: "adaptive",
    method: "frozen",
    seed: 95000,
  });
  assert.equal(ui.learn.disabled, true);
  assert.equal(ui.modelTitle.textContent, "Large 341");
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=gpu&body=rover");
  ui.reference.value = "candidate";
  ui.reference.onchange();
  assert.equal(ui.begin().reference, "candidate");
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=gpu&body=rover&against=candidate");
  ui.motorDelay.value = "40";
  ui.motorDelay.onchange();
  ui.begin();
  assert.match(ui.trialLink.href, /delay=40&against=candidate/);
  ui.motorDelay.value = "60";
  ui.motorDelay.onchange();
  ui.begin();
  assert.equal(ui.trialStudy.hidden, true);
  ui.model.value = "adaptive";
  ui.reference.value = "gpu";
  ui.model.onchange();
  assert.equal(ui.begin().reference, "gpu");
  assert.equal(ui.learn.disabled, false);
  ui.learn.checked = true;
  ui.learn.onchange();
  assert.equal(ui.begin().reference, "neutral");
  ui.model.value = "gpu";
  ui.model.onchange();
  const reentered = ui.begin();
  assert.equal(reentered.method, "frozen");
  assert.equal(reentered.reference, "adaptive");
});

test("Research presets use real demo requests, paired research notes, and frozen controls", async (t) => {
  const cases = [
    ["r11-direct-select", "r10-rank", "rover", "live.md"],
    ["r11-refine-slope", "r10-rank", "arm", "live.md"],
    ["r11-hybrid-utility", "r10-rank", "quad", "live.md"],
    ["r11-solo", "r10-rank", "tracker", "live.md"],
    ["r11-hold-direct-select", "r11-direct-select", "polar", "live.md"],
    ["r11-hold-hybrid-utility", "r11-hybrid-utility", "polar", "live.md"],
    ["r11-release-direct-select", "r11-direct-select", "polar", "live.md"],
    ["r11-release-hybrid-utility", "r11-hybrid-utility", "polar", "live.md"],
    ["r10-original", "r10-prior", "arm", "live.md"],
    ["r10-prior", "r10-original", "tanks", "live.md"],
    ["r10-switch-value", "r10-original", "rover", "live.md"],
    ["r10-sequence-value", "r10-original", "tracker", "live.md"],
    ["r10-relative-regret", "r10-original", "cartpole", "live.md"],
    ["r10-sequence-margin", "r10-original", "polar", "live.md"],
    ["r10-relative-direction", "r10-original", "arm", "live.md"],
    ["r10-switch-win", "r10-original", "rover", "live.md"],
    ["r10-rank", "r10-noisy", "cartpole", "live.md"],
    ["r10-noisy", "r10-rank", "rover", "live.md"],
    ["r9-980-fit-cross", "r9-980-original", "arm", "live.md"],
    ["r9-980-original", "r9-980-fit-cross", "tanks", "live.md"],
    ["r9-960-fit-select", "r9-960-fit-uniform", "arm", "live.md"],
    ["r9-matched", "r9-original", "rover", "live.md"],
    ["r9-ridge-window", "r9-original", "tracker", "live.md"],
    ["r9-cross", "r9-local", "rover", "live.md"],
    ["r9-matched-cross", "r9-matched-local", "polar", "live.md"],
    ["r8-pairs", "r8-zero", "rover", "live.md"],
    ["r8-soft", "r8-zero", "tracker", "live.md"],
    ["r8-regret", "r8-zero", "cartpole", "live.md"],
    ["r8-effects", "r8-zero", "polar", "live.md"],
    ["r8-zero", "r8-original", "quad", "live.md"],
    ["r8-original", "r8-zero", "raw_drone", "live.md"],
    ["r8-physics", "r8-world", "rover", "stages.md"],
    ["r8-world", "r8-physics", "tracker", "stages.md"],
    ["r8-restart", "r8-physics", "cartpole", "stages.md"],
    ["r7-wide", "r7-wide-base", "polar", "width.md"],
    ["r7-practice", "r7-large-attention", "rover", "volume.md"],
    ["r7-direction", "r7-attention", "tracker", "physics.md"],
    ["r7-signed", "adaptive", "cartpole", "scale.md"],
    ["r7-transformer", "selected", "rover", "memory.md"],
    ["r7-history32", "r7-history8", "arm", "horizon-results.md"],
    ["r7-goals", "r7-signed", "tracker", "twins.md"],
  ];
  const ids = [...new Set([...cases.flatMap(([k, r]) => [k, r]), "candidate", "gpu"])];
  for (const id of ids) {
    const research = /^r(?:[789]|10|11)-/.test(id);
    const [, preferred, , report] = cases.find(([key]) => key === id) ?? [id, "adaptive", "", "scale.md"];
    menu.models[id] = {
      ...menu.models.variable,
      research,
      control: true,
      label: id + " label",
      info: id + " description",
      group: id.startsWith("r8-") ? "Round 8 · Training on alternatives" : "Round 7 · Training changes",
      study: research ? "round-" + id.slice(1, id.indexOf("-")) : "round-6",
      report,
      parameters: id === "r7-wide" ? 1075130 : 4073,
      bodies: ["arm", "cartpole", "tracker", "rover", "polar", "quad", "raw_drone", "tanks"],
      slow: research || id === "gpu" ? [] : ["neutral"],
      frozen: research
        ? [preferred, ...ids.filter((k) => k !== id && k !== preferred)]
        : ["neutral", ...ids.filter((k) => k !== id)],
    };
  }
  t.after(() => {
    for (const id of ids) delete menu.models[id];
  });
  const ui = await viewer(t);
  ui.begin();
  const options = ui.example.options.filter((o) => /^r(?:[789]|10|11)-/.test(o.value));
  assert.deepEqual(
    options.map((o) => o.value),
    cases.map(([id]) => id),
  );
  assert.ok(options.every((o) => !o.disabled));
  for (const [model, reference, body, report] of cases) {
    ui.example.value = model;
    ui.example.onchange();
    const trial = ui.begin({ parameters: menu.models[model].parameters });
    assert.deepEqual(trial, {
      type: "start",
      model,
      reference,
      body,
      seed: /^r11-(hold|release)-/.test(model)
        ? 230000
        : model.startsWith("r11-")
          ? 210000
          : model.startsWith("r10-")
            ? ["r10-rank", "r10-noisy"].includes(model)
              ? 180000
              : 170000
            : model.startsWith("r9-980-")
              ? 156000
              : model.startsWith("r9-960-")
                ? 152000
                : model.startsWith("r9-")
                  ? 140000
                  : report === "stages.md"
                    ? 110000
                    : 44004,
      method: "frozen",
      ...([
        "r7-wide",
        "r7-direction",
        "r8-world",
        "r8-soft",
        "r8-effects",
        "r8-original",
        "r9-ridge-window",
        "r9-matched-cross",
        "r11-refine-slope",
        "r11-solo",
        "r11-hold-direct-select",
        "r11-hold-hybrid-utility",
        "r11-release-direct-select",
        "r11-release-hybrid-utility",
        "r10-sequence-value",
        "r10-relative-direction",
        "r10-switch-win",
        "r10-noisy",
      ].includes(model)
        ? { delay: 40 }
        : {}),
    });
    assert.equal(ui.learn.checked, false);
    assert.equal(ui.learn.disabled, true);
    assert.equal(ui.pauseEnd.checked, true);
    assert.equal(location.searchParams.get("stop"), "1");
    assert.equal(ui.modelLabel.textContent, model + " label");
    assert.equal(ui.modelKey.textContent, model + " label");
    assert.equal(ui.referenceLabel.textContent, reference + " label");
    assert.equal(ui.memoryNote.textContent, model + " description");
    assert.equal(ui.reference.children[0].children[0].value, reference);
    assert.equal(ui.trialStudy.hidden, false);
    assert.match(ui.trialFinding.textContent, /live run only/);
    assert.equal(ui.trialLink.href, "dashboard.html#notes?file=" + menu.models[model].study + "/" + report);
    assert.ok(ui.setupInfo.textContent.includes(menu.models[model].parameters.toLocaleString("en-US")));
  }
  // Manually selecting a different research model uses its preferred baseline.
  ui.model.value = "r7-wide";
  ui.model.onchange();
  assert.equal(ui.begin().reference, "r7-wide-base");
  ui.reference.value = "gpu";
  ui.reference.onchange();
  assert.equal(ui.begin().reference, "gpu");
  assert.equal(ui.trialLink.href, "dashboard.html#notes?file=round-7/width.md");
  // A research ghost still needs the training report, even under a timing change.
  ui.model.value = "adaptive";
  ui.reference.value = "r7-wide";
  ui.model.onchange();
  assert.equal(ui.begin().reference, "r7-wide");
  assert.equal(ui.learn.disabled, true);
  assert.match(ui.comparisonInfo.textContent, /1,075,130 fixed weights/);
  ui.motorDelay.value = "change";
  ui.motorDelay.onchange();
  assert.equal(ui.begin().onset, 10);
  assert.equal(ui.trialLink.href, "dashboard.html#notes?file=round-7/width.md");
  ui.example.value = "adaptive";
  ui.example.onchange();
  ui.begin();
  assert.equal(ui.learn.disabled, false);
  assert.equal(ui.modelLabel.textContent, "Model");
  assert.equal(ui.trialLink.href, "dashboard.html#overview?set=adaptive&body=rover");
});

test("the inspector distinguishes centered ranks, two-step means and legacy sums", async (t) => {
  const ui = await viewer(t);
  ui.begin({ steps: 3 });
  ui.animate(0);
  const variants = [
    { scoreKind: "rank", correctionFraction: 0.125, rankAdjustment: 0.02, longFraction: 0.75 },
    { scoreKind: "mean", correctionFraction: 0.625, longFraction: 0.75 },
    {},
  ];
  for (const [i, details] of variants.entries()) {
    const next = frame(i + 1, 4, i === 1 ? 21 : 19);
    Object.assign(next.model, { prediction: -0.75 }, details);
    ui.receive(next);
    ui.animate((i + 1) * 80);
  }
  assert.equal(ui.status.textContent, "Paused");
  for (const [i, details] of variants.entries()) {
    ui.cursor.value = String(i + 1);
    ui.cursor.oninput();
    const relative = details.scoreKind === "rank";
    assert.equal(ui.predictionLabel.textContent, relative ? "Base forecast" : "Predicted reward");
    assert.equal(ui.prediction.textContent, "−0.750");
    assert.match(ui.plans.children[0].title, [/rank score$/, /mean predicted reward$/, /total predicted reward$/][i]);
    assert.match(ui.planNote.textContent, [/relative to the other options/, /highest mean/, /highest total/][i]);
    assert.equal(ui.rewardMix.hidden, i === 2);
    if (i < 2) assert.match(ui.rewardMix.textContent, relative ? /12.50%.*adjustment \+0.02000/ : /62.50%/);
    ui.audit.onclick();
    const count = i === 1 ? 21 : 19;
    ui.receive({
      type: "inspection",
      number: i + 1,
      proposals: Array(count).fill([0]),
      outcomes: Array(count).fill([0, 0]),
    });
    assert.equal(ui.auditPrediction.textContent, relative ? "Rank score" : "Predicted mean");
    assert.equal(ui.auditRows.children[0].children[2].textContent, i === 2 ? "+0.0500" : "+0.1000");
  }
  ui.save.onclick();
  const saved = JSON.parse(await ui.download.text());
  assert.equal(saved.frames[0].model.scoreKind, "rank");
  assert.equal(saved.frames[0].model.rankAdjustment, 0.02);
  assert.equal(saved.frames[1].model.correctionFraction, 0.625);
});

test("the viewer identifies zero, probe and learned commands while scrubbing generated menus", async (t) => {
  const ui = await viewer(t);
  ui.begin({ steps: 2 });
  ui.animate(0);
  for (const [i, source] of ["Hybrid", "Direct"].entries()) {
    const next = frame(i + 1, 4, 19);
    Object.assign(next.model, { scoreKind: "rank", chosen: 10, proposalSource: source, retained: i ? 1 : 9 });
    ui.receive(next);
    ui.animate((i + 1) * 80);
  }
  for (const [i, source] of ["Hybrid", "Direct"].entries()) {
    ui.cursor.value = String(i + 1);
    ui.cursor.oninput();
    assert.match(ui.selection.textContent, new RegExp("Choice 11 of 19 · " + source));
    assert.match(ui.plans.children[0].title, /Zero/);
    assert.match(ui.plans.children[1].title, i ? /Direct/ : /Probe/);
    assert.match(ui.plans.children[9].title, new RegExp(source));
    assert.match(ui.planNote.textContent, i ? /remaining 18 bars/ : /remaining 10 bars/);
    ui.audit.onclick();
    ui.receive({ type: "inspection", number: i + 1, proposals: Array(19).fill([0]), outcomes: Array(19).fill([0, 0]) });
    assert.equal(ui.auditRows.children[10].children[0].textContent, "11 · " + source + " · chosen");
  }
  ui.save.onclick();
  const saved = JSON.parse(await ui.download.text());
  assert.equal(saved.frames[0].model.proposalSource, "Hybrid");
  assert.equal(saved.frames[1].model.retained, 1);
});
