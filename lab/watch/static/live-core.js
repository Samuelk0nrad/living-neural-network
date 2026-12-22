// The simulator supplies every pose. The browser only paces their display.
export const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
export const signed = (x, digits = 2) => (x == null ? "—" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(digits));
export const clock = (seconds) => {
  const centis = Math.round(seconds * 100);
  return (
    [Math.floor(centis / 6000), Math.floor(centis / 100) % 60].map((n) => String(n).padStart(2, "0")).join(":") +
    "." +
    String(centis % 100).padStart(2, "0")
  );
};

// A restart can carry settings from another study. Keep only the delay
// combinations supported by this model, and send numbers on the wire.
export function setMotorDelay(trial, model, delay, onset) {
  delete trial.delay;
  delete trial.onset;
  if (model.timing && String(delay) === "40") trial.delay = 40;
  if (model.latency && String(delay) === "60") {
    trial.delay = 60;
    if (String(onset) === "10") trial.onset = 10;
  }
}

// Saved weights drive new visits. Study demos use their first evaluation
// seed. Development comparisons default to start 44004.
export const researchTrials = {
  "r10-original": { body: "arm", reference: "r10-prior", seed: 170000 },
  "r10-prior": { body: "tanks", reference: "r10-original", seed: 170000 },
  "r10-switch-value": { body: "rover", reference: "r10-original", seed: 170000 },
  "r10-sequence-value": { body: "tracker", reference: "r10-original", seed: 170000, delay: 40 },
  "r10-relative-regret": { body: "cartpole", reference: "r10-original", seed: 170000 },
  "r10-sequence-margin": { body: "polar", reference: "r10-original", seed: 170000 },
  "r10-relative-direction": { body: "arm", reference: "r10-original", seed: 170000, delay: 40 },
  "r10-switch-win": { body: "rover", reference: "r10-original", seed: 170000, delay: 40 },
  "r10-rank": { body: "cartpole", reference: "r10-noisy", seed: 180000 },
  "r10-noisy": { body: "rover", reference: "r10-rank", seed: 180000, delay: 40 },
  "r9-980-fit-cross": { body: "arm", reference: "r9-980-original", seed: 156000 },
  "r9-980-original": { body: "tanks", reference: "r9-980-fit-cross", seed: 156000 },
  "r9-960-fit-select": { body: "arm", reference: "r9-960-fit-uniform", seed: 152000 },
  "r9-matched": { body: "rover", reference: "r9-original", seed: 140000 },
  "r9-ridge-window": { body: "tracker", reference: "r9-original", seed: 140000, delay: 40 },
  "r9-cross": { body: "rover", reference: "r9-local", seed: 140000 },
  "r9-matched-cross": { body: "polar", reference: "r9-matched-local", seed: 140000, delay: 40 },
  "r8-pairs": { body: "rover", reference: "r8-zero" },
  "r8-soft": { body: "tracker", reference: "r8-zero", delay: 40 },
  "r8-regret": { body: "cartpole", reference: "r8-zero" },
  "r8-effects": { body: "polar", reference: "r8-zero", delay: 40 },
  "r8-zero": { body: "quad", reference: "r8-original" },
  "r8-original": { body: "raw_drone", reference: "r8-zero", delay: 40 },
  "r8-physics": { body: "rover", reference: "r8-world", seed: 110000 },
  "r8-world": { body: "tracker", reference: "r8-physics", seed: 110000, delay: 40 },
  "r8-restart": { body: "cartpole", reference: "r8-physics", seed: 110000 },
  "r7-wide": { body: "polar", reference: "r7-wide-base", delay: 40 },
  "r7-practice": { body: "rover", reference: "r7-large-attention" },
  "r7-direction": { body: "tracker", reference: "r7-attention", delay: 40 },
  "r7-signed": { body: "cartpole", reference: "adaptive" },
  "r7-transformer": { body: "rover", reference: "selected" },
  "r7-history32": { body: "arm", reference: "r7-history8" },
  "r7-goals": { body: "tracker", reference: "r7-signed" },
};

export function researchDemo(menu, trial) {
  // A research file can also drive the ghost in a standard trial. Link to
  // its training report before looking for a published fixed-file comparison.
  const model = [trial.model, trial.reference].map((id) => menu.models[id]).find((m) => m?.research);
  if (!model) return null;
  const report = /^[a-z0-9-]+\.md$/.test(model.report) ? model.report : "README.md";
  const study = ["round-8", "round-9", "round-10"].includes(model.study) ? model.study : "round-7";
  const weights = model.parameters?.toLocaleString("en-US");
  const heavy =
    trial.body === "quad" && [trial.model, trial.reference].every((id) => menu.models[id]?.parameters >= 1_000_000);
  return {
    href: `dashboard.html#notes?file=${study}/${report}`,
    text:
      `${model.label}${weights ? " · " + weights + " fixed weights" : ""}. Scores show this live run only. The study compares multiple training runs.` +
      (heavy ? " This pair can play slower than real time. Each step still advances 80 ms in the simulator." : ""),
  };
}

const mainModels = ["candidate", "adaptive", "gpu", "selected"];

function modelGroup(key, model) {
  if (!model) return "Controls";
  if (mainModels.includes(key)) return "Main models";
  if (model.research) return model.group || "Research demos";
  if (model.effects) return "Motion differences";
  if (model.control) return "Command sizes";
  if (model.latency) return "Motor delay";
  if (model.timing) return "Timing";
  if (model.practice) return "Extra practice";
  if (["immediate", "scheduled"].includes(key)) return "Planning";
  return model.study === "round-6" ? "Training" : "Earlier models";
}

export function modelGroups(menu, keys, preferred) {
  // Keep the backend's order within each study and preserve the original
  // option lists. Only the displayed order changes.
  function priority(key) {
    if (key === preferred) return -2;
    if (!menu.models[key]) return -1;
    const main = mainModels.indexOf(key);
    if (main !== -1) return main;
    return mainModels.length + (menu.models[key].research ? 0 : 1);
  }
  const groups = new Map();
  for (const key of [...keys].sort((a, b) => priority(a) - priority(b))) {
    const label = key === preferred ? "Suggested comparison" : modelGroup(key, menu.models[key]);
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(key);
  }
  return groups;
}

export function specification(menu, params) {
  function pick(name, options, fallback) {
    const value = params.get(name);
    return options.includes(value) ? value : fallback;
  }
  const available = Object.keys(menu.models);
  if (!available.length) throw Error("No saved models are installed.");
  const fallback = available.includes("centered") ? "centered" : available[0];
  const model = pick("model", available, available.includes(menu.defaultModel) ? menu.defaultModel : fallback);
  const config = menu.models[model];
  const body = pick("body", config.bodies, config.bodies.includes("arm") ? "arm" : config.bodies[0]);
  // A fixed research file may have only named comparisons and no update mode.
  const other = params.get("reference");
  const fixed = config.research || (config.frozen.includes(other) && menu.models[other]?.research);
  const method = !fixed && config.slow?.length && params.get("method") === "slow" ? "slow" : "frozen";
  const reference = pick("reference", config[method], config[method][0]);
  const value = params.get("seed");
  const seed =
    value && /^\d+$/.test(value) && Number(value) <= 2147483647 ? Number(value) : (menu.defaultSeed ?? 27100);
  const trial = { body, model, method, reference, seed };
  setMotorDelay(trial, config, params.get("delay"), params.get("onset"));
  return trial;
}

// Treat equal futures during a reset as uninformative, not a successful choice.
export function compareOutcomes(values, chosen) {
  const best = Math.max(...values);
  const gap = best - values[chosen];
  const winners = values.map((v) => best - v <= 1e-12);
  const count = winners.filter(Boolean).length;
  let message;
  if (count === values.length)
    message = `All ${count} commands earned the same reward. This decision cannot distinguish the alternatives.`;
  else if (winners[chosen])
    message =
      count === 1
        ? "The model chose the highest-reward command."
        : `The model chose one of ${count} commands tied for the best outcome.`;
  else {
    const difference = gap < 0.0005 ? "less than 0.001" : gap.toFixed(3);
    message = `Command ${winners.indexOf(true) + 1} earned ${difference} more reward than the model’s choice.`;
  }
  return { best, winners, message };
}

export function physical(name) {
  if (name === "delayed_arm") return "arm";
  if (name === "delayed_rover") return "rover";
  return name;
}

// The tray pivots above a fixed support. The simulator reports local XY and
// applies roll about local X, then pitch about Y. Both signs matter for gravity.
export const trayHeight = (edge) => 0.9 * edge;
export function trayPoint(p, [x, y], z = 0) {
  const [pitch, roll] = p.angles;
  const lifted = y * Math.sin(roll) + z * Math.cos(roll);
  return [
    x * Math.cos(pitch) + lifted * Math.sin(pitch),
    y * Math.cos(roll) - z * Math.sin(roll),
    trayHeight(p.edge) - x * Math.sin(pitch) + lifted * Math.cos(pitch),
  ];
}

export function trayDescription(p, other) {
  const xy = (pt) => pt.map((x) => x.toFixed(2)).join(", ");
  const [pitch, roll] = p.angles.map((radians) => Math.round((radians * 180) / Math.PI));
  const reference = other ? ` Comparison ball at (${xy(other.ball)}).` : "";
  return (
    `Tray coordinates in metres. Ball at (${xy(p.ball)}), target at (${xy(p.target)}).` +
    ` Pitch ${pitch}°, roll ${roll}°.${reference}`
  );
}

// A load can pass beyond a rail stop or swing above its trolley. Reserve the
// full envelope once per scene so neither run causes camera motion in Auto.
export function craneFrame(p, q) {
  const width = Math.max(p.limit + p.length, q.limit + q.length);
  const top = Math.max(p.pivot[2] + p.length, q.pivot[2] + q.length);
  return { halfWidth: width + 0.15, halfHeight: top / 2 + 0.12, center: top / 2 };
}

export function craneDescription(p, other) {
  const xz = ([x, , z]) => `(${x.toFixed(2)}, ${z.toFixed(2)})`;
  const pose = (v) =>
    `trolley at ${v.pivot[0].toFixed(2)}, load at ${xz(v.load)}, swing ${Math.round((v.angle * 180) / Math.PI)}° from down.`;
  return (
    `Horizontal position and height in metres. Model ${pose(p)} Target at ${xz(p.target)}.` +
    (other ? ` Comparison ${pose(other)}` : "")
  );
}

export function wheelDescription(p, other) {
  const pose = (v) => {
    const tilt = (Math.atan2(Math.sin(v.angle), Math.cos(v.angle)) * 180) / Math.PI;
    const direction =
      Math.abs(tilt) < 0.05 ? "upright" : `${Math.abs(tilt).toFixed(1)}° ${tilt > 0 ? "right" : "left"} of upright`;
    return `hub at (${v.hub[0].toFixed(2)}, ${v.hub[2].toFixed(2)}) m, arm ${direction}, wheel speed ${v.wheelSpeed.toFixed(1)} rad/s.`;
  };
  return `Hold the arm upright. Model ${pose(p)}` + (other ? ` Comparison ${pose(other)}` : "");
}

export const tankBase = 0.18;
export const tankX = (i) => (i ? 0.39 : -0.39);
export const tankRadius = (area) => Math.sqrt(area / Math.PI);
export function tankDescription(p, other) {
  const pair = (items) => items.map((v) => v.toFixed(3)).join(" and ");
  const flow = p.flow
    ? `${Math.abs(p.flow * 1000).toFixed(2)} litres per second to the ${p.flow > 0 ? "right" : "left"}`
    : "no flow";
  return (
    `Water levels in metres, left then right. Model ${pair(p.levels)}. Targets ${pair(p.target)}. Connecting pipe, ${flow}.` +
    (other ? ` Comparison ${pair(other.levels)}.` : "")
  );
}

// Coordinates stay in the simulator's right-handed frame, with Z up.
// Planar bodies get a constant display height or move in the XZ plane.
export function position(name, p) {
  switch (physical(name)) {
    case "polar":
    case "arm":
      return [...p.hand, 0.235];
    case "rover":
      return [...p.pos, 0.135];
    case "tracker":
      return [...p.puck, 0.09];
    case "tray":
      return trayPoint(p, p.ball, p.radius);
    case "wheel":
      return p.hub;
    case "crane":
      return p.load;
    case "tanks":
      return [...p.levels, 0];
    case "cartpole":
      return [p.x + Math.sin(p.angle), 0, 0.25 + Math.cos(p.angle)];
    case "raw_drone":
      return [p.pos[0], 0, p.pos[1]];
    default:
      return p.pos;
  }
}

export function target(name, p) {
  switch (physical(name)) {
    case "tray":
      // The target is where the sphere's center belongs, one radius above the mark.
      return trayPoint(p, p.target, p.radius);
    case "cartpole":
      return [p.x, 0, 1.25];
    case "raw_drone":
      return [p.target[0], 0, p.target[1]];
    case "wheel":
    case "crane":
    case "quad":
      return p.target;
    default:
      return [...p.target, position(name, p)[2]];
  }
}

export function distance(name, p) {
  if (name === "wheel") return (Math.abs(Math.atan2(Math.sin(p.angle), Math.cos(p.angle))) * 180) / Math.PI;
  if (name === "cartpole") return (Math.abs(p.angle) * 180) / Math.PI;
  const goal = target(name, p);
  return Math.hypot(...position(name, p).map((v, i) => v - goal[i]));
}

// Exactly one pending command per tab. Pausing lands at the end of the command
// already requested. No backlog builds in a throttled or hidden browser tab.
export class Playback {
  constructor(menu, callbacks) {
    this.menu = menu;
    this.callbacks = callbacks;
    this.playing = this.waiting = this.finished = false;
    this.visible = true;
    this.speed = 1;
    this.budget = 0;
    this.reverse = false;
    this.reverseAt = null;
    this.completed = 0;
    this.pauseAtEnd = false;
    this.frame = null;
    this.last = null;
  }

  request() {
    if (this.waiting || this.frame || this.finished || !this.visible) return;
    if (this.reverseAt === this.completed + 1) {
      this.reverse = true;
      this.callbacks.intervention?.();
    }
    this.waiting = true;
    this.callbacks.send({ type: "step", reverse: this.reverse });
  }

  play(enabled) {
    this.playing = Boolean(enabled) && !this.finished;
    this.last = null;
    if (this.playing) this.request();
    else this.drain();
  }

  visibility(visible) {
    this.visible = visible;
    this.last = null;
    if (!visible) this.drain();
    else if (this.playing) this.request();
  }

  receive(frame) {
    this.waiting = false;
    this.frame = frame;
    this.index = 0;
    if (frame.transition) this.callbacks.scene(frame.transition);
    if (!this.playing || !this.visible) this.drain();
  }

  drain() {
    this.budget = 0;
    while (this.frame) this.tick();
  }

  tick() {
    const f = this.frame;
    const i = this.index++;
    this.callbacks.pose(f.model.poses[i], f.reference.poses[i], (f.number - 1) * this.menu.ticks + i + 1);
    if (this.index === this.menu.ticks) {
      this.frame = null;
      this.finished = f.finished;
      this.completed = f.number;
      if (this.finished || (this.pauseAtEnd && f.step === this.menu.steps)) this.playing = false;
      this.callbacks.result(f);
    }
  }

  animate(now) {
    if (!this.playing || !this.visible) return;
    const { tickMs, ticks } = this.menu;
    const elapsed = this.last === null ? 0 : Math.max(0, now - this.last);
    this.last = now;
    this.budget = Math.min(tickMs * ticks, this.budget + this.speed * elapsed);
    while (this.frame && this.budget >= tickMs) {
      this.budget -= tickMs;
      this.tick();
    }
    if (this.playing) this.request();
  }
}
