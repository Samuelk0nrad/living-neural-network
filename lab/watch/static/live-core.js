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

export function specification(menu, params) {
  function pick(name, options, fallback) {
    const value = params.get(name);
    return options.includes(value) ? value : fallback;
  }
  const available = Object.keys(menu.models);
  if (!available.length) throw Error("No saved models are installed.");
  const model = pick("model", available, available.includes("centered") ? "centered" : available[0]);
  const config = menu.models[model];
  const body = pick("body", config.bodies, "arm");
  const method = pick("method", ["frozen", "slow"], "frozen");
  const reference = pick("reference", config[method], "neutral");
  const value = params.get("seed");
  const seed = value && /^\d+$/.test(value) && Number(value) <= 2147483647 ? Number(value) : 27100;
  return { body, model, method, reference, seed };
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
    case "cartpole":
      return [p.x, 0, 1.25];
    case "raw_drone":
      return [p.target[0], 0, p.target[1]];
    case "quad":
      return p.target;
    default:
      return [...p.target, position(name, p)[2]];
  }
}

export function distance(name, p) {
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
