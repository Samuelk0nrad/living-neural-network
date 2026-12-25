// A failed WebGL context must not end the experiment. Project the same ticks
// from above (or from the side for bodies that move in a vertical plane).
import {
  craneDescription,
  craneFrame,
  hiddenDescription,
  physical,
  position,
  tankBase,
  tankDescription,
  tankRadius,
  tankX,
  target,
  trayDescription,
  trayHeight,
  trayPoint,
  wheelDescription,
} from "./live-core.js";

function obstacles(ctx, scene) {
  ctx.fillStyle = "#a8d1e768";
  for (const [x, y, , xx, yy] of scene.boxes) ctx.fillRect(x, y, xx - x, yy - y);
  for (const [x, y, r] of scene.cylinders) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
}

// The chase camera can leave the destination outside the frame. The inset
// shows the whole room in XY, using exactly the same geometry as the 3D view.
export function roomMap(canvas, scene, p, q) {
  const ctx = canvas.getContext("2d");
  const [x, y, , right, top] = scene.room;
  const w = right - x,
    h = top - y;
  const scale = (canvas.width - 16) / Math.max(w, h);
  ctx.resetTransform();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.scale(scale, -scale);
  ctx.translate(-(x + right) / 2, -(y + top) / 2);
  ctx.lineWidth = 0.075;
  ctx.strokeStyle = "#b6d1de85";
  ctx.strokeRect(x, y, w, h);
  obstacles(ctx, scene);
  const marker = ([a, b], radius, color, ring = false) => {
    ctx.beginPath();
    ctx.arc(a, b, radius, 0, Math.PI * 2);
    ctx.lineWidth = 0.13;
    ctx.fillStyle = ring ? "#102331" : color;
    ctx.strokeStyle = ring ? color : "#102331";
    ctx.fill();
    ctx.stroke();
  };
  if (q) {
    if (q.target.some((v, i) => v !== p.target[i])) marker(q.target, 0.42, "#bdc9ef", true);
    marker(q.pos, 0.31, "#bdc9ef");
  }
  marker(p.target, 0.44, "#ffab5d", true);
  marker(p.pos, 0.34, "#57ecc5");
}

// An oblique orthographic view makes the sign of each tilt visible. Project
// the board axes together but keep the silhouettes of the spheres circular.
function tray(ctx, view, unit, dot, segment) {
  const [p, q] = view.last;
  const project = ([x, y, z]) => [x, 0.8 * y + 0.6 * (z - trayHeight(p.edge))];
  const base = project([0, 0, 0]);
  segment([base, [0, 0]], "#567785", 0.22);
  segment(
    [
      [-0.3, base[1]],
      [0.3, base[1]],
    ],
    "#87a2af",
    0.09,
  );
  for (const i of view.ghost ? [0, 1] : [0]) {
    const pose = view.last[i],
      { edge, radius, target, ball } = pose;
    const color = i ? "#c0ccff" : "#57ecc5";
    ctx.save();
    ctx.transform(...project(trayPoint(pose, [1, 0])), ...project(trayPoint(pose, [0, 1])), 0, 0);
    if (!i) {
      ctx.fillStyle = "#244654";
      ctx.fillRect(-edge, -edge, 2 * edge, 2 * edge);
      for (let j = -4; j <= 4; j++) {
        const n = (j * edge) / 5;
        segment(
          [
            [n, -edge],
            [n, edge],
          ],
          "#98c8de42",
          unit,
        );
        segment(
          [
            [-edge, n],
            [edge, n],
          ],
          "#98c8de42",
          unit,
        );
      }
    } else {
      ctx.globalAlpha = 0.65;
      ctx.setLineDash([6 * unit, 4 * unit]);
    }
    ctx.strokeStyle = i ? color : "#dcebef";
    ctx.lineWidth = i ? 2 * unit : 0.035;
    ctx.strokeRect(-edge, -edge, 2 * edge, 2 * edge);
    ctx.setLineDash([]);
    if (view.trail) segment(view.history[i], color, 1.8 * unit);
    if (!i) {
      ctx.setLineDash([4 * unit, 4 * unit]);
      segment([ball, target], "#ffcb81bd", 1.5 * unit);
      ctx.setLineDash([]);
      dot(target, 0.35 * radius, "#ffb365");
    }
    ctx.beginPath();
    ctx.arc(...target, 1.45 * radius, 0, 2 * Math.PI);
    ctx.lineWidth = (i ? 1 : 3) * unit;
    ctx.strokeStyle = i ? color : "#ffb365";
    ctx.stroke();
    ctx.restore();
  }
  if (view.ghost) {
    const at = project(position("tray", q));
    dot(at, q.radius, "#bac8ff8a");
    ctx.beginPath();
    ctx.arc(...at, q.radius, 0, 2 * Math.PI);
    ctx.lineWidth = 1.5 * unit;
    ctx.strokeStyle = "#ced7ff";
    ctx.stroke();
  }
  const at = project(position("tray", p));
  dot(at, p.radius + 1.5 * unit, "#102331");
  dot(at, p.radius, "#55e4bf");
  dot([at[0] - 0.28 * p.radius, at[1] + 0.34 * p.radius], p.radius * 0.25, "#edfffa");
}

function crane(ctx, view, xy, unit, dot, segment) {
  const [p, q] = view.last;
  const rail = p.pivot[2] + 0.095;
  const end = p.limit + 0.19;
  const bar = (x, height, width, thickness, color) =>
    segment(
      [
        [x - width / 2, height],
        [x + width / 2, height],
      ],
      color,
      thickness,
    );
  for (const sign of [-1, 1]) {
    const x = sign * end;
    bar(x, 0.037, 0.18, 0.069, "#809eaf");
    segment(
      [
        [x, 0.07],
        [x, rail],
      ],
      "#597885",
      0.073,
    );
    segment(
      [
        [x, rail - 0.32],
        [x - sign * 0.27, rail - 0.04],
      ],
      "#597885",
      0.033,
    );
  }
  bar(0, rail, 2 * end, 0.14, "#324d5c");
  bar(0, rail - 0.05, 2 * end, 0.024, "#b6cfd8");
  for (let i = -10; i <= 10; i++) {
    const x = (p.limit * i) / 10;
    const stop = Math.abs(i) === 10;
    const bottom = stop ? -0.056 : i % 5 ? 0.024 : 0;
    segment(
      [
        [x, rail + 0.05],
        [x, rail + bottom],
      ],
      stop ? "#ffb365" : "#b6cfd8",
      (stop ? 2 : 1) * unit,
    );
  }
  ctx.setLineDash([4 * unit, 4 * unit]);
  segment([xy(p.load), xy(p.target)], "#ffcb81bd", 1.5 * unit);
  ctx.setLineDash([]);
  for (const i of view.ghost ? [1, 0] : [0]) {
    const pose = view.last[i],
      pivot = xy(pose.pivot),
      load = xy(pose.load);
    const ink = i ? "#bdcaff" : "#55e4bf",
      white = i ? "#bccbff" : "#e4f6fb";
    ctx.save();
    ctx.globalAlpha = i ? 0.6 : 1;
    if (view.trail) segment(view.history[i].map(xy), ink, 1.5 * unit);
    if (i) ctx.setLineDash([6 * unit, 3 * unit]);
    segment([pivot, load], white, Math.max(2 * unit, 0.03));
    ctx.setLineDash([]);
    bar(pivot[0], rail, 0.15, 0.137, white);
    bar(pivot[0], pivot[1] + 0.038, 0.12, 0.097, i ? ink : "#08a990");
    for (const side of [-1, 1]) dot([pivot[0] + side * 0.086, rail + 0.02], 0.025, "#1c3644");
    dot(pivot, 0.051, "#102331");
    dot(pivot, 0.029, ink);
    dot(load, 0.083 + unit, ink);
    dot(load, 0.068, i ? "#697ead" : "#079c87");
    dot(load, 0.03, ink);
    ctx.restore();
  }
  if (view.ghost && p.target.some((v, i) => v !== q.target[i])) dot(xy(q.target), 0.05, "#c3d2ff");
  const goal = xy(p.target);
  dot(goal, 0.033, "#ffb365");
  ctx.beginPath();
  ctx.arc(...goal, 0.106, 0, 2 * Math.PI);
  ctx.strokeStyle = "#ffb365";
  ctx.lineWidth = 2 * unit;
  ctx.stroke();
}

function reactionWheel(ctx, view, xy, unit, dot, segment) {
  const [p] = view.last;
  const pivot = xy(p.pivot),
    goal = xy(p.target);
  const ring = (center, radius, color, width) => {
    ctx.beginPath();
    ctx.arc(...center, radius, 0, Math.PI * 2);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  };
  segment(
    [
      [-0.24, 0.036],
      [0.24, 0.036],
    ],
    "#7596a6",
    0.072,
  );
  for (const sign of [-1, 1])
    segment(
      [
        [sign * 0.17, 0.07],
        [0, 0.39],
      ],
      "#597885",
      0.036,
    );
  segment([[0, 0.07], pivot], "#3c5867", 0.088);
  segment([[0, 0.1], pivot], "#7596a6", 0.041);
  ctx.setLineDash([5 * unit, 4 * unit]);
  segment([pivot, goal], "#ffca88", 1.6 * unit);
  ctx.setLineDash([]);
  ring(goal, 1.14 * p.radius, "#ffab5d", 2.5 * unit);
  dot(goal, 0.011, "#ffab5d");
  for (const i of view.ghost ? [0, 1] : [0]) {
    const pose = view.last[i],
      hub = xy(pose.hub),
      r = pose.radius;
    const ink = i ? "#c9bbff" : "#69ffcf";
    const phase = pose.angle + pose.rotation;
    const at = (fraction, a = phase) => [hub[0] + r * fraction * Math.sin(a), hub[1] + r * fraction * Math.cos(a)];
    if (view.trail) segment(view.history[i].map(xy), ink, 1.5 * unit);
    if (i) {
      ctx.setLineDash([5 * unit, 3 * unit]);
      segment([pivot, hub], ink, 2 * unit);
      ring(hub, r, ink, 2 * unit);
      ctx.setLineDash([]);
    } else {
      segment([pivot, hub], "#e4eeed", 0.051);
      segment([pivot, hub], "#08a990", 0.018);
      dot(hub, r, "#2c434f");
      ring(hub, r * 0.94, "#9bb6c1", r * 0.11);
      dot(hub, r * 0.81, "#069182");
      for (let j = 1; j < 6; j++) dot(at(0.6, phase + (j * Math.PI) / 3), r * 0.126, "#203944");
      dot(hub, r * 0.285, "#e4eeed");
      dot(hub, r * 0.166, "#203944");
    }
    segment([at(0.31), at(0.68)], ink, r * 0.105);
    dot(at(0.68), r * 0.115, ink);
  }
  dot(pivot, 0.05, "#203944");
  ring(pivot, 0.035, "#69ffcf", 1.5 * unit);
  dot(pivot, 0.018, "#9bb6c1");
}

function tanks(ctx, view, unit, dot, segment) {
  const [p, q] = view.last;
  const bar = (x, z, width, thickness, color) =>
    segment(
      [
        [x - width / 2, z],
        [x + width / 2, z],
      ],
      color,
      thickness,
    );
  const pipe = tankBase + 0.046;
  bar(0, 0.069, 1.37, 0.09, "#324d5c");
  bar(0, 0.123, 1.44, 0.019, "#afc8d2");
  bar(0, pipe, 0.6, 0.078, "#597885");
  if (p.flow) {
    const dx = Math.sign(p.flow) * 0.012;
    for (const x of [-0.045, 0, 0.045])
      segment(
        [
          [x - dx, pipe + 0.019],
          [x + dx, pipe],
          [x - dx, pipe - 0.019],
        ],
        "#69ffcf",
        2 * unit,
      );
  }
  p.areas.forEach((area, i) => {
    const x = tankX(i),
      r = tankRadius(area),
      side = i ? 1 : -1;
    const level = tankBase + p.levels[i],
      goal = tankBase + p.target[i];
    ctx.fillStyle = "#244654";
    ctx.fillRect(x - r, tankBase, 2 * r, 1);
    ctx.fillStyle = "#1085aa";
    ctx.fillRect(x - r, tankBase, 2 * r, p.levels[i]);
    ctx.lineWidth = 1.5 * unit;
    ctx.strokeStyle = "#bdeaffb0";
    ctx.strokeRect(x - r, tankBase, 2 * r, 1);
    bar(x, tankBase - 0.024, 2 * r + 0.02, 0.046, "#597885");
    bar(x, tankBase + 1.007, 2 * r, 0.018, "#dcebef");
    for (let j = 1; j < 10; j++) {
      const w = j === 5 ? 0.064 : 0.036;
      bar(x + side * (r - w / 2), tankBase + j / 10, w, unit, "#dcebef");
    }
    if (p.levels[i] > 0) bar(x, level, 2 * r, 3 * unit, "#50e6da");
    if (view.trail)
      for (const k of view.ghost ? [1, 0] : [0]) {
        const rows = view.history[k];
        const heights = rows.map((row, j) => [
          x + r * 0.72 * (1 - (2 * (rows.length - 1 - j)) / 250),
          tankBase + row[i],
        ]);
        segment(heights, k ? "#c9bbff" : "#69ffcf", 1.5 * unit);
      }
    bar(x, goal, 2 * r + 0.024, 3 * unit, "#ffab5d");
    const pointer = x + side * (r + 0.08);
    segment(
      [
        [pointer, goal + 0.03],
        [pointer - side * 0.047, goal],
        [pointer, goal - 0.03],
      ],
      "#ffab5d",
      3 * unit,
    );
    if (view.ghost) {
      const z = tankBase + q.levels[i];
      ctx.setLineDash([6 * unit, 4 * unit]);
      bar(x, z, 2 * r + 0.062, 2 * unit, "#c9bbff");
      ctx.setLineDash([]);
      dot([x - side * (r + 0.031), z], 0.021, "#c9bbff");
    }
  });
}

export class FlatView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.resize = new ResizeObserver(() => {
      this.dirty = true;
    });
    this.resize.observe(canvas);
  }

  setup(info) {
    if (["tray", "crane", "tanks", "wheel", "hidden"].includes(this.kind)) this.canvas.removeAttribute("aria-description");
    this.scene = info.scene;
    this.kind = physical(info.name);
    this.vertical = ["cartpole", "raw_drone", "crane", "wheel"].includes(this.kind);
    this.frame = this.kind === "crane" ? craneFrame(info.scene, info.other) : null;
    if (this.kind === "tanks") this.frame = { halfWidth: 0.87, halfHeight: 0.67, center: 0.61 };
    if (this.kind === "wheel") {
      const { pivot, length, radius } = info.scene;
      const center = (pivot[2] + length + 1.14 * radius) / 2;
      this.frame = { halfWidth: length + radius + 0.12, halfHeight: center + 0.06, center };
    }
    this.history = [[], []];
    this.setPose(info.scene, info.other);
  }

  display(ghost, trail) {
    this.ghost = ghost;
    this.trail = trail;
    this.dirty = true;
  }

  rewind(rows) {
    this.history = [[], []];
    for (const f of rows.slice(-50)) f.model.poses.forEach((p, i) => this.setPose(p, f.reference.poses[i]));
  }

  setPose(model, reference) {
    const poses = [model, reference];
    poses.forEach((p, i) => {
      const rows = this.history[i];
      if (this.last?.[i].down && !p.down) rows.length = 0;
      rows.push(this.kind === "tray" ? p.ball : position(this.kind, p));
      if (rows.length > 250) rows.shift();
    });
    this.last = poses;
    this.dirty = true;
  }

  render() {
    if (!this.last || !this.dirty) return;
    const c = this.canvas,
      ctx = this.ctx,
      w = c.clientWidth,
      h = c.clientHeight;
    if (!w || !h) return;
    this.dirty = false;
    const factor = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.round(w * factor);
    c.height = Math.round(h * factor);
    const kind = this.kind;
    const span = this.frame
      ? 2 * this.frame.halfWidth
      : kind === "tray"
        ? 2.6 * this.scene.edge
        : { arm: 2.5, polar: 2.5, tracker: 3.75, hidden: 4, cartpole: 5.8, raw_drone: 5.1, quad: 11.2, rover: 3.1 }[kind];
    const radius = kind === "rover" ? Math.max(span, ...this.last.map((p) => 2.3 * Math.hypot(...p.pos) + 0.4)) : span;
    const scale = this.frame
      ? Math.min(w / radius, Math.max(1, h - 94) / (2 * this.frame.halfHeight))
      : Math.min(w, h - 44) / radius;
    const focus = this.frame?.center ?? { raw_drone: 1.55, cartpole: 0.6 }[kind] ?? 0;
    ctx.setTransform(scale * factor, 0, 0, -scale * factor, (w * factor) / 2, (h / 2 + 12 + scale * focus) * factor);
    const xy = (p) => [p[0], p[this.vertical ? 2 : 1]];
    const segment = (pts, color, size) => {
      ctx.beginPath();
      for (const pt of pts) ctx.lineTo(...pt);
      ctx.strokeStyle = color;
      ctx.lineWidth = size;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.stroke();
    };
    const dot = (p, r, color) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(...p, r, 0, 2 * Math.PI);
      ctx.fill();
    };
    const unit = 1 / scale;
    for (let i = -16; i <= 16; i++) {
      const n = (i * radius) / 10;
      segment(
        [
          [n, -radius],
          [n, radius],
        ],
        "#85c5dd29",
        unit,
      );
      segment(
        [
          [-radius, n],
          [radius, n],
        ],
        "#85c5dd29",
        unit,
      );
    }
    if (kind === "wheel") {
      c.setAttribute("aria-description", wheelDescription(this.last[0], this.ghost && this.last[1]));
      return reactionWheel(ctx, this, xy, unit, dot, segment);
    }
    if (kind === "tanks") {
      c.setAttribute("aria-description", tankDescription(this.last[0], this.ghost && this.last[1]));
      return tanks(ctx, this, unit, dot, segment);
    }
    if (kind === "tray") {
      c.setAttribute("aria-description", trayDescription(this.last[0], this.ghost && this.last[1]));
      return tray(ctx, this, unit, dot, segment);
    }
    if (kind === "crane") {
      c.setAttribute("aria-description", craneDescription(this.last[0], this.ghost && this.last[1]));
      return crane(ctx, this, xy, unit, dot, segment);
    }
    if (kind === "hidden") {
      c.setAttribute("aria-description", hiddenDescription(this.last[0], this.ghost && this.last[1]));
      ctx.strokeStyle = "#9fdfdf93";
      ctx.lineWidth = 2 * unit;
      ctx.strokeRect(-1.5, -1.5, 3, 3);
    }
    if (kind === "quad") obstacles(ctx, this.scene);
    for (const i of [1, 0]) {
      if (i && !this.ghost) continue;
      const p = this.last[i],
        at = xy(position(kind, p));
      const ink = i ? "#b7bce8" : "#55e4bf",
        white = i ? "#b7bce8" : "#e4f6fb";
      ctx.globalAlpha = i ? 0.48 : 1;
      if (this.trail) segment(this.history[i].map(xy), ink, 1.5 * unit);
      if (kind === "hidden") {
        const nodes = [at, ...p.passive];
        for (const [a, b] of this.scene.springs) segment([nodes[a], nodes[b]], white, 0.022);
        for (const node of p.passive) {
          dot(node, 0.145, white);
          dot(node, 0.118, "#516474");
        }
        dot(at, 0.14, white);
      } else if (kind === "arm") {
        segment([[0, 0], p.elbow, p.hand], white, 0.1);
        for (const pt of [[0, 0], p.elbow, p.hand]) {
          dot(pt, 0.075, "#182c35");
          dot(pt, 0.05, ink);
        }
      } else if (kind === "polar") {
        const k = p.reach / Math.hypot(...p.hand);
        segment([[0, 0], p.hand.map((x) => k * x)], white, 0.12);
        dot([0, 0], 0.1, ink);
        dot(p.hand, 0.086, "#182c35");
      } else if (kind === "cartpole") {
        segment([[p.x, 0.25], at], white, 0.07);
        segment(
          [
            [p.x - 0.25, 0.19],
            [p.x + 0.25, 0.19],
          ],
          ink,
          0.23,
        );
      } else if (kind === "raw_drone") {
        const tips = [-0.2, 0.2].map((n) => [at[0] + n * Math.cos(p.tilt), at[1] - n * Math.sin(p.tilt)]);
        segment(tips, white, 0.06);
        tips.forEach((pt) => dot(pt, 0.055, ink));
      } else {
        dot(at, kind === "quad" ? 0.2 : 0.14, white);
        if (kind !== "tracker") {
          const dir = kind === "quad" ? [p.rot[0], p.rot[3]] : [Math.cos(p.heading), Math.sin(p.heading)];
          segment([at, [at[0] + dir[0] * 0.26, at[1] + dir[1] * 0.26]], ink, 0.06);
        }
      }
      dot(at, 4 * unit, ink);
    }
    if (this.ghost && kind === "quad" && this.last[0].target.some((v, i) => v !== this.last[1].target[i])) {
      dot(xy(this.last[1].target), 7 * unit, "#b7bce8");
    }
    const aim = xy(target(kind, this.last[0]));
    dot(aim, 4 * unit, "#ffb365");
    ctx.beginPath();
    ctx.arc(...aim, 11 * unit, 0, 2 * Math.PI);
    ctx.strokeStyle = "#ffb365";
    ctx.lineWidth = 2 * unit;
    ctx.stroke();
  }
}
