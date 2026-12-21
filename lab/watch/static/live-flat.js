// A failed WebGL context must not end the experiment. Project the same ticks
// from above (or from the side for bodies that move in a vertical plane).
import { physical, position, target } from "./live-core.js";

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
    this.scene = info.scene;
    this.kind = physical(info.name);
    this.vertical = ["cartpole", "raw_drone"].includes(this.kind);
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
      rows.push(position(this.kind, p));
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
    const span = { arm: 2.5, polar: 2.5, tracker: 3.75, cartpole: 5.8, raw_drone: 5.1, quad: 11.2, rover: 3.1 }[kind];
    const radius = kind === "rover" ? Math.max(span, ...this.last.map((p) => 2.3 * Math.hypot(...p.pos) + 0.4)) : span;
    const scale = Math.min(w, h - 44) / radius;
    const focus = { raw_drone: 1.55, cartpole: 0.6 }[kind] || 0;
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
    if (kind === "quad") obstacles(ctx, this.scene);
    for (const i of [1, 0]) {
      if (i && !this.ghost) continue;
      const p = this.last[i],
        at = xy(position(kind, p));
      const ink = i ? "#b7bce8" : "#55e4bf",
        white = i ? "#b7bce8" : "#e4f6fb";
      ctx.globalAlpha = i ? 0.48 : 1;
      if (this.trail) segment(this.history[i].map(xy), ink, 1.5 * unit);
      if (kind === "arm") {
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
