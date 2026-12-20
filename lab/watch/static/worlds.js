// Draws the current moment of each world on a 2D canvas, in world coordinates.

export const COLORS = {
  text: "#e7eefb",
  dim: "#8d9dba",
  faint: "#5d6c88",
  hairline: "rgba(132, 176, 255, 0.14)",
  hairlineStrong: "rgba(132, 176, 255, 0.28)",
  accent: "#5cc8ff",
  exc: "#35a2f4",
  inh: "#f0508f",
  spike: "#ffb24a",
  danger: "#ff6b6b",
  good: "#4ade80",
  body: "#dcecff",
};

const TOP = 44; // room for the caption
const MARGIN = 28;

// Maps a world rectangle onto the canvas, keeping the aspect ratio.
function frame(w, h, b, bottom = 0) {
  const width = b.x1 - b.x0;
  const height = b.y1 - b.y0;
  const s = Math.min((w - 2 * MARGIN) / width, (h - TOP - MARGIN - bottom) / height);
  const ox = (w - s * width) / 2;
  const oy = TOP + (h - TOP - MARGIN - bottom - s * height) / 2;
  return {
    s,
    x: (x) => ox + (x - b.x0) * s,
    y: (y) => oy + (b.y1 - y) * s,
    bottom: oy + height * s,
  };
}

function circle(ctx, x, y, r) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
}

function crosshair(ctx, x, y, r, color, dashed = false) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  if (dashed) ctx.setLineDash([3, 3]);
  circle(ctx, x, y, r);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x - r * 1.6, y);
  ctx.lineTo(x - r * 0.5, y);
  ctx.moveTo(x + r * 0.5, y);
  ctx.lineTo(x + r * 1.6, y);
  ctx.moveTo(x, y - r * 1.6);
  ctx.lineTo(x, y - r * 0.5);
  ctx.moveTo(x, y + r * 0.5);
  ctx.lineTo(x, y + r * 1.6);
  ctx.stroke();
  ctx.restore();
}

function trailPath(ctx, f, trail, color) {
  if (trail.length < 2) return;
  ctx.save();
  ctx.lineWidth = 1.5;
  ctx.lineCap = "round";
  for (let i = 1; i < trail.length; i++) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = (0.35 * i) / trail.length;
    ctx.beginPath();
    ctx.moveTo(f.x(trail[i - 1][0]), f.y(trail[i - 1][1]));
    ctx.lineTo(f.x(trail[i][0]), f.y(trail[i][1]));
    ctx.stroke();
  }
  ctx.restore();
}

function label(ctx, text, x, y, color = COLORS.dim, align = "center") {
  ctx.save();
  ctx.fillStyle = color;
  ctx.font = "11.5px system-ui, sans-serif";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
  ctx.restore();
}

function grid(ctx, f, x0, x1, y0, y1, step) {
  ctx.save();
  ctx.strokeStyle = "rgba(132, 176, 255, 0.05)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = Math.ceil(x0 / step) * step; x <= x1 + 1e-9; x += step) {
    ctx.moveTo(f.x(x), f.y(y0));
    ctx.lineTo(f.x(x), f.y(y1));
  }
  for (let y = Math.ceil(y0 / step) * step; y <= y1 + 1e-9; y += step) {
    ctx.moveTo(f.x(x0), f.y(y));
    ctx.lineTo(f.x(x1), f.y(y));
  }
  ctx.stroke();
  ctx.restore();
}

function arrow(ctx, x, y, dx, dy, color) {
  const length = Math.hypot(dx, dy);
  if (length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + dx, y + dy);
  ctx.stroke();
  const a = Math.atan2(dy, dx);
  ctx.beginPath();
  ctx.moveTo(x + dx, y + dy);
  ctx.lineTo(x + dx - 6 * Math.cos(a - 0.45), y + dy - 6 * Math.sin(a - 0.45));
  ctx.lineTo(x + dx - 6 * Math.cos(a + 0.45), y + dy - 6 * Math.sin(a + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function tracker(ctx, w, h, v, trail) {
  const sensory = v.retina || v.ears;
  const beside = sensory && w > 1.35 * h;
  const side = beside ? Math.min(196, w * 0.32) : 0;
  const bottom = sensory && !beside ? Math.min(122, h * 0.3) : 0;
  const f = frame(w - side, h, { x0: -1.6, x1: 1.6, y0: -1.6, y1: 1.6 }, bottom);
  ctx.fillStyle = "rgba(132, 176, 255, 0.035)";
  ctx.strokeStyle = COLORS.hairlineStrong;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(f.x(-1.5), f.y(1.5), 3 * f.s, 3 * f.s, 8);
  ctx.fill();
  ctx.stroke();
  grid(ctx, f, -1.5, 1.5, -1.5, 1.5, 0.5);

  const [tx, ty] = v.target;
  if (v.sees) crosshair(ctx, f.x(tx), f.y(ty), 0.08 * f.s, COLORS.spike);
  else {
    crosshair(ctx, f.x(tx), f.y(ty), 0.08 * f.s, COLORS.faint, true);
    label(ctx, sensory ? "target" : "unseen", f.x(tx), f.y(ty) + 0.17 * f.s, COLORS.faint);
  }
  if (sensory && v.decoy) {
    const [x, y] = v.decoy;
    crosshair(ctx, f.x(x), f.y(y), 0.065 * f.s, COLORS.inh, true);
    label(ctx, "decoy", f.x(x), f.y(y) + 0.17 * f.s, COLORS.inh);
  }
  if (v.sonar) {
    const [sx, sy] = v.sonar;
    ctx.save();
    ctx.strokeStyle = "rgba(255, 178, 74, 0.45)";
    ctx.setLineDash([2, 3]);
    circle(ctx, f.x(sx), f.y(sy), 0.05 * f.s);
    ctx.stroke();
    ctx.restore();
    label(ctx, "sonar", f.x(sx), f.y(sy) - 0.1 * f.s, "rgba(255, 178, 74, 0.6)");
  }
  trailPath(ctx, f, trail, COLORS.accent);
  const [px, py] = v.puck;
  const [ax, ay] = v.thrust || [0, 0];
  arrow(ctx, f.x(px), f.y(py), ax * 0.22 * f.s, -ay * 0.22 * f.s, "rgba(255, 178, 74, 0.8)");
  ctx.fillStyle = COLORS.body;
  circle(ctx, f.x(px), f.y(py), 0.06 * f.s);
  ctx.fill();
  ctx.strokeStyle = COLORS.accent;
  ctx.lineWidth = 2;
  ctx.stroke();
  if (sensory) {
    const size = Math.max(18, beside ? Math.min(side - 28, h - 92) : bottom - 30);
    const x = beside ? w - side / 2 - size / 2 : (w - size) / 2;
    const y = beside ? (h - size + TOP) / 2 : h - size - 12;
    if (v.retina) retina(ctx, x, y, size, v.retina);
    else microphones(ctx, x, y, size, v.ears);
  }
}

// These displays use the actual readings, including noise and cable faults.
function retina(ctx, x, y, size, values) {
  label(ctx, "9 × 9 sensor", x + size / 2, y - 10);
  const cell = size / 9;
  for (let row = 0; row < 9; row++) {
    for (let col = 0; col < 9; col++) {
      const i = ((8 - row) * 9 + col) * 2;
      const a = values[i], b = values[i + 1];
      ctx.fillStyle = `rgb(${9 + 245 * b}, ${20 + 210 * a}, ${37 + 195 * a + 45 * b})`;
      ctx.fillRect(x + col * cell, y + row * cell, cell - 0.5, cell - 0.5);
    }
  }
}

function microphones(ctx, x, y, size, values) {
  label(ctx, "4 microphones · 20 ms", x + size / 2, y - 10);
  const count = values.length / 4;
  for (let channel = 0; channel < 4; channel++) {
    const mid = y + (channel + 0.5) * size / 4;
    ctx.fillStyle = "rgba(132, 176, 255, 0.07)";
    ctx.fillRect(x, mid - size / 8, size, size / 4 - 1);
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < count; i++) {
      const value = values[channel * count + i];
      ctx.lineTo(x + i * size / (count - 1), mid - Math.tanh(value) * size / 9);
    }
    ctx.stroke();
  }
}

// One thing on the scene's table, drawn as a sign of itself: its shape in its two colours.
function thing(ctx, f, at, look, size) {
  const [x, y] = [f.x(at[0]), f.y(at[1])];
  const r = size * f.s;
  const rgb = (c) => `rgb(${c.map((k) => Math.round(255 * k)).join(", ")})`;
  const outline = () => {
    if (look.shape === "disc") circle(ctx, x, y, r);
    else {
      ctx.beginPath();
      ctx.rect(x - 0.85 * r, y - 0.85 * r, 1.7 * r, 1.7 * r);
    }
  };
  ctx.save();
  ctx.fillStyle = rgb(look.colours[1]);
  outline();
  ctx.fill();
  ctx.clip();
  ctx.fillStyle = rgb(look.colours[0]);
  ctx.fillRect(x - r, y - r, r, 2 * r); // one half in the other colour
  ctx.restore();
}

// The picture the brain is given, from the bytes the server sends (top row first).
const film = { canvas: null, n: 0 };
function picture(ctx, p, x, y, size) {
  if (film.n !== p.n) {
    film.canvas = document.createElement("canvas");
    film.canvas.width = film.canvas.height = film.n = p.n;
  }
  const bytes = atob(p.rgb);
  const image = new ImageData(p.n, p.n);
  for (let i = 0, j = 0; i < bytes.length; i += 3, j += 4) {
    image.data[j] = bytes.charCodeAt(i);
    image.data[j + 1] = bytes.charCodeAt(i + 1);
    image.data[j + 2] = bytes.charCodeAt(i + 2);
    image.data[j + 3] = 255;
  }
  film.canvas.getContext("2d").putImageData(image, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(film.canvas, x, y, size, size);
  ctx.strokeStyle = COLORS.hairlineStrong;
  ctx.lineWidth = 1;
  ctx.strokeRect(x - 0.5, y - 0.5, size + 1, size + 1);
  ctx.restore();
}

// The tracker's table with a camera above the puck: on the left the table as it is, on the
// right the picture the brain gets instead of the target's position.
function scene(ctx, w, h, v, trail) {
  const wide = w > 1.5 * (h - TOP - MARGIN);
  const half = wide ? (w - MARGIN) / 2 : w;
  const f = frame(half, h, { x0: -1.6, x1: 1.6, y0: -1.6, y1: 1.6 });
  ctx.fillStyle = "rgba(132, 176, 255, 0.035)";
  ctx.strokeStyle = COLORS.hairlineStrong;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(f.x(-1.5), f.y(1.5), 3 * f.s, 3 * f.s, 8);
  ctx.fill();
  ctx.stroke();
  grid(ctx, f, -1.5, 1.5, -1.5, 1.5, 0.6);

  // Only what lies on the table is drawn; the camera's window reaches beyond it.
  ctx.save();
  ctx.beginPath();
  ctx.rect(f.x(-1.5), f.y(1.5), 3 * f.s, 3 * f.s);
  ctx.clip();
  for (const other of [...v.things].reverse()) thing(ctx, f, other.at, other, v.size);
  thing(ctx, f, v.target, v.look, v.size);
  const [px, py] = v.puck;
  ctx.strokeStyle = "rgba(255, 178, 74, 0.5)"; // what the camera covers
  ctx.setLineDash([4, 4]);
  ctx.strokeRect(f.x(px - v.span), f.y(py + v.span), 2 * v.span * f.s, 2 * v.span * f.s);
  ctx.setLineDash([]);
  ctx.restore();
  const [tx, ty] = v.target;
  crosshair(ctx, f.x(tx), f.y(ty), (v.size + 0.07) * f.s, COLORS.spike);
  trailPath(ctx, f, trail, COLORS.accent);
  const [ax, ay] = v.thrust || [0, 0];
  arrow(ctx, f.x(px), f.y(py), ax * 0.22 * f.s, -ay * 0.22 * f.s, "rgba(255, 178, 74, 0.8)");
  ctx.fillStyle = COLORS.body;
  circle(ctx, f.x(px), f.y(py), 0.06 * f.s);
  ctx.fill();
  ctx.strokeStyle = COLORS.accent;
  ctx.lineWidth = 2;
  ctx.stroke();

  if (!v.picture) return;
  if (wide) {
    const size = 3 * f.s;
    picture(ctx, v.picture, half + (half - size) / 2, f.y(1.5), size);
    label(ctx, "what the camera gives the brain", half + half / 2, f.y(1.5) - 12);
    label(ctx, "the table (the ring marks the target)", half / 2, f.y(1.5) - 12);
  } else {
    const size = 0.9 * f.s;
    picture(ctx, v.picture, f.x(1.5) - size - 6, f.y(1.5) + 6, size);
  }
}

function cartpole(ctx, w, h, v) {
  const span = v.max_x + 0.3;
  const f = frame(w, h, { x0: -span, x1: span, y0: -0.45, y1: 1.45 });
  // track
  ctx.strokeStyle = COLORS.hairlineStrong;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(f.x(-v.max_x), f.y(0));
  ctx.lineTo(f.x(v.max_x), f.y(0));
  ctx.stroke();
  ctx.fillStyle = "rgba(132, 176, 255, 0.04)";
  ctx.fillRect(f.x(-span), f.y(0), 2 * span * f.s, 0.45 * f.s);
  for (const end of [-v.max_x, v.max_x]) {
    ctx.fillStyle = COLORS.faint;
    ctx.fillRect(f.x(end) - 2, f.y(0.18), 4, 0.18 * f.s);
  }
  for (let x = -2; x <= 2; x += 1) label(ctx, x.toFixed(0), f.x(x), f.y(-0.15), COLORS.faint);

  const x = Math.max(-span + 0.2, Math.min(span - 0.2, v.x));
  const cartW = 0.4;
  const cartH = 0.18;
  const pivot = [x, cartH + 0.02];
  let angle = v.angle;
  if (v.down) angle = (angle >= 0 ? 1 : -1) * (Math.PI / 2 + Math.asin(pivot[1] / v.length)); // tip on the floor
  const tip = [pivot[0] + v.length * Math.sin(angle), pivot[1] + v.length * Math.cos(angle)];
  // push
  arrow(ctx, f.x(x), f.y(cartH / 2), v.push * 0.5 * f.s, 0, "rgba(255, 178, 74, 0.8)");
  // cart
  ctx.globalAlpha = v.down ? 0.45 : 1;
  ctx.fillStyle = "rgba(92, 200, 255, 0.22)";
  ctx.strokeStyle = COLORS.accent;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(f.x(x - cartW / 2), f.y(cartH + 0.02), cartW * f.s, cartH * f.s, 5);
  ctx.fill();
  ctx.stroke();
  for (const wx of [x - 0.12, x + 0.12]) {
    ctx.fillStyle = COLORS.dim;
    circle(ctx, f.x(wx), f.y(0.02), 0.035 * f.s);
    ctx.fill();
  }
  // pole
  ctx.strokeStyle = v.down ? COLORS.danger : COLORS.body;
  ctx.lineWidth = Math.max(4, 0.035 * f.s);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(f.x(pivot[0]), f.y(pivot[1]));
  ctx.lineTo(f.x(tip[0]), f.y(tip[1]));
  ctx.stroke();
  ctx.fillStyle = COLORS.spike;
  circle(ctx, f.x(pivot[0]), f.y(pivot[1]), 4);
  ctx.fill();
  ctx.globalAlpha = 1;
  if (v.down) label(ctx, "fallen: back up in a moment", f.x(0), f.y(1.3), COLORS.danger);
}

function drone(ctx, w, h, v, trail) {
  const f = frame(w, h, { x0: -2.35, x1: 2.35, y0: -0.25, y1: 3.35 });
  // flying space (leaving it is a crash)
  ctx.save();
  ctx.strokeStyle = COLORS.hairline;
  ctx.setLineDash([4, 5]);
  ctx.strokeRect(f.x(-2.2), f.y(3.2), 4.4 * f.s, 3.2 * f.s);
  ctx.restore();
  grid(ctx, f, -2.2, 2.2, 0, 3.2, 0.5);
  ctx.fillStyle = "rgba(132, 176, 255, 0.06)";
  ctx.fillRect(f.x(-2.35), f.y(0), 4.7 * f.s, 0.25 * f.s);
  ctx.strokeStyle = COLORS.hairlineStrong;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(f.x(-2.35), f.y(0));
  ctx.lineTo(f.x(2.35), f.y(0));
  ctx.stroke();

  const [tx, ty] = v.target;
  crosshair(ctx, f.x(tx), f.y(ty), 0.09 * f.s, COLORS.spike);
  trailPath(ctx, f, trail, COLORS.accent);

  const [px, py] = v.pos;
  const t = v.tilt;
  const right = [Math.cos(t), -Math.sin(t)];
  const up = [Math.sin(t), Math.cos(t)];
  const arm = 0.2;
  const thrusts = v.raw
    ? (v.stick || [0, 0]).map((s) => (s + 1) / 2)
    : [1, 1].map(() => Math.max(0, 0.7 + 0.8 * (v.stick ? v.stick[1] : 0)) / 1.5);
  ctx.globalAlpha = v.down ? 0.45 : 1;
  ctx.lineCap = "round";
  // rotor thrust, drawn below each rotor
  [-1, 1].forEach((side, i) => {
    const rx = px + side * arm * right[0];
    const ry = py + side * arm * right[1];
    const len = 0.25 * Math.min(1.2, thrusts[i]);
    ctx.strokeStyle = "rgba(255, 178, 74, 0.55)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(f.x(rx), f.y(ry));
    ctx.lineTo(f.x(rx - len * up[0]), f.y(ry - len * up[1]));
    ctx.stroke();
  });
  ctx.strokeStyle = v.down ? COLORS.danger : COLORS.body;
  ctx.lineWidth = Math.max(4, 0.04 * f.s);
  ctx.beginPath();
  ctx.moveTo(f.x(px - arm * right[0]), f.y(py - arm * right[1]));
  ctx.lineTo(f.x(px + arm * right[0]), f.y(py + arm * right[1]));
  ctx.stroke();
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(f.x(px), f.y(py));
  ctx.lineTo(f.x(px + 0.08 * up[0]), f.y(py + 0.08 * up[1]));
  ctx.stroke();
  [-1, 1].forEach((side) => {
    const rx = px + side * arm * right[0] + 0.03 * up[0];
    const ry = py + side * arm * right[1] + 0.03 * up[1];
    ctx.save();
    ctx.translate(f.x(rx), f.y(ry));
    ctx.rotate(t);
    ctx.fillStyle = COLORS.accent;
    ctx.beginPath();
    ctx.ellipse(0, 0, 0.09 * f.s, 0.018 * f.s + 1, 0, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  });
  ctx.globalAlpha = 1;
  if (v.down) label(ctx, "crashed: relaunch in a moment", f.x(0), f.y(3.0), COLORS.danger);
}

function forager(ctx, w, h, v, trail) {
  const strip = 64;
  const f = frame(w, h, { x0: -1.05, x1: 1.05, y0: -1.05, y1: 1.05 }, strip);
  ctx.fillStyle = "rgba(132, 176, 255, 0.035)";
  ctx.strokeStyle = v.bumped ? COLORS.danger : COLORS.hairlineStrong;
  ctx.lineWidth = v.bumped ? 2 : 1;
  ctx.beginPath();
  ctx.roundRect(f.x(-1), f.y(1), 2 * f.s, 2 * f.s, 6);
  ctx.fill();
  ctx.stroke();

  const [px, py] = v.pos;
  const heading = v.heading;
  // field of view (world angles are counterclockwise; the canvas y axis points down)
  ctx.fillStyle = "rgba(92, 200, 255, 0.06)";
  ctx.strokeStyle = "rgba(92, 200, 255, 0.18)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(f.x(px), f.y(py));
  ctx.arc(f.x(px), f.y(py), v.sight * f.s, -(heading + v.fov / 2), -(heading - v.fov / 2));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  v.items.forEach(([x, y], i) => {
    ctx.fillStyle = v.green[i] ? COLORS.good : COLORS.danger;
    circle(ctx, f.x(x), f.y(y), 0.06 * f.s);
    ctx.fill();
    if (!v.food[i]) {
      // poison: a dark core, so the rule can be read off the pen
      ctx.fillStyle = "rgba(2, 6, 15, 0.75)";
      circle(ctx, f.x(x), f.y(y), 0.022 * f.s);
      ctx.fill();
    }
  });
  trailPath(ctx, f, trail, COLORS.accent);
  ctx.fillStyle = COLORS.body;
  circle(ctx, f.x(px), f.y(py), 0.05 * f.s);
  ctx.fill();
  ctx.strokeStyle = COLORS.accent;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(f.x(px), f.y(py));
  ctx.lineTo(f.x(px + 0.09 * Math.cos(heading)), f.y(py + 0.09 * Math.sin(heading)));
  ctx.stroke();

  // what the 16-pixel eye sees, its left on the left
  const rays = v.eye.length / 3;
  const width = Math.min(2 * f.s, 480);
  const cell = width / rays;
  const x0 = (w - width) / 2;
  const y0 = f.bottom + 20;
  label(ctx, "eye", x0 - 8, y0 + 12, COLORS.dim, "right");
  for (let k = 0; k < rays; k++) {
    const i = rays - 1 - k; // ray 0 looks furthest to the right
    const g = v.eye[3 * i];
    const r = v.eye[3 * i + 1];
    const wall = v.eye[3 * i + 2];
    const x = x0 + k * cell;
    ctx.fillStyle = "rgba(2, 6, 15, 0.8)";
    ctx.fillRect(x + 1, y0, cell - 2, 24);
    let color = null;
    let value = 0;
    if (g > 0) [color, value] = ["74, 222, 128", g];
    else if (r > 0) [color, value] = ["255, 107, 107", r];
    else if (wall > 0) [color, value] = ["141, 157, 186", wall];
    if (color) {
      ctx.fillStyle = `rgba(${color}, ${0.15 + 0.85 * value})`;
      ctx.fillRect(x + 1, y0, cell - 2, 24);
    }
  }
  ctx.strokeStyle = COLORS.hairline;
  ctx.strokeRect(x0 + 0.5, y0 - 0.5, width - 1, 25);
}

function arm(ctx, w, h, v, trail) {
  const r = Math.max(1.05, v.reach + 0.1);
  const f = frame(w, h, { x0: -r, x1: r, y0: -r, y1: r });
  ctx.save();
  ctx.strokeStyle = COLORS.hairline;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 5]);
  circle(ctx, f.x(0), f.y(0), v.reach * f.s);
  ctx.stroke();
  ctx.restore();
  grid(ctx, f, -r, r, -r, r, 0.5);

  const [tx, ty] = v.target;
  crosshair(ctx, f.x(tx), f.y(ty), 0.06 * f.s, COLORS.spike);
  trailPath(ctx, f, trail, COLORS.accent);

  const [ex, ey] = v.elbow;
  const [hx, hy] = v.hand;
  ctx.lineCap = "round";
  ctx.strokeStyle = COLORS.body;
  ctx.lineWidth = Math.max(6, 0.05 * f.s);
  ctx.beginPath();
  ctx.moveTo(f.x(0), f.y(0));
  ctx.lineTo(f.x(ex), f.y(ey));
  ctx.stroke();
  ctx.strokeStyle = v.grown ? "#b7dcff" : COLORS.body;
  ctx.lineWidth = Math.max(5, 0.04 * f.s);
  ctx.beginPath();
  ctx.moveTo(f.x(ex), f.y(ey));
  ctx.lineTo(f.x(hx), f.y(hy));
  ctx.stroke();
  ctx.fillStyle = COLORS.faint;
  ctx.fillRect(f.x(0) - 10, f.y(0) - 10, 20, 20);
  for (const [jx, jy, color] of [
    [0, 0, COLORS.spike],
    [ex, ey, COLORS.spike],
    [hx, hy, COLORS.accent],
  ]) {
    ctx.fillStyle = color;
    circle(ctx, f.x(jx), f.y(jy), 5.5);
    ctx.fill();
  }
}

const DRAW = { tracker, scene, cartpole, drone, forager, arm };

export function drawWorld(ctx, w, h, view, trail) {
  ctx.clearRect(0, 0, w, h);
  const draw = DRAW[view.world];
  if (!draw) return;
  ctx.save(); // line widths and dashes must not leak into the next frame
  draw(ctx, w, h, view, trail);
  ctx.restore();
}

// The point worth leaving a trail behind, per world.
export function trailPoint(view) {
  switch (view.world) {
    case "tracker":
    case "scene":
      return view.puck;
    case "drone":
      return view.down ? null : view.pos;
    case "forager":
      return view.pos;
    case "arm":
      return view.hand;
    default:
      return null;
  }
}

// One line of facts under the world's name.
export function facts(view) {
  switch (view.world) {
    case "tracker": {
      const devices = Object.entries(view.has)
        .filter(([, on]) => on)
        .map(([name]) => name);
      const hint = view.retina ? " · blue target, red decoy" : view.ears ? " · two sound sources" : "";
      return `devices: ${devices.join(", ") || "none"}${hint || (view.sees ? "" : " · target unseen")}`;
    }
    case "scene":
      return `a colour picture from above instead of the target's position · ${view.things.length} other things on the floor`;
    case "cartpole":
      return `falls: ${view.falls}${view.down ? " · on the floor" : ""}`;
    case "drone":
      return `${view.raw ? "raw rotors" : "flight controller"} · crashes: ${view.crashes}`;
    case "forager":
      return `${view.green_is_food ? "green" : "red"} is food (dark core = poison) · eaten: ${view.eaten.food} food, ${view.eaten.poison} poison${view.nose ? " · nose" : ""}`;
    case "arm":
      return view.grown ? "forearm grown" : "";
    case "quad": {
      const weak = view.weak >= 0 ? ` · rotor ${view.weak + 1} weak` : "";
      return `course: ${view.course} · four raw rotors, no flight controller${weak}${view.gust ? " · gust" : ""}`;
    }
    default:
      return "";
  }
}
