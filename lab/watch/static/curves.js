// Learning curves of the results page: performance (0 = doing nothing, 1 = expert)
// over the minutes of one life, in 10-second bins, with the life's events marked on
// the time axis. Hovering shows every curve's value at that moment.

const BIN_MINUTES = 10 / 60; // the bench stores one point per 10 simulated seconds
const SMOOTH = 6; // bins in the running mean drawn as the bold line (1 minute)
const PAD = { left: 40, right: 12, top: 26, bottom: 30 };
const INK = {
  text: "#e7eefb",
  dim: "#8d9dba",
  faint: "#5d6c88",
  hairline: "rgba(132, 176, 255, 0.14)",
  good: "#4ade80",
  event: "#ffb24a",
};

export const fmt = (v, digits = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits).replace("-", "−").replace(/^−(0\.0+)$/, "$1");

function smooth(values) {
  const out = [];
  for (let i = 0; i < values.length; i++) {
    let sum = 0;
    let n = 0;
    for (let k = Math.max(0, i - SMOOTH + 1); k <= i; k++) {
      if (values[k] !== null && values[k] !== undefined) {
        sum += values[k];
        n++;
      }
    }
    out.push(n ? sum / n : null);
  }
  return out;
}

export function markLabel(label, index) {
  if (label === "start") return index === 0 ? "" : "next part";
  if (label.startsWith("start:")) return index === 0 ? "" : `now: ${label.slice(6)}`;
  return label.replace(/:/g, " ").replace(/_/g, " ");
}

function clock(minutes) {
  const m = Math.floor(minutes + 1e-9);
  const s = Math.round((minutes - m) * 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function niceStep(span) {
  for (const step of [0.5, 1, 2, 5, 10, 15, 30, 60]) if (span / step <= 8) return step;
  return 120;
}

export class CurveChart {
  // `series`: [{label, color, curve: [numbers], main: bool, dash: [..] | null, note}]
  constructor(host) {
    this.host = host;
    this.canvas = document.createElement("canvas");
    this.tip = document.createElement("div");
    this.tip.className = "curve-tip";
    this.tip.hidden = true;
    host.append(this.canvas, this.tip);
    this.series = [];
    this.marks = [];
    this.hover = null;
    this.canvas.addEventListener("mousemove", (e) => this.move(e));
    this.canvas.addEventListener("mouseleave", () => {
      this.hover = null;
      this.tip.hidden = true;
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(host);
  }

  set(series, marks) {
    this.series = series.filter((s) => Array.isArray(s.curve) && s.curve.length);
    this.marks = marks || [];
    const all = this.series.flatMap((s) => s.curve).filter((v) => v !== null && Number.isFinite(v));
    const lo = Math.min(0, ...all);
    const hi = Math.max(1, ...all);
    this.lo = Math.max(-1.5, Math.floor(Math.min(lo, -0.25) * 2) / 2);
    this.hi = Math.min(2, Math.ceil(Math.max(hi, 1.2) * 2) / 2);
    this.minutes = Math.max(1, ...this.series.map((s) => s.curve.length * BIN_MINUTES));
    for (const s of this.series) s.smooth = smooth(s.curve);
    this.draw();
  }

  geometry() {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    const x = (m) => PAD.left + (m / this.minutes) * (w - PAD.left - PAD.right);
    const y = (v) => PAD.top + ((this.hi - Math.max(this.lo, Math.min(this.hi, v))) / (this.hi - this.lo)) * (h - PAD.top - PAD.bottom);
    return { w, h, x, y };
  }

  draw() {
    const { w, h, x, y } = this.geometry();
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const right = w - PAD.right;
    const bottom = h - PAD.bottom;
    ctx.font = "10.5px system-ui, sans-serif";

    // grid and the two reference lines
    ctx.lineWidth = 1;
    for (let v = this.lo; v <= this.hi + 1e-9; v += 0.5) {
      const py = Math.round(y(v)) + 0.5;
      const special = Math.abs(v) < 1e-9 || Math.abs(v - 1) < 1e-9;
      ctx.strokeStyle = special ? "rgba(132, 176, 255, 0.32)" : INK.hairline;
      ctx.setLineDash([]);
      if (Math.abs(v - 1) < 1e-9) {
        ctx.strokeStyle = "rgba(74, 222, 128, 0.6)";
        ctx.setLineDash([5, 4]);
      }
      ctx.beginPath();
      ctx.moveTo(PAD.left, py);
      ctx.lineTo(right, py);
      ctx.stroke();
      text(ctx, fmt(v, 1).replace(".0", ""), PAD.left - 6, py, special ? INK.dim : INK.faint, "right");
    }
    ctx.setLineDash([]);

    // time axis
    const step = niceStep(this.minutes);
    for (let m = 0; m <= this.minutes + 1e-9; m += step) {
      const px = Math.round(x(m)) + 0.5;
      ctx.strokeStyle = INK.hairline;
      ctx.beginPath();
      ctx.moveTo(px, bottom);
      ctx.lineTo(px, bottom + 4);
      ctx.stroke();
      text(ctx, `${m}`, px, bottom + 11, INK.faint, "center");
    }
    text(ctx, "minutes of simulated time", right, bottom + 24, INK.faint, "right");
    ctx.strokeStyle = INK.hairline;
    ctx.strokeRect(PAD.left + 0.5, PAD.top + 0.5, right - PAD.left - 1, bottom - PAD.top - 1);

    // events: a line through the plot and a label in the band above, in two rows
    const lastX = [-1e9, -1e9];
    this.marks.forEach(([minute, label], i) => {
      const name = markLabel(label, i);
      if (!name || minute > this.minutes) return;
      const px = Math.round(x(minute)) + 0.5;
      ctx.strokeStyle = INK.event;
      ctx.globalAlpha = 0.5;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(px, PAD.top - 4);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      const width = ctx.measureText(name).width;
      const row = px > lastX[0] + 6 ? 0 : px > lastX[1] + 6 ? 1 : -1;
      if (row < 0) return;
      const left = px + width + 3 > right ? px - width - 3 : px + 3;
      text(ctx, name, left, 7 + row * 11, INK.event, "left");
      lastX[row] = left + width;
    });

    // curves: comparisons first, this brain on top
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.left, PAD.top - 1, right - PAD.left, bottom - PAD.top + 2);
    ctx.clip();
    const ordered = [...this.series.filter((s) => !s.main), ...this.series.filter((s) => s.main)];
    for (const s of ordered) {
      if (s.main) path(ctx, s.curve, x, y, s.color, 1, 0.35, null);
      path(ctx, s.smooth, x, y, s.color, s.main ? 2.2 : 1.6, s.main ? 1 : 0.9, s.dash);
    }
    if (this.hover !== null) {
      const px = Math.round(x((this.hover + 0.5) * BIN_MINUTES)) + 0.5;
      ctx.strokeStyle = "rgba(231, 238, 251, 0.35)";
      ctx.beginPath();
      ctx.moveTo(px, PAD.top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      for (const s of ordered) {
        const v = s.curve[this.hover];
        if (v === null || v === undefined) continue;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(px, y(v), s.main ? 3.5 : 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
    // the two reference lines, labelled on top of the curves
    ctx.font = "10.5px system-ui, sans-serif";
    pill(ctx, "1 = expert", PAD.left + 6, y(1), INK.good);
    pill(ctx, "0 = doing nothing", PAD.left + 6, y(0), INK.dim);
  }

  move(e) {
    const rect = this.canvas.getBoundingClientRect();
    const { w, x } = this.geometry();
    const px = e.clientX - rect.left;
    if (px < PAD.left || px > w - PAD.right || !this.series.length) {
      this.hover = null;
      this.tip.hidden = true;
      this.draw();
      return;
    }
    const minute = ((px - PAD.left) / (w - PAD.left - PAD.right)) * this.minutes;
    const longest = Math.max(...this.series.map((s) => s.curve.length));
    this.hover = Math.max(0, Math.min(longest - 1, Math.floor(minute / BIN_MINUTES)));
    const t0 = this.hover * BIN_MINUTES;
    const rows = this.series
      .map((s) => {
        const v = s.curve[this.hover];
        const m = s.smooth[this.hover];
        const value = v === null || v === undefined ? "–" : fmt(v);
        const avg = m === null || m === undefined ? "" : `<small>1-min avg ${fmt(m)}</small>`;
        return `<li><i style="background:${s.color}"></i><span>${s.label}</span><b>${value}</b>${avg}</li>`;
      })
      .join("");
    this.tip.innerHTML = `<header>${clock(t0)}–${clock(t0 + BIN_MINUTES)} min</header><ul>${rows}</ul>`;
    this.tip.hidden = false;
    const tipW = this.tip.offsetWidth;
    const at = x(t0);
    this.tip.style.left = `${at + 14 + tipW > w ? at - tipW - 14 : at + 14}px`;
    this.tip.style.top = `${PAD.top + 4}px`;
    this.draw();
  }
}

function path(ctx, values, x, y, color, width, alpha, dash) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.globalAlpha = alpha;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  ctx.setLineDash(dash || []);
  ctx.beginPath();
  let pen = false;
  values.forEach((v, i) => {
    if (v === null || v === undefined || !Number.isFinite(v)) {
      pen = false;
      return;
    }
    const px = x((i + 0.5) * BIN_MINUTES);
    const py = y(v);
    if (pen) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
    pen = true;
  });
  ctx.stroke();
  ctx.restore();
}

function pill(ctx, s, x, y, color) {
  const width = ctx.measureText(s).width;
  ctx.fillStyle = "rgba(4, 10, 22, 0.8)";
  ctx.fillRect(x - 3, y - 7, width + 6, 14);
  text(ctx, s, x, y, color, "left");
}

function text(ctx, s, x, y, color, align) {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(s, x, y);
}
