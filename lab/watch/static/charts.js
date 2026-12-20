// Valence and performance over simulated time, with events marked on the time axis.

import { COLORS } from "./worlds.js";

const LEFT = 46;
const RIGHT = 12;
const MARKS = 30; // band at the top for event labels
const BOTTOM = 18; // time labels
const SPLIT = 10; // gap between the two plots
const PERF_RANGE = [-0.5, 1.25];

const EVENT_COLORS = {
  fault: COLORS.inh,
  world: COLORS.spike,
  body: COLORS.accent,
  driver: COLORS.good,
  info: COLORS.faint,
};

function clock(t) {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return m >= 60 ? `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
}

function niceStep(span) {
  for (const step of [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200]) {
    if (span / step <= 8) return step;
  }
  return 14400;
}

function line(ctx, points, index, x, y, lo, hi, color, dashed) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = dashed ? 1.2 : 1.8;
  ctx.lineJoin = "round";
  if (dashed) ctx.setLineDash([4, 3]);
  ctx.beginPath();
  let pen = false;
  for (const p of points) {
    const v = p[index];
    if (v === null || v === undefined) {
      pen = false;
      continue;
    }
    const px = x(p[0]);
    const py = y(Math.max(lo, Math.min(hi, v)));
    if (pen) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
    pen = true;
  }
  ctx.stroke();
  ctx.restore();
}

function title(ctx, text, x, y) {
  ctx.font = "10.5px system-ui, sans-serif";
  const width = ctx.measureText(text).width;
  ctx.fillStyle = "rgba(4, 10, 22, 0.85)";
  ctx.fillRect(x - 4, y - 7, width + 8, 14);
  axisLabel(ctx, text, x, y, COLORS.dim, "left");
}

function axisLabel(ctx, text, x, y, color = COLORS.faint, align = "right") {
  ctx.fillStyle = color;
  ctx.font = "10.5px system-ui, sans-serif";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
}

// `points`: [t, body valence, expert valence, floor valence, performance]
export function drawChart(ctx, w, h, points, events, now, span) {
  ctx.clearRect(0, 0, w, h);
  const t1 = span ? Math.max(now, span) : Math.max(now, 60);
  const t0 = span ? t1 - span : 0;
  const x = (t) => LEFT + ((t - t0) / (t1 - t0)) * (w - LEFT - RIGHT);
  const plotH = (h - MARKS - BOTTOM - SPLIT) / 2;
  const top1 = MARKS;
  const top2 = MARKS + plotH + SPLIT;
  const y1 = (v) => top1 + ((1 - v) / 2) * plotH;
  const y2 = (v) => top2 + ((PERF_RANGE[1] - v) / (PERF_RANGE[1] - PERF_RANGE[0])) * plotH;
  const visible = points.filter((p) => p[0] >= t0 - 1);

  // expert-driven stretches, shaded
  let since = null;
  const shade = (a, b) => {
    const xa = Math.max(LEFT, x(a));
    const xb = Math.min(w - RIGHT, x(b));
    if (xb <= xa) return;
    ctx.fillStyle = "rgba(74, 222, 128, 0.06)";
    ctx.fillRect(xa, top1, xb - xa, h - MARKS - BOTTOM);
  };
  for (const e of events) {
    if (e.kind === "driver" && e.label.startsWith("expert")) since = since ?? e.t;
    else if (e.kind === "driver" && since !== null) {
      shade(since, e.t);
      since = null;
    } else if (e.label.startsWith("new brain")) since = null;
  }
  if (since !== null) shade(since, now);

  // frames and grid
  ctx.strokeStyle = COLORS.hairline;
  ctx.lineWidth = 1;
  for (const [top, ticks, y] of [
    [top1, [-1, 0, 1], y1],
    [top2, [0, 1], y2],
  ]) {
    ctx.strokeRect(LEFT + 0.5, top + 0.5, w - LEFT - RIGHT - 1, plotH - 1);
    for (const v of ticks) {
      ctx.beginPath();
      ctx.moveTo(LEFT, Math.round(y(v)) + 0.5);
      ctx.lineTo(w - RIGHT, Math.round(y(v)) + 0.5);
      ctx.stroke();
    }
  }
  axisLabel(ctx, "+1", LEFT - 6, y1(1) + 6);
  axisLabel(ctx, "0", LEFT - 6, y1(0));
  axisLabel(ctx, "−1", LEFT - 6, y1(-1) - 6);
  axisLabel(ctx, "expert", LEFT - 6, y2(1));
  axisLabel(ctx, "floor", LEFT - 6, y2(0));

  // time axis
  const step = niceStep(t1 - t0);
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    axisLabel(ctx, clock(t), x(t), h - BOTTOM / 2, COLORS.faint, "center");
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(LEFT, 0, w - LEFT - RIGHT, h);
  ctx.clip();
  line(ctx, visible, 3, x, y1, -1, 1, COLORS.faint, true);
  line(ctx, visible, 2, x, y1, -1, 1, COLORS.good, true);
  line(ctx, visible, 1, x, y1, -1, 1, COLORS.accent, false);
  line(ctx, visible, 4, x, y2, PERF_RANGE[0], PERF_RANGE[1], COLORS.accent, false);

  // events: a line through both plots and a label in the band above, in two rows
  let lastX = [-1e9, -1e9];
  ctx.font = "10.5px system-ui, sans-serif";
  for (const e of events) {
    if (e.t < t0 || e.t > t1) continue;
    const ex = Math.round(x(e.t)) + 0.5;
    const color = EVENT_COLORS[e.kind] || COLORS.faint;
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    ctx.moveTo(ex, MARKS - 4);
    ctx.lineTo(ex, h - BOTTOM);
    ctx.stroke();
    ctx.globalAlpha = 1;
    const width = ctx.measureText(e.label).width;
    const row = ex > lastX[0] + 6 ? 0 : ex > lastX[1] + 6 ? 1 : -1;
    if (row < 0) continue;
    ctx.fillStyle = color;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(e.label, ex + 3, 7 + row * 12);
    lastX[row] = ex + width + 3;
  }
  ctx.restore();
  title(ctx, "valence, smoothed", LEFT + 8, top1 + 11);
  title(ctx, "performance over the last 30 s", LEFT + 8, top2 + 11);
}
