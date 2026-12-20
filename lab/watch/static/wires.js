// What the brain receives and sends: one bar per element, grouped by port.

import { COLORS } from "./worlds.js";

const PAD = 16;
const HEAD = 20; // port name row
const BARS = 38; // bar row
const GAP = 12; // between ports
const SECTION = 26; // "senses" / "commands" heading
const CHANNELS = ["74, 222, 128", "255, 107, 107", "141, 157, 186"]; // eye: green, red, wall

export function wiresHeight(wires) {
  const ports = wires.sensors.length + wires.motors.length;
  return 2 * SECTION + ports * (HEAD + BARS + GAP) + 8;
}

function heading(ctx, text, y, w) {
  ctx.fillStyle = COLORS.dim;
  ctx.font = "600 10.5px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text.toUpperCase().split("").join(String.fromCharCode(8202)), PAD, y + SECTION / 2 + 2);
  ctx.strokeStyle = COLORS.hairline;
  ctx.beginPath();
  ctx.moveTo(PAD + 80, y + SECTION / 2 + 2.5);
  ctx.lineTo(w - PAD, y + SECTION / 2 + 2.5);
  ctx.stroke();
}

function portHead(ctx, port, y, w, flags) {
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.font = "600 12px ui-monospace, 'SF Mono', Menlo, monospace";
  ctx.fillStyle = COLORS.text;
  ctx.fillText(port.alias, PAD, y + HEAD / 2);
  const aliasWidth = ctx.measureText(port.alias).width;
  ctx.font = "11.5px system-ui, sans-serif";
  ctx.fillStyle = COLORS.faint;
  ctx.fillText(`${port.name} · ${port.size}`, PAD + aliasWidth + 8, y + HEAD / 2);
  ctx.textAlign = "right";
  let x = w - PAD;
  for (const [text, color] of flags) {
    ctx.fillStyle = color;
    ctx.fillText(text, x, y + HEAD / 2);
    x -= ctx.measureText(text).width + 10;
  }
}

function bars(ctx, port, y, w, color, marks) {
  const n = port.values?.length || port.size;
  const slot = Math.min(30, (w - 2 * PAD) / n);
  const barW = Math.max(1, slot - (slot > 12 ? 6 : slot > 5 ? 2 : 1));
  const mid = y + BARS / 2;
  const half = BARS / 2 - 2;
  ctx.fillStyle = "rgba(2, 6, 15, 0.45)";
  ctx.fillRect(PAD, y, slot * n, BARS);
  ctx.strokeStyle = COLORS.hairline;
  ctx.beginPath();
  ctx.moveTo(PAD, mid + 0.5);
  ctx.lineTo(PAD + slot * n, mid + 0.5);
  ctx.stroke();
  const values = port.values;
  if (!values) {
    ctx.fillStyle = COLORS.danger;
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("no valid command: the body gets zero", PAD + slot * n + 8 > w - 150 ? PAD + 6 : PAD + slot * n + 8, mid);
  }
  for (let i = 0; i < n; i++) {
    const x = PAD + i * slot + (slot - barW) / 2;
    if (values) {
      const v = values[i];
      const c = Math.max(-1, Math.min(1, v));
      const fill = port.modality === "image" ? `rgb(${CHANNELS[i % 3]})` : color;
      ctx.fillStyle = fill;
      if (c >= 0) ctx.fillRect(x, mid - c * half, barW, Math.max(1, c * half));
      else ctx.fillRect(x, mid, barW, Math.max(1, -c * half));
      if (Math.abs(v) > 1) {
        // beyond the scale: a cap at the end
        ctx.fillStyle = COLORS.text;
        ctx.fillRect(x, v > 0 ? y : y + BARS - 2, barW, 2);
      }
    }
    for (const [key, markColor] of marks) {
      const m = port[key];
      if (!m) continue;
      const c = Math.max(-1, Math.min(1, m[i]));
      ctx.fillStyle = markColor;
      ctx.fillRect(PAD + i * slot, Math.round(mid - c * half) - 1, slot, 2);
    }
  }
}

export function drawWires(ctx, w, wires) {
  const h = wiresHeight(wires);
  ctx.clearRect(0, 0, w, h);
  let y = 0;
  heading(ctx, "senses", y, w);
  y += SECTION;
  for (const port of wires.sensors) {
    const flags = port.failed ? [["failed", COLORS.danger]] : [];
    if (port.summary && !port.failed) flags.push([port.summary, COLORS.dim]);
    portHead(ctx, port, y, w, flags);
    bars(ctx, port, y + HEAD, w, port.failed ? COLORS.faint : COLORS.accent, [["prediction", "#f4f9ff"]]);
    y += HEAD + BARS + GAP;
  }
  heading(ctx, "commands", y, w);
  y += SECTION;
  for (const port of wires.motors) {
    const flags = [];
    if (port.flipped) flags.push(["flipped", COLORS.inh]);
    if (port.swapped) flags.push(["swapped", COLORS.inh]);
    portHead(ctx, port, y, w, flags);
    bars(ctx, port, y + HEAD, w, COLORS.spike, [["expert", COLORS.good]]);
    y += HEAD + BARS + GAP;
  }
}
