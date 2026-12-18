// The scrolling charts under the 3D view: spike raster, population rate and
// the membrane potential of the selected neuron. All three share one time
// window that ends at "now" on the right edge.

export const MAX_WINDOW = 2000; // ms of history kept, and the largest window shown

const SPIKE_CAPACITY = 1 << 19;
const TRACE_CAPACITY = 1 << 16;
const BIN_CAPACITY = 4096; // 1 ms bins, must cover MAX_WINDOW
const PROBE_SPIKE_CAPACITY = 1024;

const EXC = "#35a2f4";
const INH = "#f0508f";
const SPIKE = "#ffb24a";
const INK = "#8d9dba";
const GRID = "rgba(132, 176, 255, 0.13)";
const AXIS = "rgba(132, 176, 255, 0.3)";
// Raster dots are written straight into pixels: 0xAABBGGRR
const EXC_PIXEL = 0xfff4a235;
const INH_PIXEL = 0xff8f50f0;

// A canvas kept at device resolution, with a plot rectangle inside it
// (all coordinates in device pixels).
class Plot {
  constructor(canvas, bottomBand = 0, gutter = 36) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bottomBand = bottomBand;
    this.gutter = gutter; // CSS pixels left of the plot, for the y labels
    new ResizeObserver(() => this.fit()).observe(canvas);
    this.fit();
  }

  fit() {
    const dpr = window.devicePixelRatio || 1;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    this.canvas.height = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    this.left = Math.round(this.gutter * dpr);
    this.right = this.canvas.width - Math.round(6 * dpr);
    this.top = Math.round(17 * dpr); // room for the label above the plot
    this.bottom = this.canvas.height - Math.round(this.bottomBand * dpr);
    this.width = Math.max(1, this.right - this.left);
    this.height = Math.max(1, this.bottom - this.top);
  }

  begin() {
    const { ctx, dpr } = this;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.font = `${10.5 * dpr}px system-ui, sans-serif`;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
  }

  hairline(x0, y0, x1, y1, style) {
    const { ctx } = this;
    ctx.strokeStyle = style;
    ctx.lineWidth = Math.max(1, Math.round(this.dpr));
    const snap = (ctx.lineWidth % 2) / 2;
    ctx.beginPath();
    ctx.moveTo(Math.round(x0) + (x0 === x1 ? snap : 0), Math.round(y0) + (y0 === y1 ? snap : 0));
    ctx.lineTo(Math.round(x1) + (x0 === x1 ? snap : 0), Math.round(y1) + (y0 === y1 ? snap : 0));
    ctx.stroke();
  }

  text(label, x, y, align = "left", baseline = "middle") {
    const { ctx } = this;
    ctx.fillStyle = INK;
    ctx.textAlign = align;
    ctx.textBaseline = baseline;
    ctx.fillText(label, x, y);
  }
}

function niceStep(rough) {
  const power = 10 ** Math.floor(Math.log10(rough));
  const fraction = rough / power;
  return (fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10) * power;
}

export class Charts {
  constructor({ raster, rate, trace }) {
    this.raster = new Plot(raster);
    this.rate = new Plot(rate, 17);
    this.trace = new Plot(trace, 17, 84);

    this.spikeTime = new Float64Array(SPIKE_CAPACITY);
    this.spikeNeuron = new Uint16Array(SPIKE_CAPACITY);
    this.bins = [new Uint16Array(BIN_CAPACITY), new Uint16Array(BIN_CAPACITY)]; // exc, inh
    this.traceTime = new Float64Array(TRACE_CAPACITY);
    this.traceValue = new Float32Array(TRACE_CAPACITY);
    this.probeSpikes = new Float64Array(PROBE_SPIKE_CAPACITY);

    this.topology = null;
    this.probe = null;
    this.hover = null; // { plot: "raster" | "rate" | "trace", x, y } in CSS pixels
    this.rateMax = 20;
    this.traceLow = null;
    this.reset();
  }

  setTopology(topology) {
    this.topology = topology;
    this.reset();
  }

  reset() {
    this.spikeHead = 0; // next write position; the buffer is a ring
    this.spikeCount = 0;
    this.bins[0].fill(0);
    this.bins[1].fill(0);
    this.latestBin = -1;
    this.origin = null; // simulated time at which this history starts
    this.clearTrace();
  }

  clearTrace() {
    this.traceHead = 0;
    this.traceCount = 0;
    this.probeSpikeHead = 0;
    this.probeSpikeCount = 0;
    this.traceLow = null;
  }

  setProbe(neuron) {
    this.probe = neuron;
    this.clearTrace();
  }

  // Spikes must arrive in time order.
  addSpike(neuron, t) {
    this.spikeTime[this.spikeHead] = t;
    this.spikeNeuron[this.spikeHead] = neuron;
    this.spikeHead = (this.spikeHead + 1) % SPIKE_CAPACITY;
    this.spikeCount = Math.min(this.spikeCount + 1, SPIKE_CAPACITY);

    const bin = Math.floor(t);
    this._openBins(bin);
    this.bins[this.topology.inhibitory[neuron]][bin % BIN_CAPACITY]++;

    if (neuron === this.probe) {
      this.probeSpikes[this.probeSpikeHead] = t;
      this.probeSpikeHead = (this.probeSpikeHead + 1) % PROBE_SPIKE_CAPACITY;
      this.probeSpikeCount = Math.min(this.probeSpikeCount + 1, PROBE_SPIKE_CAPACITY);
    }
  }

  // Zero the ring slots of every bin between the last one written and `bin`.
  _openBins(bin) {
    if (bin <= this.latestBin) return;
    const first = Math.max(this.latestBin + 1, bin - BIN_CAPACITY + 1);
    for (let b = first; b <= bin; b++) {
      this.bins[0][b % BIN_CAPACITY] = 0;
      this.bins[1][b % BIN_CAPACITY] = 0;
    }
    this.latestBin = bin;
  }

  // Potential of the probed neuron after each step of a batch ending at time t.
  addTrace(t, dt, samples) {
    for (let k = 0; k < samples.length; k++) {
      this.traceTime[this.traceHead] = t - (samples.length - 1 - k) * dt;
      this.traceValue[this.traceHead] = samples[k];
      this.traceHead = (this.traceHead + 1) % TRACE_CAPACITY;
    }
    this.traceCount = Math.min(this.traceCount + samples.length, TRACE_CAPACITY);
  }

  // Mean rate (Hz per neuron) of excitatory and inhibitory cells over the
  // last `span` ms before `now`.
  meanRate(now, span) {
    if (!this.topology) return 0;
    const last = Math.floor(now) - 1; // newest complete bin
    const first = Math.max(Math.ceil(this.origin ?? now), last - Math.round(span) + 1);
    if (last < first) return 0;
    let count = 0;
    for (let b = first; b <= Math.min(last, this.latestBin); b++) {
      count += this.bins[0][b % BIN_CAPACITY] + this.bins[1][b % BIN_CAPACITY];
    }
    return count / this.topology.n / ((last - first + 1) / 1000);
  }

  // Draw everything for the window [now - span, now]. Returns what is under
  // the pointer (for the tooltip), or null.
  draw(now, span, params) {
    if (!this.topology) return null;
    const start = now - span;
    this.origin ??= now;
    this._openBins(Math.floor(now));

    const hoverPlot = this.hover && this[this.hover.plot];
    let hoverTime = null;
    if (hoverPlot) {
      const fraction = (this.hover.x * hoverPlot.dpr - hoverPlot.left) / hoverPlot.width;
      if (fraction >= 0 && fraction <= 1) hoverTime = start + fraction * span;
    }
    const info = hoverTime === null ? null : { plot: this.hover.plot, time: hoverTime };

    this._drawRaster(start, span, hoverTime, info);
    this._drawRate(start, span, now, hoverTime, info);
    this._drawTrace(start, span, now, params, hoverTime, info);
    return info;
  }

  _crosshair(plot, start, span, time) {
    if (time === null) return;
    const x = plot.left + ((time - start) / span) * plot.width;
    plot.hairline(x, plot.top, x, plot.bottom, "rgba(231, 238, 251, 0.45)");
  }

  _drawRaster(start, span, hoverTime, info) {
    const plot = this.raster;
    const { ctx, width, height } = plot;
    const { n, rank, inhibitory, order } = this.topology;
    plot.begin();

    if (!this.image || this.image.width !== width || this.image.height !== height) {
      this.image = ctx.createImageData(width, height);
      this.pixels = new Uint32Array(this.image.data.buffer);
    }
    const pixels = this.pixels;
    pixels.fill(0);

    const dot = Math.max(1, Math.round(plot.dpr * 1.2));
    const xScale = (width - dot) / span;
    const yScale = (height - dot) / n;
    // Newest first, until we leave the window. Inhibitory spikes are the
    // sparser series, so they win where dots overlap.
    for (let k = 1; k <= this.spikeCount; k++) {
      const at = (this.spikeHead - k + SPIKE_CAPACITY) % SPIKE_CAPACITY;
      const t = this.spikeTime[at];
      if (t < start) break;
      const neuron = this.spikeNeuron[at];
      const inh = inhibitory[neuron];
      const x = Math.floor((t - start) * xScale);
      const y = Math.floor(rank[neuron] * yScale);
      for (let dy = 0; dy < dot; dy++) {
        const row = (y + dy) * width + x;
        for (let dx = 0; dx < dot; dx++) {
          if (inh) pixels[row + dx] = INH_PIXEL;
          else if (pixels[row + dx] !== INH_PIXEL) pixels[row + dx] = EXC_PIXEL;
        }
      }
    }
    ctx.putImageData(this.image, plot.left, plot.top);

    plot.hairline(plot.left, plot.bottom, plot.right, plot.bottom, GRID);
    this._crosshair(plot, start, span, hoverTime);

    if (info && info.plot === "raster") {
      const row = Math.floor(((this.hover.y * plot.dpr - plot.top) / height) * n);
      if (row >= 0 && row < n) {
        info.neuron = order[row];
        const y = plot.top + ((row + 0.5) / n) * height;
        plot.hairline(plot.left, y, plot.right, y, "rgba(231, 238, 251, 0.3)");
      }
    }
  }

  _drawRate(start, span, now, hoverTime, info) {
    const plot = this.rate;
    const { ctx, dpr } = plot;
    const { n, nInhibitory } = this.topology;
    plot.begin();

    // Group 1 ms bins so that roughly 110 points span the window. Groups are
    // aligned to absolute time so the curve does not wobble while scrolling.
    const group = Math.max(1, Math.ceil(span / 110));
    const firstGroup = Math.floor(start / group);
    const lastGroup = Math.floor(now / group) - 1; // newest complete group
    const sizes = [n - nInhibitory, nInhibitory];
    const series = [[], []];
    let peak = 0;
    for (let g = Math.max(firstGroup, 0); g <= lastGroup; g++) {
      for (let kind = 0; kind < 2; kind++) {
        let count = 0;
        for (let b = g * group; b < (g + 1) * group; b++) {
          if (b <= this.latestBin && b > this.latestBin - BIN_CAPACITY) {
            count += this.bins[kind][b % BIN_CAPACITY];
          }
        }
        const hz = sizes[kind] ? count / sizes[kind] / (group / 1000) : 0;
        series[kind].push(hz);
        peak = Math.max(peak, hz);
      }
    }

    // Ease the y range so it does not jump on every burst.
    const target = Math.max(peak * 1.15, 10);
    this.rateMax += (target - this.rateMax) * (target > this.rateMax ? 0.25 : 0.03);
    const yOf = (hz) => plot.bottom - (Math.min(hz, this.rateMax) / this.rateMax) * plot.height;
    const xOf = (g) => plot.left + (((g + 0.5) * group - start) / span) * plot.width;

    const step = niceStep(this.rateMax / 2.4);
    for (let tick = 0; tick <= this.rateMax; tick += step) {
      plot.hairline(plot.left, yOf(tick), plot.right, yOf(tick), tick === 0 ? AXIS : GRID);
      plot.text(String(tick), plot.left - 6 * dpr, yOf(tick), "right");
    }
    this._timeAxis(plot, start, span);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.left, plot.top - 2 * dpr, plot.width, plot.height + 4 * dpr);
    ctx.clip();
    [EXC, INH].forEach((style, kind) => {
      ctx.strokeStyle = style;
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      series[kind].forEach((hz, k) => {
        const g = Math.max(firstGroup, 0) + k;
        if (k === 0) ctx.moveTo(xOf(g), yOf(hz));
        else ctx.lineTo(xOf(g), yOf(hz));
      });
      ctx.stroke();
    });
    ctx.restore();

    this._crosshair(plot, start, span, hoverTime);
    if (info) {
      const k = Math.floor(hoverTime / group) - Math.max(firstGroup, 0);
      if (k >= 0 && k < series[0].length) info.rates = [series[0][k], series[1][k]];
    }
  }

  _timeAxis(plot, start, span) {
    const step = niceStep(span / 5);
    const end = start + span;
    for (let tick = Math.max(0, Math.ceil(start / step) * step); tick <= end; tick += step) {
      const x = plot.left + ((tick - start) / span) * plot.width;
      plot.hairline(x, plot.bottom, x, plot.bottom + 3 * plot.dpr, AXIS);
      const edge = x - plot.left < 14 * plot.dpr ? "left" : plot.right - x < 22 * plot.dpr ? "right" : "center";
      const unit = tick + step > end ? " ms" : ""; // the last tick names the unit
      plot.text(tick.toLocaleString("en-US") + unit, x, plot.bottom + 5 * plot.dpr, edge, "top");
    }
  }

  _drawTrace(start, span, now, params, hoverTime, info) {
    const plot = this.trace;
    const { ctx, dpr, width } = plot;
    plot.begin();
    if (this.probe === null) return;

    // Min and max of the samples falling on each pixel column.
    const low = new Float32Array(width).fill(Infinity);
    const high = new Float32Array(width).fill(-Infinity);
    let lowest = Infinity;
    let hoverValue = null;
    let hoverGap = Infinity;
    for (let k = 1; k <= this.traceCount; k++) {
      const at = (this.traceHead - k + TRACE_CAPACITY) % TRACE_CAPACITY;
      const t = this.traceTime[at];
      if (t > now) continue; // received but not shown yet
      if (t < start) break;
      const v = this.traceValue[at];
      const column = Math.min(width - 1, Math.floor(((t - start) / span) * width));
      if (v < low[column]) low[column] = v;
      if (v > high[column]) high[column] = v;
      if (v < lowest) lowest = v;
      if (hoverTime !== null && Math.abs(t - hoverTime) < hoverGap) {
        hoverGap = Math.abs(t - hoverTime);
        hoverValue = v;
      }
    }

    // y range: from a little under the lowest potential in view up to some
    // headroom above the threshold, where the spike marks go.
    const floorTarget = Math.min(params.v_reset, params.v_rest, lowest) - 2;
    this.traceLow = this.traceLow === null ? floorTarget : this.traceLow + (floorTarget - this.traceLow) * 0.08;
    const bottomValue = this.traceLow;
    const topValue = params.v_threshold + 0.22 * (params.v_threshold - bottomValue);
    const yOf = (v) => plot.bottom - ((v - bottomValue) / (topValue - bottomValue)) * plot.height;

    // The three levels that matter are the y axis.
    const levels = [
      ["threshold", params.v_threshold],
      ["rest", params.v_rest],
      ["reset", params.v_reset],
    ];
    let lastLabelY = -Infinity;
    for (const [name, value] of levels) {
      const y = yOf(value);
      if (y < plot.top || y > plot.bottom) continue;
      plot.hairline(plot.left, y, plot.right, y, name === "threshold" ? AXIS : GRID);
      if (y - lastLabelY < 12 * dpr) continue; // too close to the label above
      lastLabelY = y;
      plot.text(`${name} ${String(value).replace("-", "−")}`, plot.left - 6 * dpr, y, "right");
    }
    this._timeAxis(plot, start, span);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.left, plot.top, plot.width, plot.height);
    ctx.clip();

    // Spikes: the model resets the potential at threshold, so mark the spike itself.
    ctx.strokeStyle = SPIKE;
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    for (let k = 1; k <= this.probeSpikeCount; k++) {
      const t = this.probeSpikes[(this.probeSpikeHead - k + PROBE_SPIKE_CAPACITY) % PROBE_SPIKE_CAPACITY];
      if (t < start) break;
      const x = plot.left + ((t - start) / span) * plot.width;
      ctx.moveTo(x, yOf(params.v_threshold));
      ctx.lineTo(x, plot.top + 3 * dpr);
    }
    ctx.stroke();

    ctx.strokeStyle = this.topology.inhibitory[this.probe] ? INH : EXC;
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    let drawing = false;
    for (let column = 0; column < width; column++) {
      if (high[column] === -Infinity) continue;
      const x = plot.left + column + 0.5;
      if (!drawing) ctx.moveTo(x, yOf(high[column]));
      else ctx.lineTo(x, yOf(high[column]));
      if (low[column] !== high[column]) ctx.lineTo(x, yOf(low[column]));
      drawing = true;
    }
    ctx.stroke();
    ctx.restore();

    this._crosshair(plot, start, span, hoverTime);
    if (info && hoverValue !== null && hoverGap < span / 50) info.potential = hoverValue;
  }
}
