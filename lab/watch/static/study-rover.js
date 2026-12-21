// The rover is driven exclusively by measured 20 ms poses. Camera and scale are shared.
const paths = ["fixed", "learned"];
const names = { fixed: "Fixed history", learned: "Learned memory" };

function mapPoses(tapes) {
  const all = [...tapes.fixed, ...tapes.learned, [0, 0]];
  const bounds = (i) => [Math.min(...all.map((p) => p[i])), Math.max(...all.map((p) => p[i]))];
  const [x0, x1] = bounds(0),
    [y0, y1] = bounds(1);
  const scale = Math.min(544 / Math.max(1, x1 - x0), 284 / Math.max(0.7, y1 - y0));
  const transform = ([x, y, angle]) => [
    (320 + (x - (x0 + x1) / 2) * scale).toFixed(2),
    (174 - (y - (y0 + y1) / 2) * scale).toFixed(2),
    ((-angle * 180) / Math.PI).toFixed(2),
    Math.hypot(x, y).toFixed(2),
  ];
  return {
    scale,
    goal: transform([0, 0, 0]),
    fixed: tapes.fixed.map(transform),
    learned: tapes.learned.map(transform),
  };
}
const roverMarker = ([x, y, a]) => `translate(${x},${y}) rotate(${a})`;
const line = (points, n) =>
  points
    .slice(0, n + 1)
    .map(([x, y]) => x + "," + y)
    .join(" ");
const label = (n, ms) => ((n * ms) / 1000).toFixed(2) + " s";

export function roverState(replay, filters) {
  const updates = filters.updates === "frozen" ? "frozen" : "slow";
  const visit = /^[1-6]$/.test(filters.visit) ? +filters.visit : 1;
  const fixed = replay.cases["fixed_" + updates][visit - 1],
    learned = replay.cases["learned_" + updates][visit - 1];
  const max = fixed.pose.length - 1;
  const frame = /^(0|[1-9]\d*)$/.test(filters.frame) && +filters.frame <= max ? +filters.frame : max;
  const map = mapPoses({ fixed: fixed.pose, learned: learned.pose });
  return { updates, visit, frame, max, map, ms: replay.step_ms, fixed: fixed.summary, learned: learned.summary };
}

export function roverPlot({ map, frame, max, ms }) {
  const [x, y] = map.goal;
  const grid = map.scale * 0.25;
  const trace = paths
    .map((k) => {
      const points = map[k],
        [x0, y0] = points[0];
      return `<g class="drive-${k}">
      <polyline class="ghost" points="${line(points, max)}"/>
      <polyline id="trail-${k}" points="${line(points, frame)}"/>
      <circle cx="${x0}" cy="${y0}" r="5" stroke="currentColor" stroke-width="2" fill="white"/>
    </g>`;
    })
    .join("");
  const robots = paths
    .map(
      (k) => `<g id="robot-${k}" class="drive-${k}" transform="${roverMarker(map[k][frame])}">
    <rect x="-9" y="-12" width="17" height="6" rx="2" fill="#334845"/>
    <rect x="-9" y="6" width="17" height="6" rx="2" fill="#334845"/>
    <path d="M-11 -7H4L14 0L4 7H-11Z" fill="currentColor" stroke="white" stroke-width="1.6"/>
    <circle cx="3" cy="0" r="2.5" fill="#fff"/></g>`,
    )
    .join("");
  return `<div class="drive-legend">
    ${paths.map((k) => `<span class="drive-${k}">${names[k]} <b id="range-${k}">${map[k][frame][3]} m</b></span>`).join("")}
  </div>
  <svg class="rover-map" viewBox="0 0 640 360" role="img" aria-label="Rover paths relative to their goal. The two markers show recorded positions and heading.">
    <defs><pattern id="cells" x="${x}" y="${y}" width="${grid}" height="${grid}" patternUnits="userSpaceOnUse"><path d="M0 ${grid}V0H${grid}" fill="none" stroke="#d7e4dc" stroke-width="1.4"/></pattern></defs>
    <rect width="640" height="360" fill="url(#cells)"/>
    <g transform="translate(${x},${y})" fill="none" stroke="#394b47" stroke-width="2">
      <circle r="16" stroke-dasharray="3 4"/><circle r="7"/>
      <text class="goal-label" x="0" y="-24" text-anchor="middle" stroke="none" fill="#394b47" font-size="17">Goal</text>
    </g>
    ${trace}${robots}
    <path d="M15 337v6h${grid}v-6" stroke="#334845" fill="none" stroke-width="2.5"/>
    <text x="${grid + 24}" y="348" fill="#334845" font-size="15">25 cm</text>
  </svg>
  <div class="drive-controls"><button type="button" class="button" id="play-rover">${frame === max ? "Replay" : "Play"}</button>
    <input id="frame" data-filter="frame" type="range" min="0" max="${max}" value="${frame}" aria-label="Time in visit" aria-valuetext="${label(frame, ms)}"/>
    <output id="elapsed" for="frame">${label(frame, ms)}</output>
  </div>`;
}

export function mountRover(state, remember) {
  const { map, ms, max } = state;
  const get = (id) => document.getElementById(id);
  const play = get("play-rover"),
    slider = get("frame"),
    clock = get("elapsed");
  let request = null,
    zero;
  const update = (n) => {
    slider.value = n;
    clock.textContent = label(n, ms);
    slider.setAttribute("aria-valuetext", clock.textContent);
    for (const k of paths) {
      get("robot-" + k).setAttribute("transform", roverMarker(map[k][n]));
      get("trail-" + k).setAttribute("points", line(map[k], n));
      get("range-" + k).textContent = map[k][n][3] + " m";
    }
  };
  function stop() {
    if (request !== null) cancelAnimationFrame(request);
    request = null;
    play.textContent = +slider.value === max ? "Replay" : "Play";
  }
  function advanceRover(now) {
    const n = Math.min(max, Math.max(0, Math.floor((now - zero) / ms)));
    if (n !== +slider.value) update(n);
    if (n < max) request = requestAnimationFrame(advanceRover);
    else {
      stop();
      remember(n);
    }
  }
  play.addEventListener("click", () => {
    if (request !== null) {
      stop();
      remember(+slider.value);
      return;
    }
    if (+slider.value === max) update(0);
    zero = performance.now() - ms * +slider.value;
    play.textContent = "Pause";
    request = requestAnimationFrame(advanceRover);
  });
  slider.addEventListener("input", () => {
    stop();
    update(+slider.value);
  });
  return stop;
}
