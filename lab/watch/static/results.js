// The results dashboard: every brain's bench results, the tree of branches, and a page
// per brain (#name). Everything is read from the server: research/tree.json for the
// official branches, research/results/*.json for the numbers, lab/README.md for the
// plain-word descriptions. Nothing here knows the list of scores, lives or metrics.

import { CurveChart, fmt } from "./curves.js";
import { markdown } from "./markdown.js";
import { pairedChanges, sameCohort } from "./run-comparison.js";

// Brain colours, given in a fixed order (tree order, then side experiments), so a brain
// has the same colour on every page. The reference brain is always grey.
const PALETTE = ["#5cc8ff", "#ffb24a", "#f0508f", "#b48cff", "#3fd6c6", "#e6d35a", "#ff8a5c", "#8aa8ff"];
const REFERENCE = "#8d9dba";
const DASHES = [null, [7, 4], [2, 3], [9, 3, 2, 3]];

const STATUS = {
  reference: "the zero line the others are measured against",
  running: "being built or measured right now",
  paused: "work stopped or deferred, with any existing measurements preserved",
  open: "built and measured; can go further",
  combined: "existing layers tested together",
  merged: "lives on in a child branch",
  closed: "dead end; the lesson is recorded",
  side: "a side experiment: no branch of the tree points to it",
};

const EXTRA_SCORES = { overall: "the mean of the eight standard scores" };

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const humanize = (s) => String(s).replace(/_/g, " ");
const cap = (s) => String(s).replace(/^./, (c) => c.toUpperCase());

let INDEX = null;
let ENTRIES = [];
const BY_KEY = new Map();
const FULL = new Map(); // result name -> promise of the full result file
let SCORE_KEYS = [];
let LIFE_KEYS = [];
const sortState = { "compare:scores": { key: "overall", dir: -1 }, "compare:lives": { key: "name", dir: 1 }, sides: { key: "overall", dir: -1 } };
let tableMode = "scores";
let resizeTree = null;

// ---------------------------------------------------------------- data

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
  return response.json();
}

function fullResult(name) {
  if (!name) return Promise.resolve(null);
  if (!FULL.has(name)) FULL.set(name, getJSON(`/api/results/${encodeURIComponent(name)}`).catch(() => null));
  return FULL.get(name);
}

function build(index) {
  ENTRIES = [];
  BY_KEY.clear();
  const used = new Set();
  for (const b of index.tree.branches || []) {
    const result = b.result && index.results[b.result] ? b.result : null;
    if (b.result) used.add(b.result);
    const key = String(b.name || b.id);
    if (BY_KEY.has(key)) continue;
    const entry = {
      key,
      official: true,
      id: String(b.id),
      parentId: b.parent === null || b.parent === undefined ? null : String(b.parent),
      name: b.name || String(b.id),
      title: b.title || "",
      status: b.status || "open",
      lesson: b.lesson || "",
      parts: b.parts || [],
      notes: b.notes || null,
      resultName: b.result || null,
      result,
      summary: result ? index.results[result] : null,
    };
    ENTRIES.push(entry);
    BY_KEY.set(key, entry);
  }
  for (const name of Object.keys(index.results).sort()) {
    if (used.has(name)) continue;
    const key = BY_KEY.has(name) ? `results/${name}` : name;
    const entry = {
      key,
      official: false,
      name,
      title: "",
      status: "side",
      lesson: "",
      notes: null,
      resultName: name,
      result: name,
      summary: index.results[name],
    };
    ENTRIES.push(entry);
    BY_KEY.set(key, entry);
  }
  const byId = new Map(ENTRIES.filter((e) => e.official).map((e) => [e.id, e]));
  let slot = 0;
  for (const e of ENTRIES) {
    e.parent = e.official && e.parentId ? byId.get(e.parentId) || null : null;
    if (!e.official) {
      const base = String(e.summary?.brain || "").split(":")[0];
      e.basedOn = ENTRIES.find((o) => o.official && o.name === base) || null;
    }
    e.color = e.status === "reference" ? REFERENCE : PALETTE[slot++ % PALETTE.length];
    e.spec = e.summary?.brain || e.name;
  }
  for (const e of ENTRIES) e.children = ENTRIES.filter((c) => c.parent === e);

  const scoreKeys = new Set(index.properties || []);
  const lifeKeys = new Set();
  for (const e of ENTRIES) {
    for (const k of Object.keys(e.summary?.scores || {})) scoreKeys.add(k);
    for (const k of Object.keys(e.summary?.lives || {})) lifeKeys.add(k);
  }
  scoreKeys.delete("overall");
  SCORE_KEYS = [...scoreKeys, "overall"];
  LIFE_KEYS = [...lifeKeys];
}

function scoreWords(key) {
  const text = INDEX.glossary.scores[key] || EXTRA_SCORES[key];
  return text ? text.replace(/^./, (c) => c.toUpperCase()) + "." : "";
}

function lifeWords(key) {
  const g = INDEX.glossary.lives[key];
  return g ? { happens: g.happens, shows: g.shows } : null;
}

function rankable(e) {
  const s = e.summary;
  return e.official && isNum(s?.scores?.overall) && s.scale === 1 && !s.partial?.overall && !s.legacy_memory;
}

function best() {
  const scored = ENTRIES.filter(rankable);
  return scored.sort((a, b) => b.summary.scores.overall - a.summary.scores.overall)[0] || null;
}

function scoreNote(s, key) {
  if (s?.partial?.[key]) return `Partial run. Missing ${s.partial[key].map(humanize).join(", ")}.`;
  if (s?.legacy_memory && (key === "memory" || key === "overall")) return "Uses the original 30-second memory test.";
  return "";
}

function lengthNote(scale) {
  if (!isNum(scale) || scale === 1) return "";
  return scale < 1 ? `${+(1 / scale).toFixed(1)}× shorter` : `${+scale.toFixed(1)}× longer`;
}

// What a life's metric means, in a few words. Unknown metrics get none.
function metricWords(life, key, legacy = false) {
  if (legacy && key.endsWith("kept")) return "original memory test, measured over the first 30 seconds after returning";
  const body = key.match(/^([a-z])_(trained|back|kept|held)$/);
  if (body) {
    const name = `body ${body[1].toUpperCase()}`;
    return {
      trained: `${name}, at the end of its first stay`,
      back: `${name}, first 30 s after coming back to it`,
      kept: `share of ${name} it still knew in the first 5 s after coming back (1 = all, 0 = like a newcomer)`,
      held: `${name}, seconds 5 to 30 after coming back, as a share of how good it was when it left`,
    }[body[2]];
  }
  const words = {
    learn: "average over the whole life, so early learning counts",
    final: life === "junk" ? "last 5 minutes, with the useless devices plugged in" : "last 5 minutes",
    before: "just before the change",
    after: "average from the change to the end of that part",
    after_final: "at the end, after the change",
    back: "first 30 s after the wiring is put back",
    kept: "share of the old skill there in the first 5 s after the wiring is put back (1 = all, 0 = like the first time)",
    held: "seconds 5 to 30 after the wiring is put back, as a share of how good it was before",
    gain: "share of the gap to the expert that the new sensor closed",
    visible: "last 10 minutes, all the time",
    hidden: "last 10 minutes, only while the target is hidden",
  };
  if (life === "lose_sensor" && key === "after") return "last 5 minutes with the sonar only";
  if (life === "plug_sensor" && key === "after") return "last 5 minutes with the camera";
  if (life === "plug_sensor" && key === "before") return "with the rough sonar only";
  return words[key] || "";
}

// ---------------------------------------------------------------- shared pieces

function swatch(color, dash) {
  const style = dash
    ? `background: repeating-linear-gradient(to right, ${color} 0 4px, transparent 4px 6px)`
    : `background:${color}`;
  return `<i class="swatch" style="${style}"></i>`;
}

function statusChip(status) {
  return `<span class="status-chip" data-status="${esc(status)}" title="${esc(STATUS[status] || "")}">${esc(status)}</span>`;
}

function shade(v) {
  if (!isNum(v)) return "";
  if (v < 0) return `background: rgba(240, 80, 143, ${(0.08 + 0.32 * Math.min(1, -v)).toFixed(3)})`;
  return `background: rgba(92, 200, 255, ${(0.05 + 0.45 * clamp01(v)).toFixed(3)})`;
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 5000);
}

function topStats() {
  const official = ENTRIES.filter((e) => e.official);
  const sides = ENTRIES.filter((e) => !e.official);
  const top = best();
  const times = ENTRIES.map((e) => e.summary?.mtime).filter(isNum);
  const latest = times.length ? new Date(Math.max(...times) * 1000) : null;
  $("top-stats").innerHTML = `
    <div class="stat stat-hero" title="Highest overall score among the branches of the tree">
      <dt>Best overall</dt><dd>${top ? `${fmt(top.summary.scores.overall)}<small>${esc(top.name)}</small>` : "–"}</dd>
    </div>
    <div class="stat"><dt>Branches</dt><dd>${official.length}</dd></div>
    <div class="stat"><dt>Side experiments</dt><dd>${sides.length}</dd></div>
    <div class="stat"><dt>Latest result</dt><dd>${latest ? latest.toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "–"}</dd></div>`;
  $("status-text").textContent = "bench results";
}

// Pending measurements stay separate from the last published scores.
function progressRows(rows) {
  return rows.map(({ name, done, failed, total, seconds, last }) => {
    const time = seconds < 60 ? "just started" : `${Math.floor(seconds / 60)} min elapsed`;
    const warning = failed ? `<span class="error">${failed} with errors or command faults</span>` : "";
    return `<div class="run-row">
      <strong>${esc(name)}</strong>
      <progress value="${esc(done)}" max="${esc(total)}" aria-label="${esc(name)} completed trials"></progress>
      <span>${esc(done)} / ${esc(total)} trials</span>
      <span class="run-detail">${esc(time)} · ${last ? "Last completed " + esc(last) : "Waiting for the first trial"}</span>
      ${warning}
    </div>`;
  }).join("");
}

let previousRuns = new Set(), runEnded = false;
async function updateRuns() {
  const host = $("run-progress");
  if (document.hidden) return;
  try {
    const rows = await getJSON("/api/runs");
    const current = new Set(rows.map((item) => item.name + "/" + item.started));
    if ([...previousRuns].some((id) => !current.has(id))) runEnded = true;
    previousRuns = current;
    host.hidden = !rows.length && !runEnded;
    host.innerHTML = (rows.length ? "<h2>Measuring now</h2>" : "") + progressRows(rows)
      + (runEnded ? '<p>A run ended. <button class="button" id="reload-results">Reload saved results</button></p>' : "");
    if (runEnded) $("reload-results").onclick = () => location.reload();
  } catch {
    host.hidden = true;
  }
}

// ---------------------------------------------------------------- overview

function recordedFlights() {
  const choices = [];
  for (const [life, label] of [["course", "Obstacle course"], ["pilot", "Open room"], ["rough_pilot", "Noisy sensors"]]) {
    for (const entry of ENTRIES) {
      const row = entry.summary?.lives?.[life];
      if (!row?.replay_per_seed?.length) continue;
      const { seeds, scale } = entry.summary;
      const duration = lengthNote(scale);
      const name = `${entry.name} · ${label}${duration ? " · " + duration : ""}`;
      const links = replayLinks(entry.key, seeds, row.replay_per_seed, row.flight_per_seed);
      if (links) choices.push({ name, links });
    }
  }
  return choices;
}

// An agenda describes research on a shared learner. Only the branches below
// correspond to individual controllers and belong in the bench rankings.
export function researchAgenda(agenda) {
  if (!Array.isArray(agenda?.priorities) || !agenda.priorities.length) return "";
  const notes = typeof agenda.notes === "string" && /^(?:[\w-]+\/)*[\w-]+\.md$/.test(agenda.notes)
    ? `<a class="card-note" href="/api/notes/${esc(agenda.notes)}">Decision log (Markdown)</a>` : "";
  return `<section class="panel card">
    <header class="card-head"><h2>${esc(agenda.title)}</h2>${notes}</header>
    <div class="markdown"><ol>${agenda.priorities.map(({ name, question }) =>
      `<li><strong>${esc(name)}</strong> · ${esc(question)}</li>`).join("")}</ol>
      <div class="card-note">${esc(agenda.experiment)}</div>
    </div>
  </section>`;
}

function overview() {
  document.title = "Lab · Results";
  const problems = Object.entries(INDEX.problems || {});
  const recordings = recordedFlights();
  $("page").innerHTML = `
    <section class="panel card intro">
      <p>The original test bench compares brains on the same simulated lives. Each score runs from
      <b>0</b>, no better than doing nothing, to <b>1</b>, as good as a hand-written expert that sees
      everything. Values above 1 mean it beat the expert on that stretch; below 0, it did worse than
      sitting still. Click a brain to see its learning curves, costs and notes.</p>
    </section>
    ${recordings.length ? `
      <section class="panel card recording-bar">
        <h2>Recorded flights</h2>
        <select id="flight-picker" class="button" aria-label="Recorded controller and course">
          ${recordings.map(({ name }, i) => `<option value="${i}">${esc(name)}</option>`).join("")}
        </select>
        <div id="flight-seeds">${recordings[0].links}</div>
      </section>` : ""}
    ${researchAgenda(INDEX.tree.agenda)}
    <section class="panel card">
      <header class="card-head">
        <h2>Tree of branches</h2>
        <span class="card-note">Each box is one brain. Improved versions grow under the branch they come from.</span>
        <ul class="legend status-legend">${Object.keys(STATUS)
          .filter((s) => s !== "side")
          .map((s) => `<li title="${esc(STATUS[s])}">${statusChip(s)}<span>${esc(STATUS[s])}</span></li>`)
          .join("")}</ul>
      </header>
      ${INDEX.tree.problem ? `<p class="error">${esc(INDEX.tree.problem)}</p>` : ""}
      <div class="tree-scroll" id="tree-host"><svg id="tree" role="img" aria-label="tree of branches"></svg></div>
      <p class="tree-foot">The number is the overall score.${ENTRIES.some((e) => e.official && lengthNote(e.summary?.scale)) ? " * = from a shortened trial run, so only a rough guide." : ""} Hover a box for its lesson.</p>
    </section>
    <section class="panel card">
      <header class="card-head">
        <h2>Compare the branches</h2>
        <span class="card-note" id="compare-note"></span>
        <div class="segmented segmented-small" id="table-mode">
          <button data-mode="scores">Scores</button><button data-mode="lives">Lives</button>
        </div>
      </header>
      <div class="table-scroll" id="compare"></div>
      <dl class="glossary" id="glossary"></dl>
    </section>
    <section class="panel card">
      <header class="card-head">
        <h2>Side experiments</h2>
        <span class="card-note">Result files no branch points to: ablations, short trial runs, settings tried on the way.</span>
      </header>
      <div class="table-scroll" id="sides"></div>
      ${problems.length ? `<p class="error">Unreadable result files: ${problems.map(([n, p]) => `${esc(n)} (${esc(p)})`).join("; ")}</p>` : ""}
    </section>`;

  if (recordings.length) {
    $("flight-picker").onchange = (event) => {
      $("flight-seeds").innerHTML = recordings[Number(event.target.value)].links;
    };
  }
  drawTree();
  resizeTree?.disconnect();
  resizeTree = new ResizeObserver(() => drawTree());
  resizeTree.observe($("tree-host"));

  for (const button of $("table-mode").querySelectorAll("button")) {
    button.onclick = () => {
      tableMode = button.dataset.mode;
      compareTables();
    };
  }
  compareTables();
}

function columnsFor(mode) {
  if (mode === "lives") {
    return LIFE_KEYS.map((k) => {
      const g = lifeWords(k);
      return {
        key: `life:${k}`,
        label: humanize(k),
        title: `${humanize(k)}: ${g ? `${cap(g.happens)}. ${cap(g.shows)}.` : ""} Average performance over the whole life.`,
        get: (e) => e.summary?.lives?.[k]?.mean ?? null,
        crashed: (e) => e.summary?.lives?.[k]?.crashed,
        rotated: true,
      };
    });
  }
  return SCORE_KEYS.map((k) => ({
    key: k,
    label: k,
    title: `${k}: ${scoreWords(k)}`,
    get: (e) => e.summary?.scores?.[k] ?? null,
    strong: k === "overall",
  }));
}

function compareTables() {
  for (const button of $("table-mode").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === tableMode));
  }
  $("compare-note").textContent =
    tableMode === "lives"
      ? "Average performance over each whole life (0 = doing nothing, 1 = expert). Hover a name for what the life is."
      : "Every score from 0 to 1. Click a column to sort by it.";
  const columns = columnsFor(tableMode);
  table($("compare"), `compare:${tableMode}`, ENTRIES.filter((e) => e.official), columns, false);
  table($("sides"), "sides", ENTRIES.filter((e) => !e.official), columnsFor("scores"), true);

  $("glossary").innerHTML =
    tableMode === "lives"
      ? LIFE_KEYS.map((k) => {
          const g = lifeWords(k);
          return `<div><dt>${esc(humanize(k))}</dt><dd>${g ? `${esc(cap(g.happens))}. <span>${esc(cap(g.shows))}.</span>` : "<span>No description yet.</span>"}</dd></div>`;
        }).join("")
      : SCORE_KEYS.map((k) => `<div><dt>${esc(k)}</dt><dd>${esc(scoreWords(k)) || "<span>No description yet.</span>"}</dd></div>`).join("");
}

function table(host, id, rows, columns, side) {
  const state = sortState[id];
  if (state.key !== "name" && !columns.some((c) => c.key === state.key)) Object.assign(state, { key: "name", dir: 1 });
  const value = (e) => (state.key === "name" ? e.name : columns.find((c) => c.key === state.key).get(e));
  const sorted = [...rows].sort((a, b) => {
    const va = value(a);
    const vb = value(b);
    if (state.key === "name") return state.dir * String(va).localeCompare(String(vb));
    if (!isNum(va) && !isNum(vb)) return 0;
    if (!isNum(va)) return 1; // missing values always last
    if (!isNum(vb)) return -1;
    return state.dir * (va - vb);
  });
  const arrow = (key) => (state.key === key ? (state.dir < 0 ? " ↓" : " ↑") : "");
  const rotated = columns.some((c) => c.rotated);
  const head = `<tr>
      <th class="col-name"><button data-sort="name">brain${arrow("name")}</button></th>
      ${side ? `<th class="col-run">run</th>` : ""}
      ${columns
        .map(
          (c) =>
            `<th class="${c.rotated ? "rot" : ""} ${c.strong ? "strong" : ""}" title="${esc(c.title)}"><button data-sort="${esc(c.key)}"><span>${esc(c.label)}${arrow(c.key)}</span></button></th>`,
        )
        .join("")}
    </tr>`;
  const body = sorted
    .map((e) => {
      const s = e.summary;
      const note = !s
        ? `<span class="tag">not measured yet</span>`
        : lengthNote(s.scale)
          ? `<span class="tag" title="A shortened trial run: rough numbers, not comparable with full runs">${lengthNote(s.scale)}</span>`
          : "";
      const crashed = s?.crashed?.length ? `<span class="tag tag-bad" title="The brain crashed in: ${esc(s.crashed.join(", "))}">crashed ×${s.crashed.length}</span>` : "";
      const cells = columns
        .map((c) => {
          const v = s ? c.get(e) : null;
          if (c.crashed?.(e)) return `<td class="cell missing" title="${esc(`${e.name} crashed in ${c.label}`)}">crash</td>`;
          if (!isNum(v)) return `<td class="cell missing" title="${esc(`${e.name}: ${c.label} not measured`)}">–</td>`;
          const note = scoreNote(s, c.key);
          return `<td class="cell ${c.strong ? "strong" : ""}" style="${note ? "" : shade(v)}" title="${esc(`${e.name} · ${c.label}: ${fmt(v, 3)} ${note}`)}">${fmt(v)}${note ? "†" : ""}</td>`;
        })
        .join("");
      const run = side ? `<td class="col-run"><code title="${esc(e.spec)}">${esc(e.spec)}</code></td>` : "";
      return `<tr data-key="${esc(e.key)}">
          <th class="col-name" scope="row"><a href="#${encodeURIComponent(e.key)}">${swatch(e.color)}<span class="name">${esc(e.name)}</span></a>
          ${e.official ? statusChip(e.status) : ""}${note}${crashed}${s?.legacy_memory ? '<span class="tag">† 30 s memory</span>' : ""}${Object.keys(s?.partial || {}).length ? '<span class="tag">† partial</span>' : ""}</th>${run}${cells}</tr>`;
    })
    .join("");
  host.innerHTML = rows.length
    ? `<table class="score-table ${rotated ? "has-rot" : ""}"><thead>${head}</thead><tbody>${body}</tbody></table>`
    : `<p class="empty">None yet.</p>`;
  for (const button of host.querySelectorAll("button[data-sort]")) {
    button.onclick = () => {
      const key = button.dataset.sort;
      if (state.key === key) state.dir = -state.dir;
      else Object.assign(state, { key, dir: key === "name" ? 1 : -1 });
      table(host, id, rows, columns, side);
    };
  }
  for (const tr of host.querySelectorAll("tbody tr")) {
    tr.onclick = (ev) => {
      if (!ev.target.closest("a")) location.hash = encodeURIComponent(tr.dataset.key);
    };
  }
}

let measure;
function fit(text, width, font) {
  measure ??= document.createElement("canvas").getContext("2d");
  measure.font = font;
  if (measure.measureText(text).width <= width) return text;
  let cut = text.length;
  while (cut > 1 && measure.measureText(`${text.slice(0, cut)}…`).width > width) cut--;
  return `${text.slice(0, cut).trimEnd()}…`;
}

// The tree: top-down while the leaves fit across, sideways (roots on the left) when not.
function drawTree() {
  const svg = $("tree");
  const host = $("tree-host");
  if (!svg || !host) return;
  const nodes = ENTRIES.filter((e) => e.official);
  const NW = 232;
  const NH = 74;
  const pos = new Map();
  let slots = 0;
  let depthMax = 0;
  const seen = new Set();
  const place = (n, depth) => {
    if (seen.has(n)) return;
    seen.add(n);
    depthMax = Math.max(depthMax, depth);
    const kids = n.children.filter((k) => !seen.has(k));
    if (!kids.length) {
      pos.set(n, { b: slots++, d: depth });
      return;
    }
    kids.forEach((k) => place(k, depth + 1));
    const bs = kids.filter((k) => pos.has(k)).map((k) => pos.get(k).b);
    pos.set(n, { b: (bs[0] + bs[bs.length - 1]) / 2, d: depth });
  };
  nodes.filter((n) => !n.parent).forEach((n) => place(n, 0));
  nodes.forEach((n) => place(n, 0)); // anything left (a parent loop) still gets drawn

  const width = Math.max(host.clientWidth - 4, 300);
  const topDown = slots * (NW + 18) - 18 <= width;
  const GB = topDown ? 18 : 12; // gap between siblings
  const GD = topDown ? 44 : 56; // gap between levels
  const point = (p) =>
    topDown ? { x: p.b * (NW + GB), y: p.d * (NH + GD) } : { x: p.d * (NW + GD), y: p.b * (NH + GB) };
  const contentW = topDown ? slots * (NW + GB) - GB : (depthMax + 1) * (NW + GD) - GD;
  const contentH = topDown ? (depthMax + 1) * (NH + GD) - GD : slots * (NH + GB) - GB;
  const offset = Math.max(0, (width - contentW) / 2);
  const W = Math.max(width, contentW + 4);
  const H = contentH + 8;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", W);
  svg.setAttribute("height", H);

  const edges = [];
  for (const n of nodes) {
    if (!n.parent || !pos.has(n.parent)) continue;
    const a = point(pos.get(n.parent));
    const b = point(pos.get(n));
    if (topDown) {
      const x1 = offset + a.x + NW / 2;
      const y1 = a.y + NH + 2;
      const x2 = offset + b.x + NW / 2;
      const y2 = b.y + 2;
      const my = (y1 + y2) / 2;
      edges.push(`<path d="M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}" />`);
    } else {
      const x1 = offset + a.x + NW;
      const y1 = a.y + NH / 2 + 2;
      const x2 = offset + b.x;
      const y2 = b.y + NH / 2 + 2;
      const mx = (x1 + x2) / 2;
      edges.push(`<path d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}" />`);
    }
  }
  const boxes = nodes
    .filter((n) => pos.has(n))
    .map((n) => {
      const p = point(pos.get(n));
      const x = offset + p.x;
      const y = p.y + 2;
      const overall = n.summary?.scores?.overall;
      const short = lengthNote(n.summary?.scale);
      const score = isNum(overall) ? fmt(overall) : n.summary ? "partial" : "not measured";
      const title = fit(n.title, NW - 26, "11px system-ui, sans-serif");
      const bar = isNum(overall) ? clamp01(overall) * (NW - 28) : 0;
      return `<a href="#${encodeURIComponent(n.key)}" class="node" data-status="${esc(n.status)}">
        <title>${esc(`${n.name}: ${n.title}\nstatus: ${n.status} (${STATUS[n.status] || ""})\noverall: ${score}${short ? ` (${short} trial run)` : ""}${n.lesson ? `\n${n.lesson}` : ""}`)}</title>
        <rect x="${x}" y="${y}" width="${NW}" height="${NH}" rx="11" />
        <rect class="node-edge" x="${x}" y="${y + 12}" width="3" height="${NH - 24}" rx="1.5" fill="${n.color}" />
        <text class="node-name" x="${x + 14}" y="${y + 21}">${esc(n.name)}</text>
        <text class="node-score ${isNum(overall) ? "" : "node-missing"}" x="${x + NW - 12}" y="${y + 21}" text-anchor="end">${esc(score)}${short ? "*" : ""}</text>
        <text class="node-title" x="${x + 14}" y="${y + 39}">${esc(title)}</text>
        <circle class="node-dot" cx="${x + 18}" cy="${y + 56}" r="3.5" />
        <text class="node-status" x="${x + 26}" y="${y + 59.5}">${esc(n.status)}</text>
        <rect class="node-track" x="${x + 80}" y="${y + 54}" width="${NW - 94}" height="4" rx="2" />
        <rect class="node-bar" x="${x + 80}" y="${y + 54}" width="${Math.max(0, (bar * (NW - 94)) / (NW - 28))}" height="4" rx="2" fill="${n.color}" />
      </a>`;
    });
  svg.innerHTML = `<g class="edges">${edges.join("")}</g>${boxes.join("")}`;
}

// ---------------------------------------------------------------- one brain

function parseHash() {
  const raw = location.hash.replace(/^#/, "");
  const [key, query] = raw.split("?");
  const params = new URLSearchParams(query || "");
  const vs = (params.get("vs") || "").split(",").filter(Boolean).map(decodeURIComponent);
  return { key: decodeURIComponent(key || ""), vs };
}

function setCompare(entry, vs) {
  const query = vs.length ? `?vs=${vs.map(encodeURIComponent).join(",")}` : "";
  history.replaceState(null, "", `#${encodeURIComponent(entry.key)}${query}`);
}

async function brainPage(entry, vsKeys) {
  document.title = `${entry.name} · Lab · Results`;
  const s = entry.summary;
  const parent = entry.parent || entry.basedOn || null;
  const top = best();
  const page = $("page");
  const short = lengthNote(s?.scale);
  const when = isNum(s?.mtime) ? new Date(s.mtime * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "";
  const bodies = Object.entries(INDEX.bodies || {});

  page.innerHTML = `
    <section class="panel card hero">
      <div class="hero-main">
        <a class="back" href="#">← All brains</a>
        <div class="hero-title">${swatch(entry.color)}<h1>${esc(entry.name)}</h1>${statusChip(entry.status)}
          ${short ? `<span class="tag">${short} trial run</span>` : ""}</div>
        ${entry.title ? `<p class="hero-sub">${esc(entry.title)}</p>` : ""}
        ${entry.lesson ? `<p class="lesson"><span>Lesson</span>${esc(entry.lesson)}</p>` : ""}
        ${s?.legacy_memory ? '<p class="warn">† This run used the original 30-second memory test. Its memory and overall scores are excluded from the current ranking.</p>' : ""}
        ${Object.keys(s?.partial || {}).length ? `<p class="warn">† Incomplete groups include ${esc(Object.keys(s.partial).join(", "))}. Hover a marked value for the missing trials.</p>` : ""}
        ${short ? `<p class="warn">A shortened trial run: every life was ${short} than on the full bench. The numbers are rough and not comparable with full runs.</p>` : ""}
        ${!s ? `<p class="warn">Not measured yet: there is no file research/results/${esc(entry.resultName || entry.name)}.json.</p>` : ""}
        <dl class="facts">
          ${parent ? `<div><dt>${entry.parent ? "Grows from" : "Variant of"}</dt><dd><a href="#${encodeURIComponent(parent.key)}">${swatch(parent.color)}${esc(parent.name)}</a></dd></div>` : ""}
          ${entry.parts?.length ? `<div><dt>Layers</dt><dd>${entry.parts.map((key) => BY_KEY.get(key)).filter(Boolean).map((part) => `<a href="#${encodeURIComponent(part.key)}">${swatch(part.color)}${esc(part.name)}</a>`).join(" → ")}</dd></div>` : ""}
          ${entry.children?.length ? `<div><dt>Children</dt><dd>${entry.children.map((c) => `<a href="#${encodeURIComponent(c.key)}">${swatch(c.color)}${esc(c.name)}</a>`).join(" ")}</dd></div>` : ""}
          <div><dt>Brain</dt><dd><code>${esc(entry.spec)}</code></dd></div>
          ${s ? `<div><dt>Measured</dt><dd>${esc(when)} · seeds ${esc(s.seeds?.join(", ") ?? "?")} · ${Object.keys(s.lives || {}).length} lives · file <code>${esc(entry.result)}.json</code></dd></div>` : ""}
        </dl>
      </div>
      <div class="watch">
        <h2>Watch it live</h2>
        <p>Starts a newborn <code>${esc(entry.spec)}</code> in the body you pick and opens the live view.</p>
        <div class="chips" id="watch-bodies">${bodies.map(([k, label]) => `<button class="chip" data-world="${esc(k)}">${esc(label)}</button>`).join("")}</div>
        <label class="seed">seed <input id="watch-seed" type="number" value="${esc(s?.seeds?.[0] ?? 0)}" min="0" /></label>
      </div>
    </section>
    <section class="panel card">
      <header class="card-head">
        <h2>Scores</h2>
        <span class="card-note">Zero is the better of random and idle control. One matches the expert. Compared with ${parent ? (entry.parent ? "the branch it grows from, " : "the branch it is a variant of, ") : ""}the best brain and the brains picked under Lives.</span>
      </header>
      <div class="score-grid" id="score-grid"></div>
    </section>
    <section class="panel card" id="health"></section>
    <section class="panel card">
      <header class="card-head lives-head">
        <h2>Lives</h2>
        <span class="card-note">Performance over each life. Thin line: every 10 simulated seconds; thick line: 1-minute average. Hover a chart for values.</span>
      </header>
      <div class="compare-pick" id="compare-pick"></div>
      <div class="lives-legend" id="lives-legend"></div>
      <p class="card-note" id="lives-missing"></p>
      <div class="lives" id="lives"><p class="empty">loading…</p></div>
    </section>
    <section class="panel card notes">
      <header class="card-head"><h2>Lab notes</h2>${entry.notes ? `<span class="card-note"><code>research/${esc(entry.notes)}</code></span>` : ""}</header>
      <div class="markdown" id="notes">${entry.notes ? "<p class=\"empty\">loading…</p>" : `<p class="empty">No lab notes for this brain.</p>`}</div>
    </section>`;

  for (const button of $("watch-bodies").querySelectorAll("button")) {
    button.onclick = () => watch(entry.spec, button.dataset.world, Number($("watch-seed").value) || 0, button);
  }

  if (entry.notes) {
    fetch(`/api/notes/${entry.notes.split("/").map(encodeURIComponent).join("/")}`)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(r.statusText))))
      .then((text) => ($("notes").innerHTML = markdown(text.replace(/^#\s+.*\n/, ""))))
      .catch((error) => ($("notes").innerHTML = `<p class="error">Could not read the notes: ${esc(error.message)}</p>`));
  }

  // compare picker
  const others = ENTRIES.filter((e) => e !== entry && e.result);
  let vs = vsKeys.map((k) => BY_KEY.get(k)).filter((e) => e && e !== entry && e.result);
  const picker = () => {
    const chip = (e) =>
      `<button class="chip pick" data-key="${esc(e.key)}" aria-pressed="${vs.includes(e)}" title="${esc(e.spec)}">${swatch(e.color)}${esc(e.name)}</button>`;
    const official = others.filter((e) => e.official);
    const sides = others.filter((e) => !e.official);
    $("compare-pick").innerHTML = `
      <span class="pick-label">Compare with</span>
      <div class="chips">${official.map(chip).join("") || '<span class="chips-empty">no other branch has results</span>'}</div>
      ${sides.length ? `<details ${vs.some((e) => !e.official) ? "open" : ""}><summary>side experiments (${sides.length})</summary><div class="chips">${sides.map(chip).join("")}</div></details>` : ""}
      ${vs.length ? `<button class="chip clear" id="clear-vs">clear</button>` : ""}`;
    for (const button of $("compare-pick").querySelectorAll(".pick")) {
      button.onclick = () => {
        const e = BY_KEY.get(button.dataset.key);
        vs = vs.includes(e) ? vs.filter((x) => x !== e) : [...vs, e];
        setCompare(entry, vs.map((x) => x.key));
        refresh();
      };
    }
    const clear = $("clear-vs");
    if (clear)
      clear.onclick = () => {
        vs = [];
        setCompare(entry, []);
        refresh();
      };
  };

  const mine = await fullResult(entry.result);
  const charts = new Map();
  const refresh = async () => {
    picker();
    const loaded = await Promise.all(vs.map((e) => fullResult(e.result)));
    if (parseHash().key !== entry.key) return; // navigated away meanwhile
    // Same colour twice in one chart (more brains than colours): tell them apart by dashes.
    const used = new Map([[entry.color, 1]]);
    const compared = vs.map((e, i) => {
      const n = used.get(e.color) || 0;
      used.set(e.color, n + 1);
      return { entry: e, data: loaded[i], dash: DASHES[n % DASHES.length] };
    });
    scoreBars(entry, parent, top, compared);
    health(entry, mine);
    lives(entry, mine, compared, charts);
  };
  await refresh();
}

function scoreBars(entry, parent, top, compared) {
  const rows = [{ e: entry, roles: [] }];
  const add = (e, role, dash) => {
    if (!e) return;
    const row = rows.find((r) => r.e === e);
    if (row) row.roles.push(role);
    else rows.push({ e, roles: [role], dash });
  };
  add(parent, entry.parent ? "parent" : "its branch");
  add(top, "best");
  if (top === entry) {
    // This is the best brain: show the next best for context.
    const next = ENTRIES.filter((e) => e !== entry && rankable(e)).sort(
      (a, b) => b.summary.scores.overall - a.summary.scores.overall,
    )[0];
    add(next, "next best");
  }
  for (const c of compared) add(c.entry, "picked", c.dash);
  for (const r of rows) r.label = r.roles.filter((x) => x !== "picked" || r.roles.length === 1).join(" · ");
  const keys = [...SCORE_KEYS.filter((k) => k !== "overall"), "overall"];
  keys.unshift(keys.pop()); // overall first
  $("score-grid").innerHTML = keys
    .map((k) => {
      const mineV = entry.summary?.scores?.[k];
      const parentV = parent?.summary?.scores?.[k];
      const delta =
        isNum(mineV) && isNum(parentV) && sameCohort(entry.summary, parent.summary) &&
        !scoreNote(entry.summary, k) && !scoreNote(parent.summary, k) && Math.abs(mineV - parentV) >= 0.005
          ? `<span class="delta">${mineV > parentV ? "▲" : "▼"} ${fmt(Math.abs(mineV - parentV))} vs ${esc(parent.name)}</span>`
          : "";
      const bars = rows
        .map((r) => {
          const v = r.e.summary?.scores?.[k];
          const note = scoreNote(r.e.summary, k);
          const width = isNum(v) && !note ? clamp01(v) * 100 : 0;
          return `<div class="bar-row ${r.e === entry ? "is-me" : ""}" title="${esc(`${r.e.name} · ${k}: ${isNum(v) ? fmt(v, 3) : "not measured"} ${note}`)}">
            <span class="who">${swatch(r.e.color, r.dash)}<span>${esc(r.e.name)}</span>${r.label ? `<small>${esc(r.label)}</small>` : ""}</span>
            <span class="track"><span class="fill" style="width:${width}%;background:${r.e.color}"></span></span>
            <b class="${isNum(v) ? "" : "missing"}">${isNum(v) ? fmt(v) : "–"}${note ? "†" : ""}</b>
          </div>`;
        })
        .join("");
      return `<div class="score-box ${k === "overall" ? "strong" : ""}">
          <div class="score-head"><h3>${esc(k)}</h3>${delta}</div>
          <p>${esc(scoreWords(k)) || "No description yet."}</p>
          ${bars}
        </div>`;
    })
    .join("");
}

function health(entry, data) {
  const host = $("health");
  if (!data) {
    host.innerHTML = `<header class="card-head"><h2>Cost and health</h2></header><p class="empty">${entry.summary ? "Could not load the result file." : "No results yet."}</p>`;
    return;
  }
  const lives = Object.entries(data.lives || {});
  const ms = lives.map(([n, l]) => [n, l.ms_per_tick]).filter(([, v]) => isNum(v));
  const mean = ms.length ? ms.reduce((a, [, v]) => a + v, 0) / ms.length : null;
  const slowest = ms.sort((a, b) => b[1] - a[1])[0];
  const faults = lives.reduce((a, [, l]) => a + (l.faults || 0), 0);
  const crashes = lives.filter(([, l]) => l.errors?.length);
  const skills = lives.map(([, l]) => l.prediction_skill).filter(isNum);
  const skill = skills.length ? skills.reduce((a, v) => a + v, 0) / skills.length : null;
  const jerks = lives.map(([, l]) => l.jerk).filter(isNum);
  const jerk = jerks.length ? jerks.reduce((a, v) => a + v, 0) / jerks.length : null;
  const tile = (label, value, words, bad) =>
    `<div class="tile ${bad ? "is-bad" : ""}"><dt>${label}</dt><dd>${value}</dd><p>${words}</p></div>`;
  host.innerHTML = `
    <header class="card-head"><h2>Cost and health</h2><span class="card-note">Averages over all lives and seeds.</span></header>
    <dl class="tiles">
      ${tile("Cost", isNum(mean) ? `${fmt(mean)}<small>ms per tick</small>` : "–", `Computer time for one step (20 ms of simulated time). The aim is under about 5 ms.${slowest ? ` Slowest: ${esc(humanize(slowest[0]))}, ${fmt(slowest[1])} ms.` : ""}`, isNum(mean) && mean > 5)}
      ${tile("Bad commands", `${faults}`, "Motor commands that were missing, the wrong size or not a number. The body got zero instead.", faults > 0)}
      ${tile("Crashes", `${crashes.length}<small>of ${lives.length} lives</small>`, crashes.length ? "The brain raised an error; the body went limp for the rest of that life." : "The brain never raised an error.", crashes.length > 0)}
      ${tile("Forecast skill", isNum(skill) ? fmt(skill) : "–", isNum(skill) ? "How well it predicts its own next senses: 1 = perfectly, 0 = no better than guessing that nothing changes." : "This brain makes no forecasts.")}
      ${tile("Shakiness", isNum(jerk) ? fmt(jerk, 3) : "–", isNum(jerk) ? "How much its commands jump from one tick to the next (mean squared change). Lower is smoother." : "Not recorded in this result file (it is older than this measure).")}
    </dl>
    ${crashes
      .map(([n, l]) => `<p class="error"><b>${esc(humanize(n))}:</b> ${esc(lastLine(l.errors[0]))}${l.errors.length > 1 ? ` <small>(${l.errors.length} seeds)</small>` : ""}</p>`)
      .join("")}`;
}

function lastLine(text) {
  const lines = String(text || "").trim().split("\n").filter((l) => l.trim());
  return lines.length ? lines[lines.length - 1].trim() : String(text);
}

function lives(entry, data, compared, charts) {
  const host = $("lives");
  const mineLives = Object.keys(data?.lives || {});
  const series = [{ e: entry, data, dash: null, main: true }, ...compared.map((c) => ({ e: c.entry, data: c.data, dash: c.dash }))];
  $("lives-legend").innerHTML = `
    ${series
      .map((s) => `<span>${swatch(s.e.color, s.dash)}${esc(s.e.name)}${lengthNote(s.data?.scale) ? ` <small>(${lengthNote(s.data.scale)} run)</small>` : ""}</span>`)
      .join("")}
    <span><i class="line-key line-dashed" style="color: var(--good)"></i>1 = the expert</span>
    <span><i class="line-key" style="background: rgba(132,176,255,.4)"></i>0 = better of random and idle</span>
    <span><i class="line-key line-dashed" style="color: var(--spike)"></i>event</span>`;
  const notRun = LIFE_KEYS.filter((k) => !mineLives.includes(k));
  $("lives-missing").textContent = data && notRun.length ? `Not run in this result: ${notRun.map(humanize).join(", ")}.` : "";
  const scales = new Set(series.filter((s) => s.data).map((s) => s.data.scale ?? 1));
  if (scales.size > 1) $("lives-missing").textContent += " Some compared runs were shortened, so their events happen earlier on the time axis.";
  if (series.some((s) => s.data && data && !sameCohort(s.data, data))) {
    $("lives-missing").textContent += " Some runs use different seeds, durations or simulator versions. Only matched runs show changes by seed.";
  }

  if (!data) {
    host.innerHTML = `<p class="empty">${entry.summary ? "Could not load the result file." : "No results yet."}</p>`;
    return;
  }
  // Build the cards once per page; later refreshes only update their contents.
  if (!host.dataset.built) {
    host.dataset.built = "1";
    host.innerHTML = mineLives
      .map((k) => {
        const g = lifeWords(k);
        return `<article class="life" data-life="${esc(k)}">
          <header><h3>${esc(humanize(k))}</h3><span class="life-flags"></span></header>
          <p class="life-desc">${g ? `${esc(cap(g.happens))}. <span>${esc(cap(g.shows))}.</span>` : "&nbsp;"}</p>
          <div class="life-body"><div class="curve"></div><div class="metrics"></div></div>
          <footer></footer>
        </article>`;
      })
      .join("");
  }
  for (const k of mineLives) {
    const card = host.querySelector(`.life[data-life="${CSS.escape(k)}"]`);
    const life = data.lives[k];
    let chart = charts.get(k);
    if (!chart) {
      chart = new CurveChart(card.querySelector(".curve"));
      charts.set(k, chart);
    }
    chart.set(
      series
        .filter((s) => s.data?.lives?.[k])
        .map((s) => ({ label: s.e.name, color: s.e.color, dash: s.dash, main: !!s.main, curve: s.data.lives[k].curve })),
      life.marks,
    );
    const crashed = life.errors?.length;
    card.querySelector(".life-flags").innerHTML = crashed
      ? `<span class="tag tag-bad">crashed</span>`
      : life.faults
        ? `<span class="tag tag-bad">${life.faults} bad commands</span>`
        : "";
    card.querySelector(".metrics").innerHTML = metricsTable(k, life, series);
    const bits = [];
    if (isNum(life.ms_per_tick)) bits.push(`<span title="computer time per step">${fmt(life.ms_per_tick)} ms per tick</span>`);
    bits.push(`<span>${life.faults || 0} bad commands</span>`);
    if (isNum(life.prediction_skill)) bits.push(`<span title="1 = predicts its next senses perfectly, 0 = no better than 'nothing changes'">forecast skill ${fmt(life.prediction_skill)}</span>`);
    const stats = Object.entries(life.stats || {});
    const flights = life.flight_per_seed;
    const flight = flights?.length ? flights.reduce((total, row) => ({
      targets: total.targets + row.targets,
      crashes: total.crashes + row.crashes,
      airborne: total.airborne + row.last_half_air_pct / flights.length,
    }), { targets: 0, crashes: 0, airborne: 0 }) : null;
    card.querySelector("footer").innerHTML = `
      ${crashed ? `<p class="error">${esc(lastLine(life.errors[0]))}</p>` : ""}
      ${flight ? `<div class="flight-totals"><b>${esc(flight.targets)} targets</b> · ${esc(flight.crashes)} crashes over ${flights.length} flights · ${fmt(flight.airborne, 1)}% airborne in the second half</div>
        ${replayLinks(entry.key, data.seeds, life.replay_per_seed, flights)}
        ${seedTable(data.seeds, flights, "Flight by seed")}` : ""}
      <div class="life-cost">${bits.join("<i>·</i>")}</div>
      ${seedTable(data.seeds, life.per_seed, "Results by seed")}
      ${changeTables(k, entry, data, compared)}
      ${life.stats_per_seed?.length ? seedTable(data.seeds, life.stats_per_seed, "Brain statistics by seed") :
        stats.length ? `<details><summary>Brain statistics for the first seed</summary><dl class="brain-stats">${stats.map(([n, v]) => `<dt>${esc(n)}</dt><dd>${isNum(v) ? esc(+v.toPrecision(4)) : esc(JSON.stringify(v))}</dd>`).join("")}</dl></details>` : ""}`;
  }
}

function changeTables(key, entry, data, compared) {
  const tables = compared.map(({ entry: other, data: reference }) => {
    const rows = pairedChanges(data, reference, key);
    if (!rows.length) return "";
    const names = [entry.name, other.name].map(esc).join(" − ");
    const signed = value => Math.abs(value) < .0005 ? "0" : (value > 0 ? "+" : "−") + fmt(Math.abs(value), 3);
    const columns = data.seeds.map(seed => `<th scope="col">Seed ${esc(seed)}</th>`).join("");
    const body = rows.map(row => `<tr><th scope="row">${esc(row.label)}</th>${
      row.changes.map(v => `<td title="${esc(v)}">${signed(v)}</td>`).join("")}</tr>`).join("");
    const note = data.world_stamp && reference.world_stamp ? "" : '<small>An older run has no simulator version.</small>';
    return `<div class="seed-scroll"><table class="metric-table seed-table">
      <caption>${names}</caption><thead><tr><th scope="col">Change</th>${columns}</tr></thead>
      <tbody>${body}</tbody></table>${note}</div>`;
  }).join("");
  return tables ? `<details><summary>Changes on the same seeds</summary>${tables}</details>` : "";
}

function replayLinks(key, seeds, recordings, flights) {
  if (!recordings?.length || recordings.length !== seeds?.length) return "";
  const links = recordings.map((id, i) => {
    if (!/^[0-9a-f]{64}$/.test(id)) return "";
    const query = new URLSearchParams({ id, from: key });
    const row = flights?.[i];
    const hint = row ? `${row.targets} targets, ${row.crashes} crashes` : "Watch this run";
    return `<a class="button" title="${esc(hint)}" href="replay.html?${esc(query)}">Seed ${esc(seeds[i])}</a>`;
  }).join("");
  return links ? `<div class="flight-links">Replay in 3D ${links}</div>` : "";
}

function seedTable(seeds, rows, title) {
  if (!rows?.length || rows.length !== seeds?.length) return "";
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row || {})))];
  if (!keys.length) return "";
  const head = seeds.map((seed) => `<th scope="col">Seed ${esc(seed)}</th>`).join("");
  const body = keys.map((key) => {
    const values = rows.map((row) => {
      const v = row?.[key];
      return isNum(v) ? `<td title="${esc(v)}">${esc(+v.toPrecision(4))}</td>` : '<td class="missing">–</td>';
    }).join("");
    return `<tr><th scope="row">${esc(humanize(key))}</th>${values}</tr>`;
  }).join("");
  return `<details><summary>${esc(title)}</summary><div class="seed-scroll"><table class="metric-table seed-table">
    <thead><tr><th scope="col">Measure</th>${head}</tr></thead><tbody>${body}</tbody></table></div></details>`;
}

function metricsTable(lifeName, life, series) {
  const keys = Object.keys(life.metrics || {});
  if (!keys.length) return `<p class="empty">${life.errors?.length ? "No numbers: the brain crashed in this life." : "No numbers."}</p>`;
  const multi = series.length > 1;
  const head = multi
    ? `<tr><th></th>${series.map((s) => `<th title="${esc(s.e.name)}">${swatch(s.e.color, s.dash)}</th>`).join("")}</tr>`
    : "";
  const rows = keys
    .map((k) => {
      const legacy = k.endsWith("kept") && !(k.slice(0, -4) + "held" in life.metrics);
      const words = metricWords(lifeName, k, legacy);
      const values = series
        .map((s, i) => {
          const row = s.data?.lives?.[lifeName]?.metrics;
          if (row && k.endsWith("kept") && legacy !== !(k.slice(0, -4) + "held" in row)) {
            return '<td class="missing" title="Different memory windows">–</td>';
          }
          const v = row?.[k];
          return `<td class="${i === 0 ? "me" : ""} ${isNum(v) ? "" : "missing"}" title="${esc(`${s.e.name} · ${k}: ${isNum(v) ? fmt(v, 3) : "not measured"}`)}">${isNum(v) ? fmt(v) : "–"}</td>`;
        })
        .join("");
      return `<tr><th scope="row"><span>${esc(humanize(k))}</span>${words ? `<small>${esc(words)}</small>` : ""}</th>${values}</tr>`;
    })
    .join("");
  return `<table class="metric-table">${head}${rows}</table>`;
}

async function watch(spec, world, seed, button) {
  button.disabled = true;
  button.textContent = "starting…";
  try {
    const response = await fetch("/api/watch", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ spec, world, seed }),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || response.statusText);
    location.href = "/";
  } catch (error) {
    toast(`Could not start the live view: ${error.message}`);
    button.disabled = false;
    button.textContent = INDEX.bodies[world] || world;
  }
}

// ---------------------------------------------------------------- routing

let lastKey = null;

function route() {
  const { key, vs } = parseHash();
  window.scrollTo(0, key === lastKey ? window.scrollY : 0);
  lastKey = key;
  if (!key) return overview();
  const entry = BY_KEY.get(key);
  if (!entry) {
    $("page").innerHTML = `<section class="panel card"><p>No brain called <code>${esc(key)}</code>. <a href="#">Back to all brains</a>.</p></section>`;
    return;
  }
  brainPage(entry, vs).catch((error) => toast(error.message));
}

async function start() {
  try {
    INDEX = await getJSON("/api/results");
  } catch (error) {
    $("status-text").textContent = "offline";
    $("page").innerHTML = `<section class="panel card"><p class="error">Could not load the results: ${esc(error.message)}</p></section>`;
    return;
  }
  build(INDEX);
  topStats();
  updateRuns();
  setInterval(updateRuns, 20000);
  document.addEventListener("visibilitychange", updateRuns);
  window.addEventListener("hashchange", route);
  route();
  if (!location.hash && new URLSearchParams(location.search).get("view") === "flights") {
    $("flight-picker")?.focus();
    $("flight-picker")?.scrollIntoView({ block: "center" });
  }
}

if (typeof document !== "undefined") start();
