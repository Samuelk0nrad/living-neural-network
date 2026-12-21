// Small, dependency-free components shared by the research pages.
export const bodies = {
  arm: "Robot arm",
  tracker: "Tracker",
  raw_drone: "Planar drone",
  cartpole: "Cart & pole",
  crane: "Overhead crane",
  tanks: "Connected tanks",
  wheel: "Reaction wheel",
  quad: "Quadcopter",
  slide: "Sliding body",
  lattice: "Spring joints",
  rotors: "Paired rotors",
  contact: "Colliding discs",
  delayed_arm: "Delayed arm",
  cable: "Tethered body",
};
export const labBodies = ["arm", "tracker", "raw_drone", "cartpole", "quad"];
export const generated = ["slide", "lattice", "rotors", "contact"];
export const tasks = {
  motion: "Readings + motion",
  motion_frozen: "Readings + motion · frozen",
  absolute: "Readings alone",
  absolute_frozen: "Readings alone · frozen",
  slow: "Reward change",
  frozen: "Reward change · frozen",
  online: "Reward change · fast updates",
  longer: "Reward change · four steps",
  scratch: "From scratch",
  neutral: "No motor input",
  random: "Random commands",
  supplied: "Known target · privileged",
};
const models = {
  base: "8-step memory",
  gated: "GRU",
  recurrent: "Simple recurrent",
  long: "16-step memory",
  matched: "16-step · matched size",
  scratch: "From scratch",
  rates: "Learned speed",
  retention: "Retention",
  switch_gru: "GRU trained on switches",
};
const methods = {
  online: "original updates",
  slow: "slow updates",
  frozen: "frozen weights",
  replay: "experience replay",
  anchored: "weight anchoring",
  adaptive: "error scaling",
  hyper: "gradient alignment",
  gate: "learned gate",
  rehearsal: "pretraining replay",
  importance: "importance penalty",
  learned_scalar: "one fitted rate",
  learned_tensor: "fitted rates by tensor",
  fast_only: "temporary changes",
  consolidation: "gradual consolidation",
  gru_slow: "slow updates",
};
export function rule(key) {
  const [model, method] = key.split("/");
  return `${models[model] ?? model} · ${methods[method] ?? method}`;
}
export function esc(s) {
  return String(s ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
}
export function num(v, digits = 3, sign = true) {
  if (!Number.isFinite(v)) return "—";
  const abs = Math.abs(v).toFixed(digits);
  return (Number(abs) === 0 ? "" : v < 0 ? "−" : sign ? "+" : "") + abs;
}
export const count = (n) => n.toLocaleString("en-US");
export const mood = (n) => (n > 0 ? "up" : n < 0 ? "down" : "");
export const delta = (n) => `<span class="number ${mood(n)}">${num(n)}</span>`;
const icons = {
  overview:
    '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  model:
    '<path d="m6 11 5-6 7 4M6 13l5 6 7-4M12 6v12m-5-6h10"/><circle cx="5" cy="12" r="2"/><circle cx="12" cy="4" r="2"/><circle cx="12" cy="20" r="2"/><rect x="17" y="8" width="4" height="8" rx="2"/>',
  memory: '<path d="M3 5v5h5M3 10a9 9 0 1 1 2 8M12 7v5l3 2"/>',
  control: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 1v5m0 12v5M1 12h5m12 0h5"/>',
  scale: '<path d="M4 20v-6m7 6V9m7 11V4" stroke-width="3"/><path d="M3 8l5-5m-4 0h4v4"/>',
  experiments: '<path d="M9 3h6m-5 0v6l-6 10a1.5 1.5 0 0 0 1.4 2h13.2A1.5 1.5 0 0 0 20 19L14 9V3M7 14h10"/>',
  research: '<path d="M3 19h18M5 15l4-5 4 3 6-8"/><circle cx="19" cy="5" r="2"/><circle cx="5" cy="15" r="1.5"/>',
  notes: '<path d="M6 3h13v18H6a3 3 0 0 1-3-3V6a3 3 0 0 1 3-3Zm-3 15a3 3 0 0 1 3-3h13M8 7h7m-7 4h4"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  close: '<path d="M6 6l12 12M6 18 18 6"/>',
  menu: '<path d="M3 7h18M3 17h18"/>',
  polar:
    '<path d="M2 21h14M5 21l2-5h4l2 5M8 16l4-12 8 4M12 8l6 3"/><circle cx="9" cy="16" r="2"/><circle cx="20" cy="9" r="2"/>',
  tray: '<path d="m2 12 8-7 12 4-8 7zM12 16v5m-6 0h12"/><circle cx="9" cy="10" r="2"/>',
  wheel: '<circle cx="16" cy="7" r="5"/><path d="M16 7 9 19M5 21h8M16 7V2"/><circle cx="9" cy="19" r="2"/>',
  tanks: '<path d="M2 4v14h8V4m4 0v14h8V4M2 8h8m4 5h8M10 16h4"/>',
  crane:
    '<path d="M2 5h4m7 0h9M3 5v15m18-15v15M9.5 8l4 7"/><rect x="6" y="3" width="7" height="5" rx="1"/><circle cx="15" cy="17.5" r="3"/>',
  rover: '<path d="M5 7h14v10H5zM2 7v10M22 7v10M10 10l2-2 2 2m-2-2v5"/>',
  arm: '<path d="M3 21h14M5 21l3-6h5l2 6M8 14l-3-7 11-3 3 4m-3 3 2-3 4 1m-6 2 2 3m4-5v4"/><circle cx="5" cy="7" r="2"/><circle cx="11" cy="14" r="2"/>',
  tracker: '<path d="M12 2v3m0 14v3M2 12h3m14 0h3"/><circle cx="12" cy="12" r="7"/><path d="m8 13 3-3 2 3 3-3"/>',
  raw_drone: '<path d="M2 6h6m8 0h6M5 6v6h14V6m-11 6 2 4h4l2-4m-6 4-2 3m6-3 2 3"/>',
  cartpole:
    '<rect x="4" y="13" width="16" height="5" rx="1"/><path d="m12 13 4-10M3 21h18m-14-2v1m10-1v1"/><circle cx="16" cy="3" r="1.5"/>',
  quad: '<path d="M8 8l8 8m0-8-8 8"/><circle cx="6" cy="6" r="3.5"/><circle cx="18" cy="6" r="3.5"/><circle cx="6" cy="18" r="3.5"/><circle cx="18" cy="18" r="3.5"/>',
  slide: '<rect x="6" y="10" width="9" height="8" rx="1"/><path d="M2 21h20M6 5h14l-3-3m3 3-3 3"/>',
  lattice: '<path d="M2 12h4l2-7 4 14 4-14 2 7h4M2 8v8m20-8v8"/>',
  contact: '<circle cx="7" cy="9" r="5"/><circle cx="17" cy="15" r="5"/><path d="M17 7l3-3M4 20l3-3"/>',
  rotors:
    '<path d="M4 8l5 5m6-2 5 5M3 15l7-9m4 12 7-9"/><circle cx="6.5" cy="10.5" r="5"/><circle cx="17.5" cy="13.5" r="5"/>',
  cable: '<circle cx="5" cy="8" r="3"/><circle cx="19" cy="8" r="3"/><path d="M5 11c0 12 14 12 14 0"/>',
};
export function icon(name) {
  return `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.control}</svg>`;
}
export function select(id, label, options, value) {
  return `<label class="picker">${esc(label)}<select id="${id}" data-filter="${id}">${Object.entries(options)
    .map(([k, v]) => `<option value="${esc(k)}"${value === k ? " selected" : ""}>${esc(v)}</option>`)
    .join("")}</select></label>`;
}
export function tabs(label, name, options, current) {
  return `<div class="segments" role="group" aria-label="${esc(label)}">${Object.entries(options)
    .map(
      ([k, v]) =>
        `<button type="button" data-choice="${name}" data-value="${esc(k)}" aria-pressed="${k === current}">${esc(v)}</button>`,
    )
    .join("")}</div>`;
}
export function table(head, rows, label) {
  return `<div class="table-wrap" role="region" aria-label="${esc(label)}" tabindex="0"><table><thead><tr>${head.map((k) => `<th scope="col">${esc(k)}</th>`).join("")}</tr></thead>
  <tbody>${rows.map(([title, ...cells]) => `<tr><th scope="row">${title}</th>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
export function bars(rows, { limit, selected, filter, label = "Paired reward difference", signed = true } = {}) {
  const maximum = Math.max(0.00001, ...rows.map((r) => Math.abs(r.value)));
  const scale =
    limit && limit >= maximum
      ? limit
      : ([0.00001, 0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 5, 10, 20].find(
          (v) => v >= maximum,
        ) ?? maximum);
  const mark = (v) => num(v, scale > 1 ? 1 : scale < 0.0001 ? 5 : scale < 0.005 ? 4 : scale < 0.1 ? 3 : 2);
  return `<div class="bars ${signed ? "" : "unsigned"}" role="group" aria-label="${esc(label)}">${rows
    .map(({ title, value, key, symbol, text }) => {
      const width = (Math.abs(value) / scale) * (signed ? 50 : 100);
      const start = (signed ? 50 : 0) - (value < 0 ? width : 0);
      const tag = filter ? "button" : "div";
      return `<${tag} class="bar-row" ${filter ? `type="button" data-choice="${filter}" data-value="${esc(key)}" aria-pressed="${selected === key}"` : ""}>
      <span class="bar-title">${symbol ? icon(symbol) : ""}${esc(title)}</span>
      <span class="bar-track" aria-hidden="true"><span class="bar ${value < 0 ? "negative" : ""}" style="left:${start}%;width:${width}%"></span></span>
      <span class="number ${signed ? mood(value) : ""}">${text || num(value, 3, signed)}</span>
    </${tag}>`;
    })
    .join("")}
  <div class="bar-axis" aria-hidden="true"><span>${signed ? mark(-scale) : "0"}</span><span>${signed ? "0" : ""}</span><span>${signed ? mark(scale) : String(scale)}</span></div></div>`;
}
export function stats(items) {
  return `<dl class="stats">${items.map(([name, value]) => `<div><dt>${esc(name)}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
}
export function link(page, title) {
  return `<a class="arrow" href="#${esc(page)}">${esc(title)}${icon("arrow")}</a>`;
}
