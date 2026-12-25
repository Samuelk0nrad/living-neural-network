import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

import {
  availableNotes,
  downloadData,
  nav,
  noteHref,
  notes,
  pages,
  parseRoute,
  render,
} from "../watch/static/dashboard.js";
import { markdown } from "../watch/static/markdown.js";
import { researchTrials } from "../watch/static/live-core.js";
import { bars, bodies, generated, labBodies, num, rule, tasks } from "../watch/static/study-ui.js";

const get = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const data = JSON.parse(get("../watch/static/study.json"));
const study = "../../research/round-5/";

function view(hash) {
  const page = render(data, hash);
  assert.equal(page.match(/<h1>/g)?.length, 1, hash);
  assert.doesNotMatch(page, /undefined|NaN|Infinity|\$\{|<script|onerror=|javascript:/i, hash);
  for (const [, start, width] of page.matchAll(/style="left:([^%]+)%;width:([^%]+)%"/g)) {
    assert.ok(+start >= -1e-8 && +width >= 0 && +start + +width <= 100 + 1e-8, hash);
  }
  for (const [, id] of page.matchAll(/<select id="(\w+)"/g)) {
    const select = page.split(`<select id="${id}"`)[1].split("</select>")[0];
    assert.equal(select.match(/ selected/g)?.length, 1, hash);
  }
  return page;
}

test("all sections have one active navigation item and a working direct link", () => {
  for (const page of Object.keys(pages)) {
    assert.equal(nav(page).match(/aria-current="page"/g).length, 1);
    assert.ok(nav(page).includes(`href="#${page}" aria-current="page"`));
    assert.equal(parseRoute("#" + page).page, page);
    assert.ok(view("#" + page).length > 600);
  }
  assert.equal(view(""), view("#overview"));
  assert.equal(view("#overview"), view("#overview?set=sampling"));
  assert.equal(view("#constructor"), view(""));
  for (const hash of [
    "#memory?rule=constructor",
    "#memory?view=toString",
    "#model?rank=-1",
    "#control?body=__proto__",
    "#notes?file=../secret",
    "#scale?view=prototype",
  ]) {
    assert.equal(view(hash), view(hash.split("?")[0]));
  }
  for (const key of Object.keys(pages)) {
    const bad = encodeURIComponent('"><script>alert(1)</script><img src=x onerror=alert(1)>');
    view(`#${key}?set=${bad}&rule=${bad}&rank=${bad}&metric=${bad}&file=${bad}&view=${bad}&body=${bad}&method=${bad}`);
  }
});

test("overview uses paired neutral differences and links each body to its own trial data", () => {
  for (const [set, cases] of [
    ["lab", labBodies],
    ["generated", generated],
  ]) {
    const panels = data.studies["center-check"].panels;
    const wins = cases.filter((k) =>
      set === "lab"
        ? panels.find((p) => p.body === k).rows["Centered motion"].gain > 0
        : data.control[k].methods.motion.difference > 0,
    ).length;
    for (const body of cases) {
      const html = view(`#overview?set=${set}&body=${body}`);
      assert.ok(html.includes(`${wins} of ${cases.length}`));
      assert.ok(html.includes(`data-value="${body}" aria-pressed="true"`));
      if (set === "lab") {
        const i = panels.findIndex((p) => p.body === body);
        const p = panels[i],
          r = p.rows[p.focus];
        assert.equal(p.base, "No motor input");
        assert.ok(
          html.includes(`href="#experiments?study=center-check&amp;panel=${i}"`) ||
            html.includes(`href="#experiments?study=center-check&panel=${i}"`),
        );
        assert.ok(html.includes(num(r.gain)));
        assert.ok(html.includes(`${r.wins} / 48`));
        assert.equal(r.n, 48);
        assert.ok(html.includes("4,058 weights"));
        continue;
      }
      assert.ok(html.includes(`href="#control?body=${body}"`));
      const { motion, neutral } = data.control[body].methods;
      assert.ok(Math.abs(motion.mean - neutral.mean - motion.difference) < 2e-8);
      assert.ok(html.includes(num(motion.difference)));
      assert.ok(html.includes(`${motion.wins} / ${motion.n}`));
    }
  }
});

test("the saved decision is ranked by two forecasts, with one observed outcome", () => {
  const d = data.decision;
  const ranked = d.forecasts.map(([a, b], i) => ({ i, score: a + b })).sort((a, b) => b.score - a.score);
  assert.equal(ranked[0].i, d.chosen);
  assert.equal(ranked.length, 25);
  for (const [rank, { score }] of ranked.entries()) {
    const html = view(`#model?memory=fixed&rank=${rank}`);
    assert.equal(html.match(/data-choice="rank"/g).length, 25);
    assert.ok(html.includes(`<dt>Predicted total</dt><dd>${num(score)}</dd>`));
    assert.ok(html.includes(`<dt>Actual at 100 ms</dt><dd>${rank ? "Untried" : num(d.observed)}</dd>`));
    assert.equal(downloadData(data, "#model?memory=fixed"), d);
  }
});

test("return comparisons and new arrivals remain separate through every learning rule", () => {
  for (const [mode, methods] of Object.entries({
    check: data.confirm.memory.cable,
    repeat: data.confirm.memory.original,
    returns: data.memory,
    arrivals: data.progression,
  })) {
    for (const [key, r] of Object.entries(methods)) {
      const hash = `#memory?view=${mode}&rule=${encodeURIComponent(key)}`;
      const html = view(hash);
      assert.ok(html.includes(`value="${key}" selected>${rule(key)}</option>`));
      assert.equal(html.match(/class="bar-row"/g).length, 6);
      const exported = downloadData(data, hash);
      assert.equal((exported.memory ?? exported)[key], r);
      if (mode === "arrivals") assert.match(html, /new arm/i);
      else assert.ok(html.includes(num(r.return)));
    }
  }
  assert.equal(Object.keys(data.memory).length, 30);
  assert.match(view("#memory?view=check"), /37 \/ 48/);
  assert.match(view("#memory?view=repeat"), /35 \/ 48/);
});

test("all control comparisons render paired trials and goal changes have their own units", () => {
  for (const [body, study] of Object.entries(data.control)) {
    assert.ok(bodies[body]);
    for (const [method, scores] of Object.entries(study.methods)) {
      const hash = `#control?body=${body}&method=${method}`;
      const html = view(hash);
      assert.ok(tasks[method]);
      assert.ok(html.includes(`data-value="${method}" aria-pressed="true"`));
      assert.equal(downloadData(data, hash), study);
      assert.deepEqual(
        scores.trials.map((t) => t[0]),
        study.methods.neutral.trials.map((t) => t[0]),
      );
      assert.equal(scores.trials.length, 12);
    }
  }
  for (const body of generated) {
    const hash = `#control?view=signals&body=${body}`;
    const html = view(hash);
    assert.equal(html.match(/class="bar-row"/g).length, 4);
    for (const r of data.relevance.filter((r) => r.body === body)) {
      assert.ok(html.includes(num(r.comparison.difference)));
    }
    assert.equal(downloadData(data, hash).relevance, data.relevance);
  }
  for (const body of ["contact", "slide"]) {
    const hash = `#control?view=goals&body=${body}`;
    assert.match(view(hash), /10–15 s/);
    assert.equal(downloadData(data, hash), data.objectives);
  }
  assert.match(view("#control?view=check"), /47 \/ 48/);
  assert.equal(downloadData(data, "#control?view=check").control, data.confirm.control);
});

test("every pretraining tab has the right units, inventory and export", () => {
  for (const mode of ["width", "unique", "passes", "physics", "check"]) {
    for (const metric of ["arm", "delayed_arm", "raw_drone", "source"]) {
      const hash = `#scale?view=${mode}&metric=${metric}`;
      const html = view(hash);
      if (mode === "check") assert.match(html, /Tethered body/);
      else if (metric === "source") assert.match(html, /Lower error is better/);
      else assert.ok(html.includes(bodies[metric]));
      assert.equal(downloadData(data, hash), mode === "check" ? data.confirm.scale : data.scale);
    }
  }
  assert.equal(num(0), "0.000");
  assert.equal(num(-0.00002), "0.000");
  assert.equal(num(null), "—");
  assert.doesNotMatch(bars([{ title: "<x>", value: -1.6 }], { limit: 1 }), /left:-|<x>/);
});

test("the notebook lists every document and resolves real study links", () => {
  const files = readdirSync(new URL(study, import.meta.url)).filter((s) => s.endsWith(".md"));
  for (const folder of ["round-6", "round-7", "round-8", "round-9"]) {
    files.push(
      ...readdirSync(new URL("../../research/" + folder + "/", import.meta.url))
        .filter((s) => s.endsWith(".md"))
        .map((file) => folder + "/" + file),
    );
  }
  if (data.trust) files.push(...round10Notes());
  if (data.proposals) files.push(...round11Notes());
  if (data.loop) files.push(...round12Notes());
  assert.deepEqual(files.sort(), Object.keys(availableNotes(data)).sort());
  for (const file of files) {
    const html = view(`#notes?file=${file}`);
    assert.ok(html.includes(`data-file="${file}"`));
    const rendered = markdown(get((file.includes("/") ? "../../research/" : study) + file));
    assert.match(rendered, /<h2>/);
    assert.doesNotMatch(rendered, /<h1>|<script>/);
    for (const [, raw] of rendered.matchAll(/href="([^"]+)"/g)) {
      const resolved = noteHref(raw, file);
      assert.ok(resolved, `${file} contains a broken link ${raw}`);
      if (resolved.startsWith("#")) {
        const { page, filters } = parseRoute(resolved);
        assert.ok(Object.hasOwn(pages, resolved.slice(1).split("?")[0]));
        if (page === "notes" && filters.file) assert.ok(notes[filters.file]);
      }
    }
  }
  assert.equal(noteHref("results.md"), "#notes?file=results.md");
  assert.equal(noteHref("../TREE.md"), "/api/notes/TREE.md");
  assert.match(noteHref("./data"), /tree\/main\/research\/round-5\/data$/);
  for (const bad of [
    "javascript:alert(1)",
    "data:text/html,test",
    "file:///etc/passwd",
    "//outside.invalid/foo",
    "https://[",
    "\\evil.invalid",
    "",
  ])
    assert.equal(noteHref(bad), "");
});

test("the research app reads local evidence without live controls or external requests", () => {
  const source = get("../watch/static/dashboard.js");
  assert.equal(source.match(/\bfetch\(/g)?.length, 2);
  assert.doesNotMatch(source, /WebSocket|api\/watch|api\/runs|sendBeacon|localStorage|setInterval/);
  const html = get("../watch/static/dashboard.html");
  assert.ok(html.includes('href="results.html?view=flights"'));
  assert.ok(html.includes('href="/"'));
  assert.doesNotMatch(html, /<(?:script|link|img)[^>]+https?:/);
});

test("the learned model exposes one real state per wire before and after the chosen action", () => {
  assert.deepEqual(data.wire_decision.proposals, data.decision.proposals);
  assert.deepEqual(data.wire_decision.readings, data.decision.readings);
  assert.notDeepEqual(data.wire_decision.state, data.wire_decision.next_state);
  for (const state of ["before", "after", "change"]) {
    const hash = "#model?memory=learned&state=" + state;
    const html = view(hash);
    assert.equal(html.match(/color-mix\(in srgb/g).length, 80);
    assert.ok(html.includes('data-value="' + state + '" aria-pressed="true"'));
    assert.equal(downloadData(data, hash), data.wire_decision);
    assert.match(html, /4,002 weights/);
  }
  assert.ok(!view("#model").includes('class="heat"'));
});

test("dashboard links stay within the current copy and notebook anchors survive navigation", () => {
  assert.equal(noteHref("http://127.0.0.1:8770/dashboard.html#control?view=goals"), "#control?view=goals");
  assert.equal(noteHref("http://127.0.0.1:8770/dashboard.html"), "#overview");
  assert.equal(
    noteHref("protocol.md#b--shared-inputs-and-learned-action-choice"),
    "#notes?file=protocol.md&section=b--shared-inputs-and-learned-action-choice",
  );
});

test("flexible memory covers both routes with frozen or slow weights and an explicit comparator", () => {
  for (const route of ["generated", "lab"]) {
    for (const updates of ["slow", "frozen"]) {
      const hash = "#memory?view=joint&route=" + route + "&updates=" + updates;
      const html = view(hash);
      const measured = data.joint[route][updates];
      assert.equal(downloadData(data, hash), measured);
      assert.equal(html.match(/class="bar-row"/g).length, 5);
      assert.ok(html.includes(num(measured.models.learned_switch.return)));
      assert.ok(html.includes(num(measured.comparisons.learned.difference)));
      assert.match(html, /4,002/);
      assert.match(html, /4,010/);
    }
  }
});

test("each recorded command shows its issued motors and its measured outcome", () => {
  const trail = data.timeline;
  assert.equal(trail.visits.length, 6);
  for (const [idx, v] of trail.visits.entries()) {
    for (const step of [1, 61, v.commands.length]) {
      const hash = `#model?memory=life&visit=${idx + 1}&step=${step}`;
      const html = view(hash);
      assert.ok(html.includes(`value="${step}" id="step"`));
      assert.ok(html.includes(`Command ${step}</strong>`));
      assert.ok(html.includes(num(v.rewards[step - 1])));
      assert.ok(html.includes(num(v.predictions[step - 1])));
      assert.ok(html.includes(v.commands[step - 1].map((x) => num(x, 2)).join(" / ")));
      assert.equal((html.match(/class="impact"/g) || []).length, v.summary.crashes);
      assert.equal(html.includes("Next crash"), v.summary.crashes > 0);
      assert.equal(downloadData(data, hash), trail);
    }
  }
  assert.equal(view("#model?memory=life&visit=bad&step=0"), view("#model?memory=life"));
});

test("rover replay follows paired poses at 20 ms, even on a return", () => {
  const { cases, step_ms } = data.rover;
  assert.equal(step_ms, 20);
  for (const updates of ["frozen", "slow"]) {
    for (let i = 0; i < 6; i++) {
      const series = cases["learned_" + updates][i];
      const hash = `#model?memory=rover&visit=${i + 1}&updates=${updates}&frame=183`;
      const html = view(hash);
      assert.ok(html.includes("3.66 s"));
      assert.ok(html.includes("Replay") || html.includes("Play"));
      assert.equal(html.includes("Paused copy"), series.summary.no_gap !== null);
      for (const key of ["fixed", "learned"]) {
        const { pose, summary } = cases[key + "_" + updates][i];
        assert.equal(pose.length, 1001);
        assert.ok(html.includes("Rover " + "ABC"[summary.body]));
        assert.ok(html.includes(`id="range-${key}">${Math.hypot(...pose[183].slice(0, 2)).toFixed(2)} m`));
        assert.ok(html.includes(num(summary.mean)));
      }
      assert.equal(downloadData(data, hash), data.rover);
    }
  }
  assert.equal(view("#model?memory=rover&frame=1001&visit=-2"), view("#model?memory=rover"));
});

test("model tests expose the recorded reference, every measure, all variants and the raw counts", () => {
  const home = view("#experiments");
  assert.equal(view("#experiments?study=__proto__"), home);
  for (const [id, s] of Object.entries(data.studies)) {
    assert.ok(home.includes(`href="#experiments?study=${id}"`), id);
    assert.ok(notes[id + ".md"]);
    for (const [i, p] of s.panels.entries()) {
      const hash = `#experiments?study=${id}&panel=${i}`;
      const html = view(hash);
      assert.ok(html.includes(`<strong>${p.base}</strong>`));
      assert.ok(html.includes(`value="${i}" selected`));
      assert.equal(downloadData(data, hash), s);
      for (const [name, r] of Object.entries(p.rows)) {
        if (name === p.base) continue;
        const chosen = view(hash + "&variant=" + encodeURIComponent(name));
        assert.ok(chosen.includes(`<strong>${name}</strong> won ${r.wins} of ${r.n}`), hash);
        for (const seed of Object.keys(r.by_init)) assert.ok(chosen.includes(`<th scope="row">${seed}</th>`));
      }
    }
  }
  assert.equal(view("#experiments?study=fresh&panel=-3&variant=prototype"), view("#experiments?study=fresh"));
  assert.equal(downloadData(data, "#experiments"), data.studies);
});

test("the tracker decision shows learned signal gains and its own downloadable record", () => {
  const d = data.centered_decision;
  const html = view("#model?memory=centered");
  assert.ok(html.includes("Sensor weights at this decision"));
  assert.equal(d.gains.length, 4);
  assert.equal(d.parameters, 4058);
  assert.equal(d.body, "tracker");
  assert.equal(d.frozen, true);
  assert.equal(downloadData(data, "#model?memory=centered"), d);
  for (const [i, weight] of d.gains.entries()) {
    assert.ok(weight >= 0 && weight <= 2);
    assert.ok(html.includes("Reading " + (i + 1)));
    assert.ok(html.includes(num(weight, 3, false)), String(weight));
  }
  assert.ok(html.includes(num(d.observed)));
  assert.equal(html.match(/data-choice="rank"/g).length, 25);
});

test("live launches carry the selected body, checkpoint and full comparison settings", () => {
  function launch(hash) {
    const links = [...view(hash).matchAll(/href="live\.html\?([^"]+)"/g)];
    assert.equal(links.length, 1, hash);
    return Object.fromEntries(new URLSearchParams(links[0][1].replaceAll("&amp;", "&")));
  }
  for (const body of labBodies) {
    assert.deepEqual(launch("#overview?body=" + body), { body, model: "centered", seed: "27100" });
  }
  for (const [group, model, reference] of [
    ["memory", "r7-transformer", "adaptive"],
    ["length", "r7-history32", "r7-history8"],
    ["width", "r7-wide", "r7-wide-base"],
    ["volume", "r7-practice", "r7-large-attention"],
    ["physics", "r7-direction", "r7-attention"],
    ["density", "r7-sensors", "r7-signed"],
    ["twins", "r7-goals", "r7-signed"],
    ["gpu", "r7-signed", "adaptive"],
    ["widthConfirm", "r7-wide", "r7-wide-base"],
    ["physicsConfirm", "r7-direction", "r7-attention"],
    ["scaleConfirm", "r7-signed", "adaptive"],
    ["volumeConfirm", "r7-practice", "r7-large-attention"],
  ]) {
    const url = "#research?group=" + group + "&timing=late";
    assert.deepEqual(launch(url), { model, reference, body: "rover", seed: "44004", delay: "40", stop: "1" });
    assert.equal(view(url).includes("used different weights and starts"), group.endsWith("Confirm"));
  }
  assert.deepEqual(launch("#research?group=widthConfirm&first=control&ref=candidate"), {
    body: "rover",
    model: "r7-wide-base",
    reference: "r7-wide",
    seed: "44004",
    stop: "1",
  });
  for (const group of ["compute", "width&first=root-medium-original", "twins&ref=source-contrast-large-attention"]) {
    assert.doesNotMatch(view("#research?group=" + group), /href="live\.html\?/);
  }
  assert.doesNotMatch(view("#overview?set=generated"), /href="live\.html\?/);
  for (const [mode, body, model, method, seed] of [
    ["fixed", "arm", "motion", "slow", data.decision.seed],
    ["learned", "arm", "wire", "slow", data.wire_decision.seed],
    ["centered", "tracker", "centered", null, data.centered_decision.seed],
    ["life", "lab", "wire", "slow", data.timeline.seed],
    ["rover", "rovers", "learned", "slow", data.rover.seed],
    ["rover&updates=frozen", "rovers", "learned", "frozen", data.rover.seed],
  ]) {
    const live = launch("#model?memory=" + mode);
    assert.deepEqual(live, {
      body,
      model,
      seed: String(seed),
      ...(method ? { method } : {}),
      ...(body === "rovers" ? { reference: "fixed" } : {}),
    });
  }
  const studies = {
    "center-path": { body: "polar", model: "path", reference: "teacher", seed: "42000", stop: "1" },
    "motor-switch": {
      body: "tracker",
      model: "switched",
      reference: "steady",
      seed: "40000",
      reverseAt: "101",
      stop: "1",
    },
    candidates: { body: "arm", model: "ranking", seed: "41000", stop: "1" },
    "candidates&panel=6": { body: "cartpole", model: "ranking", seed: "41000", stop: "1" },
    "motor-switch&panel=3": { body: "tracker", model: "switched", reference: "steady", seed: "40000", stop: "1" },
    "motor-switch&panel=12": {
      body: "arm",
      model: "switched",
      reference: "steady",
      seed: "40000",
      reverseAt: "1",
      stop: "1",
    },
    "center-path&panel=7": { body: "quad", model: "path", reference: "teacher", seed: "42000", stop: "1" },
    "fresh&panel=12": { body: "rovers", model: "learned", reference: "fixed", method: "frozen", seed: "24000" },
    "fresh&panel=8": { body: "rovers", model: "learned", reference: "fixed", method: "slow", seed: "24000" },
    "wire-confirm": { body: "lab", model: "mixed", method: "slow", seed: "30000" },
  };
  for (const [name, args] of Object.entries(studies)) {
    assert.deepEqual(launch("#experiments?study=" + name), args);
  }
  for (const name of ["wire-confirm&panel=10", "fresh&panel=4", "signal-scale", "assignment"]) {
    assert.doesNotMatch(view("#experiments?study=" + name), /href="live\.html\?/);
  }
  const href = "http://127.0.0.1:8770/live.html?" + new URLSearchParams(studies["motor-switch"]);
  const html = markdown(`[Reversal](${href})`);
  const link = /href="([^"]+)"/.exec(html)[1].replaceAll("&amp;", "&");
  assert.equal(noteHref(link), href.slice(href.indexOf("live.html")));
  assert.equal(noteHref("http://127.0.0.1:8770/live.html"), "live.html");
  assert.equal(
    noteHref("http://127.0.0.1:8770@outside.invalid/live.html"),
    "http://127.0.0.1:8770@outside.invalid/live.html",
  );
});

test("the model page opens the shared network and preserves earlier decision links", async () => {
  const { moveWire } = await import("../watch/static/study-loop.js");
  const { table } = await import("../watch/static/study-ui.js");
  const trace = data.loop.decision;
  assert.equal(view("#model"), view("#model?memory=loop"));
  assert.equal(downloadData(data, "#model"), trace);
  assert.equal(view("#model?packet=-1&motor=__proto__"), view("#model"));
  assert.equal(view("#model?packet=500"), view("#model"));
  assert.equal(view("#model?rank=3"), view("#model?memory=planning&rank=3"));
  const old = { ...data, loop: undefined };
  assert.equal(render(old, "#model"), render(old, "#model?memory=planning"));
  assert.equal(downloadData(old, "#model"), data.planning_decision);
  assert.equal(trace.split, 250);
  assert.equal(trace.current.x.length, 500);
  assert.deepEqual(trace.current.u.slice(0, 251), trace.old.u.slice(0, 251));
  assert.deepEqual(trace.current.x[251], trace.old.x[251]);
  assert.notDeepEqual(trace.current.u[251], trace.old.u[251]);
  const first = view("#model");
  assert.match(first, /Round 12/);
  const traceOnly = { ...data, loop: { decision: trace, notes: data.loop.notes } };
  assert.match(render(traceOnly, "#model"), /#notes\?file=round-12\/results.md/);
  if (data.loop.post && data.loop.utility) assert.match(first, /#research\?group=loop&amp;topic=goals/);
  assert.match(first, /Only the feedback differs/);
  assert.match(first, /body=hidden-slide&amp;model=r12-changing&amp;reference=previous&amp;seed=460000/);
  const elements = { "[data-wire-time]": {}, ".loop-marker": { style: {} }, "[data-wire-output]": {} };
  for (const motor of [1, 2, 3]) {
    for (const i of [0, 249, 250, 251, 300, 499]) {
      const page = view("#model?memory=loop&packet=" + i + "&motor=" + motor);
      const time = (i * 0.04).toFixed(2) + " s";
      assert.ok(page.includes('aria-valuetext="' + time + '"'));
      assert.ok(page.includes("Inside motor " + motor));
      for (const x of trace.current.weight[i][motor - 1]) assert.ok(page.includes(num(100 * x, 1, false) + "%"));
      for (const d of [trace.current, trace.old]) {
        for (const x of [d.r[i], d.actual[i], ...d.u[i]]) assert.ok(page.includes(num(x)));
      }
      const control = {
        value: String(i),
        setAttribute(k, v) {
          this[k] = v;
        },
        closest: () => ({ dataset: { motor: String(motor - 1) }, querySelector: (k) => elements[k] }),
      };
      assert.equal(moveWire(trace, control, { num, table, footnote: () => "" }), i);
      assert.equal(control["aria-valuetext"], time);
      assert.equal(elements["[data-wire-time]"].textContent, time);
      assert.equal(parseFloat(elements[".loop-marker"].style.left), (100 * (i + 0.5)) / 500);
      assert.ok(elements["[data-wire-output]"].innerHTML.includes("Inside motor " + motor));
    }
  }
});

test("the two-step example shows the same decision and every independently measured alternative", () => {
  const d = data.planning_decision;
  assert.equal(view("#model?rank=0"), view("#model?memory=planning"));
  assert.equal(downloadData(data, "#model?memory=planning"), d);
  const ranked = d.forecasts.map(([a, b], i) => ({ i, score: a + b })).sort((a, b) => b.score - a.score);
  assert.equal(d.chosen, ranked[0].i);
  assert.equal(d.observed, d.alternatives[d.chosen][0]);
  assert.equal(d.alternatives.length, 19);
  for (const [rank, { i }] of ranked.entries()) {
    const [a, b] = d.alternatives[i];
    const actualRank = 1 + d.alternatives.filter(([x, y]) => x + y > a + b).length;
    const html = view("#model?rank=" + rank);
    assert.ok(html.includes("Rank by measured total</dt><dd>" + actualRank + " / 19"));
    assert.ok(html.includes("Measured on a copy at 80 ms</dt><dd>" + num(a)));
    assert.ok(html.includes("Held on a copy to 160 ms</dt><dd>" + num(b)));
    assert.match(html, /What does two-step pretraining mean/);
    assert.match(html, /model=candidate&amp;seed=56000&amp;reference=parent/);
  }
});

test("each study pairs the measured bodies, controller, checkpoint seed and live reference", () => {
  const studies = {
    transfer: ["transfer", 46000, { centered: "baseline", live: "centered", path: "path360" }],
    planning: ["immediate", 48000, {}],
    sampling: ["candidate", 56000, { original: "original460" }],
    movement: ["effect", 60000, { original: "original480" }],
    practice: ["practice", 50000, { random: "more_random" }],
    timing: ["faster", 52000, { control: "short_control", training: "short_training" }],
    latency: ["variable", 54000, { original: "original440", fast: "fast440", joint: "joint440" }],
  };
  for (const [set, [model, seed, mapping]] of Object.entries(studies)) {
    const d = data[set];
    const names = [
      "polar",
      "arm",
      "tracker",
      "cartpole",
      "raw_drone",
      "quad",
      "rover",
      "tray",
      ...(d.names.crane ? ["crane"] : []),
      ...(d.names.tanks ? ["tanks"] : []),
      ...(d.names.wheel ? ["wheel"] : []),
    ];
    for (const [ref, outcomes] of Object.entries(d.comparisons))
      for (const body of names) {
        const hash = "#overview?set=" + set + "&against=" + ref + "&body=" + body;
        const html = view(hash);
        assert.equal(downloadData(data, hash), d);
        assert.ok(html.includes(outcomes[body].wins + " / 96"), hash);
        assert.ok(html.includes(num(d.scores[model][body])), hash);
        assert.ok(html.includes(num(d.scores[ref][body])), hash);
        const query = new URLSearchParams(html.match(/href="live\.html\?([^"]+)"/)[1].replaceAll("&amp;", "&"));
        assert.deepEqual(Object.fromEntries(query), {
          model,
          seed: String(seed),
          reference: mapping[ref] ?? ref,
          body,
          stop: "1",
        });
      }
    const invalid = encodeURIComponent('"><script>alert(1)</script>');
    assert.equal(
      view("#overview?set=" + set + "&against=" + invalid + "&body=" + invalid),
      view("#overview?set=" + set),
    );
  }
  const timed = view("#overview?set=timing&body=polar&against=neutral&delay=40");
  assert.ok(timed.includes(num(data.timing.comparisons.original.delayed_polar.gain)));
  assert.match(timed, /model=faster&amp;reference=original&amp;seed=52000&amp;stop=1&amp;delay=40/);
  assert.match(timed, /Delay changed the result/);
  const expanded = timed.split("Compare scores and uncertainty")[1];
  assert.ok(expanded.includes(num(data.timing.scores.faster.delayed)));
  assert.ok(expanded.includes(num(data.timing.scores.original.delayed)));
  assert.ok(!expanded.includes(num(data.timing.scores.faster.main)));
  assert.doesNotMatch(timed, /id="against"/);
  assert.doesNotMatch(view("#overview?set=planning&delay=40"), /delay=40/);
});

test("delay conditions select measured references and replay the right part of each visit", () => {
  const d = data.latency;
  for (const [condition, delay, onset] of [
    ["delayed", 40, 0],
    ["long", 60, 0],
    ["change", 60, 10],
  ]) {
    for (const [code, live] of Object.entries({
      original: "original440",
      fast: "fast440",
      constant: "constant",
      joint: "joint440",
      neutral: "neutral",
    })) {
      const chosen = d.comparisons[code][condition] ? code : "original";
      const html = view("#overview?set=latency&body=cartpole&against=" + code + "&delay=" + delay + "&onset=" + onset);
      const query = new URLSearchParams(html.match(/href="live\.html\?([^"]+)"/)[1].replaceAll("&amp;", "&"));
      assert.deepEqual(Object.fromEntries(query), {
        model: "variable",
        seed: "54000",
        reference: chosen === code ? live : "original440",
        body: "cartpole",
        stop: "1",
        delay: String(delay),
        ...(onset ? { onset: "10" } : {}),
      });
      const key = condition + "_cartpole";
      assert.ok(html.includes(num(d.scores.variable[key])));
      assert.ok(html.includes(num(d.scores[chosen][key])));
      assert.ok(html.includes(d.failures.variable[key] + " / " + d.failures[chosen][key]));
      assert.ok(html.includes(num(d.comparisons[chosen][condition].gain)));
      const expanded = html.split("Compare scores and uncertainty")[1];
      assert.ok(expanded.includes(num(d.scores.variable[condition])));
      assert.equal(expanded.includes(d.labels.joint), delay === 40);
      assert.equal(html.includes("Scores cover the second half only"), !!onset);
      assert.ok(!html.includes("Delay changed the result"));
    }
  }
  assert.equal(view("#overview?set=latency&delay=bad&onset=10"), view("#overview?set=latency"));
  assert.equal(view("#overview?set=timing&delay=60&onset=10"), view("#overview?set=timing"));
});

test("the command-size study links the tank target change to both matched controllers", () => {
  const d = data.sampling;
  for (const [against, ref] of [
    ["original", "original460"],
    ["neutral", "neutral"],
    ["parent", "parent"],
  ]) {
    const html = view("#overview?set=sampling&against=" + against);
    assert.match(html, /After target swap/);
    assert.ok(html.includes(num(d.scores.candidate.tanks_after) + " / " + num(d.scores[against].tanks_after)));
    assert.ok(html.includes("body=tanks&amp;model=candidate&amp;reference=" + ref + "&amp;seed=56000"));
    const delayed = view("#overview?set=sampling&against=" + against + "&delay=40");
    assert.ok(
      delayed.includes(
        "reference=" + (ref === "parent" ? "parent" : "original460") + "&amp;seed=56000&amp;stop=1&amp;delay=40",
      ),
    );
    assert.ok(delayed.includes(num(d.scores.candidate.delayed_tanks)));
    const sudden = view("#overview?set=sampling&against=" + against + "&delay=60&onset=10");
    assert.match(sudden, /reference=original460&amp;seed=56000&amp;stop=1&amp;delay=60&amp;onset=10/);
    assert.ok(sudden.includes(num(d.scores.candidate.change_tanks)));
  }
});

test("live file comparisons stay paired by start and link to the exact trained files", () => {
  for (const [set, model, seed, second] of [
    ["files", "selected", 62000, "immediate"],
    ["gpu", "gpu", 95000, "adaptive"],
    ["adaptive", "adaptive", 66000, "selected"],
  ]) {
    const d = data[set];
    assert.equal(d.starts, 96);
    for (const against of ["candidate", second]) {
      for (const delay of [0, 40]) {
        const prefix = delay ? "delayed_" : "";
        const field = delay ? "delayed" : "main";
        const main = d.comparisons[against][field];
        assert.equal(main.n, 672);
        const changes = ["polar", "arm", "tracker", "rover", "raw_drone", "cartpole", "quad"].map(
          (body) => d.comparisons[against][prefix + body].gain,
        );
        assert.ok(Math.abs(main.gain - changes.reduce((a, b) => a + b) / 7) < 1e-6);
        for (const body of [
          "polar",
          "arm",
          "raw_drone",
          "cartpole",
          "tracker",
          "quad",
          "rover",
          "tray",
          "crane",
          "tanks",
          "wheel",
        ]) {
          const hash = `#overview?set=${set}&body=${body}&against=${against}&delay=${delay}`;
          const html = view(hash);
          assert.equal(downloadData(data, hash), d);
          const row = d.comparisons[against][prefix + body];
          assert.equal(row.n, 96);
          assert.ok(
            html.includes(
              `body=${body}&amp;model=${model}&amp;reference=${against}&amp;seed=${seed}&amp;stop=1${delay ? "&amp;delay=40" : ""}`,
            ),
          );
          assert.ok(html.includes(num(row.new)));
          assert.ok(html.includes(num(row.old)));
          assert.ok(html.includes(num(row.low) + " to " + num(row.high)));
          assert.match(html, /Fixed weights · 96 new starts per body/);
          assert.match(html, /resampled groups kept all bodies from a start together/);
          assert.doesNotMatch(html, /Training runs ahead|12 training runs|Zero commands earned/);
        }
      }
    }
    assert.equal(view(`#overview?set=${set}&delay=60&onset=10`), view(`#overview?set=${set}`));
    assert.equal(view(`#overview?set=${set}&against=neutral`), view(`#overview?set=${set}`));
  }
});

test("adaptive history across new weights stays separate from the live file comparison", () => {
  const d = data.adaptive.retraining;
  assert.equal(d.fits, 12);
  for (const body of ["quad", "cartpole", "rover", "crane", "wheel"]) {
    const html = view("#overview?set=adaptive&body=" + body);
    const panel = html.split("Did adaptive memory help other models?")[1].split("</details>")[0];
    assert.match(panel, /excludes fits 341 and 460/);
    for (const key of ["main", "delayed", body, "delayed_" + body, "feedback", "reversal", "moving"]) {
      const row = d.comparisons.original[key];
      assert.ok(panel.includes(num(row.low) + " to " + num(row.high)));
      assert.ok(panel.includes(row.positive + " / " + d.fits));
    }
    assert.ok(panel.includes(String(d.failures.adaptive.quad)));
    assert.ok(panel.includes(String(d.failures.original.quad)));
    assert.doesNotMatch(panel, /live\.html/);
  }
  assert.doesNotMatch(view("#overview?set=files"), /Did adaptive memory help other models/);
});

test("research compares paired visits, failure counts, movement history and model sizes", () => {
  const groups = data.research.groups;
  const exact = view("#research?group=files");
  assert.match(exact, /Starts won<\/dt><dd>12 \/ 16/);
  assert.match(
    exact,
    /href="live.html\?body=rover&amp;model=adaptive&amp;reference=candidate&amp;seed=88000&amp;stop=1"/,
  );
  assert.ok(exact.includes("+0.086"));
  assert.equal(view("#research?group=unknown&timing=bad&first=__proto__&ref=constructor"), view("#research"));
  assert.equal(view("#research?group=files&first=adaptive-341&ref=adaptive-341"), exact);
  assert.equal(Object.keys(groups.files.rows).length, 84);
  assert.equal(Object.keys(groups.gpu.rows).length, 38);
  assert.equal(Object.keys(groups.physics.rows).length, 20);
  assert.equal(Object.keys(groups.gpuFiles.rows).length, 8);
  assert.equal(groups.gpuFiles.candidate, "large-original/adaptive-341");
  assert.match(
    view("#research?group=gpuFiles&timing=late"),
    /model=gpu&amp;reference=adaptive&amp;seed=94000&amp;stop=1&amp;delay=40/,
  );
  const recent = view("#overview?set=gpu");
  assert.match(recent, /Round 7/);
  assert.match(recent, /notes\?file=round-7\/gpu-file-results\.md/);
  assert.match(recent, /277,818/);
  assert.match(view("#research?group=gpuFiles&timing=late"), /\+0\.088/);
  const larger = view("#research?group=gpu&first=largest-signed%2Fadaptive&ref=small-signed%2Fadaptive");
  for (const s of ["69.38 ms", "1,075,130", "32,768", "14.76 s", "8,192", "CPU decision time · p99"]) {
    assert.ok(larger.includes(s), s);
  }
  assert.match(view("#research?group=physics"), /\+0\.010/);
  const history = view("#research?group=length&timing=late&first=attention-128&ref=attention-8");
  assert.ok(history.includes("−0.267"));
  assert.match(history, /Training runs won<\/dt><dd>0 \/ 6/);
  for (const [group, study] of Object.entries(groups)) {
    const exported = downloadData(data, "#research?group=" + group);
    assert.deepEqual(exported.rows, study.rows);
    for (const [k, row] of Object.entries(study.rows)) {
      const f = encodeURIComponent(k);
      for (const [idx, time] of ["now", "late"].entries()) {
        assert.equal(row.bodies[idx].length, 7);
        assert.equal(row.failures[idx].length, 3);
        assert.equal(
          row.pairs[idx].length,
          ["files", "gpuFiles"].includes(group)
            ? 16
            : group.endsWith("Confirm") || group === "deploymentCheck"
              ? 12
              : 6,
        );
        const mean = (xs) => xs.reduce((s, n) => s + n, 0) / xs.length;
        assert.ok(Math.abs(mean(row.bodies[idx]) - mean(row.pairs[idx])) < 1e-8);
        const page = view(`#research?group=${group}&first=${f}&timing=${time}`);
        assert.ok(page.includes('value="' + k + '" selected'));
        assert.ok(page.includes("Planar crashes"));
        if (group === "deploymentCheck") {
          assert.match(page, /Twelve existing files with eight new starts each/);
          assert.match(page, /Files ahead/);
          assert.doesNotMatch(page, /Twelve new training runs|These six runs/);
          assert.equal(study.starts, 96);
        } else if (group.endsWith("Confirm")) {
          assert.match(page, /Twelve new training runs/);
          assert.equal(study.starts, 96);
          assert.doesNotMatch(page, /These six runs/);
        }
        assert.ok(page.includes("After reversal") === !["files", "gpuFiles"].includes(group));
      }
    }
  }
  assert.equal(noteHref("../round-7/README.md", "round-6/README.md"), "#notes?file=round-7/README.md");
  assert.equal(noteHref("../round-6/two-step.md", "round-7/README.md"), "#notes?file=round-6/two-step.md");
});

test("the phases view follows the saved motion weights into either goal pool", () => {
  const base = "#model?memory=phases";
  const repeat = view(base);
  assert.match(repeat, /Round 8/);
  assert.match(repeat, /How the model learns/);
  assert.match(repeat, /80 and 160 ms/);
  assert.match(repeat, /model=r8-physics&amp;reference=r8-world/);
  assert.equal(view(base + "&pool=unknown&timing=bad"), repeat);
  for (const [pool, study] of [
    ["same", "stagesConfirm"],
    ["new", "reuseConfirm"],
  ]) {
    const target = base + "&pool=" + pool + "&timing=late";
    const html = view(target);
    const group = data.research.groups[study];
    assert.deepEqual(downloadData(data, target), downloadData(data, "#research?group=" + study));
    assert.ok(html.includes("group=" + study + "&amp;timing=late"));
    assert.ok(html.includes(num(group.rows[group.candidate].probe.regret[1], 6, false)));
    assert.ok(html.includes(num(group.world.regret[1], 6, false)));
    assert.equal(html.includes("reference=r8-world"), pool === "same");
    assert.ok(html.includes(pool === "same" ? "+0.03396" : "+0.03535"));
    assert.ok(html.includes(pool === "same" ? "−0.01108" : "+0.00022"));
    assert.match(html, /11 \/ 12/);
    assert.ok(html.includes(pool === "same" ? "+0.1874" : "+0.2085"));
    assert.ok(html.includes(pool === "same" ? "+0.0084" : "+0.0065"));
  }
});

test("21 alternatives use the same measured consequences and reveal all six saved observers", () => {
  const d = data.research.example;
  const page = "#model?memory=alternatives";
  assert.deepEqual(downloadData(data, page), d);
  assert.match(view(page), /Round 8/);
  assert.equal(d.step, 32);
  assert.equal(d.driver, "r8-original");
  assert.match(view(page), /All 6 models picked command 18/);
  assert.match(view(page + "&timing=late"), /6 models chose 3 different commands/);
  assert.equal(d.seed, 44004);
  assert.equal(d.init, 341);
  for (const [field, timing] of [
    ["trials", "now"],
    ["delayed", "late"],
  ]) {
    const sample = d[field];
    assert.equal(sample.actions.length, 21);
    assert.equal(sample.rewards.length, 21);
    assert.equal(Object.keys(sample.observers).length, 6);
    assert.ok(Object.hasOwn(sample.observers, d.selected));
    for (const [id, model] of Object.entries(sample.observers)) {
      const url = page + "&observer=" + id + "&timing=" + timing;
      const html = view(url);
      assert.equal(html.match(/data-choice="command"/g).length, 21);
      assert.match(html, /Changes in 2 sensor readings/);
      assert.ok(html.includes('data-value="' + model.chosen + '" aria-pressed="true"'));
      assert.ok(html.includes("Command " + (sample.best + 1)));
      assert.ok(html.includes("model=r8-original&amp;reference=" + (id === d.driver ? "r8-zero" : id)));
      assert.equal(view(url + "&command=42"), html);
      for (const i of [0, 1, 11, 20]) {
        const selected = view(url + "&command=" + i);
        assert.ok(selected.includes('data-value="' + i + '" aria-pressed="true"'));
        for (const v of [
          ...model.rewards[i],
          ...sample.rewards[i],
          ...model.movement[i].flat(),
          ...sample.movement[i].flat(),
        ]) {
          assert.ok(selected.includes(num(v, 5)));
        }
      }
    }
  }
  assert.equal(view(page + "&observer=__proto__&command=wrong"), view(page));
});

test("decision research only compares short choices on identical histories and uses the right saved files", () => {
  const { menuConfirm, stagesConfirm, reuseConfirm, coverageConfirm, scoringConfirm, balanceConfirm, menus } =
    data.research.groups;
  assert.equal(menus.starts, 24);
  assert.equal(menuConfirm.starts, 96);
  assert.equal(stagesConfirm.starts, 96);
  assert.equal(coverageConfirm.starts, 96);
  assert.equal(Object.keys(coverageConfirm.rows).length, 9);
  assert.equal(Object.keys(menus.rows).length, 56);
  assert.equal(Object.keys(menuConfirm.rows).length, 5);
  assert.equal(Object.keys(stagesConfirm.rows).length, 9);
  assert.equal(menus.reference, "zero-" + data.research.example.model);
  assert.equal(
    view("#research"),
    view(
      data.loop?.post
        ? "#research?group=loop"
        : data.proposals
          ? "#research?group=proposals"
          : data.trust
            ? "#research?group=trust"
            : "#research?group=adaptationConfirm",
    ),
  );
  for (const [group, study] of Object.entries({
    menuConfirm,
    stagesConfirm,
    reuseConfirm,
    coverageConfirm,
    scoringConfirm,
    balanceConfirm,
    menus,
  })) {
    const url = "#research?group=" + group;
    assert.ok(view(url).includes("Round 8"));
    assert.ok(view(url).includes("Which command did each model choose?"));
    for (const row of Object.values(study.rows)) {
      if (!row.probe) {
        assert.equal(group, "menus");
        continue;
      }
      const d = row.probe;
      assert.equal(d.decisions, study.starts * 7 * 8);
      for (const key of ["best", "regret", "randomRegret", "zeroRegret", "motionError", "gapError"]) {
        assert.equal(d[key].length, 2);
        assert.ok(d[key].every((n) => Number.isFinite(n) && n >= 0));
      }
      assert.ok(d.best.every((n) => n <= 1));
      for (const i of [0, 1]) {
        assert.ok(d.flat[i] >= 0 && d.flat[i] < 1);
        // Recover counts before dividing. The static export rounds rates to eight decimals.
        const tied = Math.round(d.flat[i] * d.decisions);
        const best = Math.round(d.best[i] * d.decisions);
        assert.equal(d.bestIfDifferent[i], Number(((best - tied) / (d.decisions - tied)).toFixed(8)));
      }
    }
  }
  const main = view("#research?group=menuConfirm&timing=late");
  assert.ok(main.includes("5,376 decisions"));
  assert.match(main, /Best when rewards differ/);
  for (const key of ["randomRegret", "zeroRegret"]) {
    assert.ok(main.includes(num(menuConfirm.rows.candidate.probe[key][1], 6, false)));
    for (const row of Object.values(menuConfirm.rows))
      assert.deepEqual(row.probe[key], menuConfirm.rows.candidate.probe[key]);
  }
  assert.ok(
    main.includes(
      "model=" + data.research.example.selected + "&amp;reference=r8-zero&amp;seed=44004&amp;stop=1&amp;delay=40",
    ),
  );
  assert.ok(main.includes(num(menuConfirm.rows.candidate.probe.regret[1], 6, false)));
  assert.match(main, /round-8\/fresh.md/);
  assert.match(view("#research?group=stagesConfirm"), /round-8\/stages-decisions.md/);
  assert.match(view("#research?group=stagesConfirm"), /model=r8-physics&amp;reference=r8-restart&amp;seed=110000/);
  const phases = view("#research?group=stagesConfirm&timing=late");
  assert.match(phases, /Before goals/);
  assert.ok(phases.includes(num(stagesConfirm.world.regret[1], 6, false)));
  assert.match(phases, /model=r8-physics&amp;reference=r8-world&amp;seed=110000&amp;stop=1&amp;delay=40/);
  assert.match(phases, /After goals/);
  assert.match(phases, /Continual learning is still open/);
  assert.ok(phases.includes(num(stagesConfirm.world.motionError[1], 5, false)));
  assert.ok(phases.includes(num(stagesConfirm.rows.physics.probe.regret[1], 6, false)));
  const pretraining = view("#research?group=reuseConfirm");
  assert.match(pretraining, /round-8\/reuse.md/);
  assert.match(view("#notes?file=round-8/reuse.md"), /round-8\/reuse-protocol.md/);
  assert.match(view("#notes?file=round-8/coverage.md"), /round-8\/coverage-protocol.md/);
  assert.match(view("#overview"), /#research\?group=stagesConfirm/);
  assert.match(pretraining, /round-8\/stages-decisions.md/);
  assert.doesNotMatch(pretraining, /reuse-decisions.md|live.html/);
  assert.equal(Object.keys(reuseConfirm.rows).length, 4);
  assert.equal(reuseConfirm.starts, 96);
  assert.deepEqual(reuseConfirm.rows.physics, stagesConfirm.rows.physics);
  assert.deepEqual(reuseConfirm.world, stagesConfirm.world);
  assert.ok(pretraining.includes(num(reuseConfirm.rows.reuse.probe.regret[0], 6, false)));
  const budget = view("#research?group=coverageConfirm");
  assert.match(budget, /round-8\/coverage.md/);
  assert.doesNotMatch(budget, /coverage-decisions.md|live.html/);
  assert.deepEqual(coverageConfirm.rows.candidate.probe, menuConfirm.rows.candidate.probe);
  const balance = view("#research?group=balanceConfirm");
  assert.match(balance, /round-8\/balance.md/);
  assert.doesNotMatch(balance, /balance-decisions.md|live.html/);
  assert.match(view("#notes?file=round-8/balance.md"), /round-8\/balance-protocol.md/);
  assert.equal(balanceConfirm.starts, 96);
  assert.equal(balanceConfirm.candidate, "balanced");
  assert.equal(balanceConfirm.reference, "physics");
  assert.deepEqual(balanceConfirm.rows.physics, stagesConfirm.rows.physics);
  assert.deepEqual(balanceConfirm.rows.control.probe, menuConfirm.rows.control.probe);
  const score = view("#research?group=scoringConfirm");
  assert.match(score, /round-8\/scoring.md/);
  assert.doesNotMatch(score, /scoring-decisions.md|live.html/);
  assert.match(view("#notes?file=round-8/scoring.md"), /round-8\/scoring-protocol.md/);
  assert.equal(scoringConfirm.starts, 96);
  assert.equal(scoringConfirm.candidate, "measured");
  assert.equal(scoringConfirm.reference, "detached");
  assert.deepEqual(scoringConfirm.rows.physics, stagesConfirm.rows.physics);
  assert.deepEqual(scoringConfirm.rows.measured.probe.motionError, scoringConfirm.rows.detached.probe.motionError);
  const mismatch = view("#research?group=menus&first=soft-small-signed&ref=soft-large-signed");
  assert.match(mismatch, /Compare choices from the same state/);
  assert.doesNotMatch(mismatch, /Reward gap error/);
  assert.equal(noteHref("../round-8/live.md", "round-7/live.md"), "#notes?file=round-8/live.md");
});

test("reward studies keep shared decisions apart from driving and link the exact cohorts", () => {
  const experiments = [
    ["adaptationConfirm", 12, "matched", "decisions", "protocol"],
    ["calibrationConfirm", 7, "stop-both", "calibration", "calibration-protocol"],
    ["sensorConfirm", 8, "fit-cross", "sensors", "sensor-protocol"],
    ["selectionConfirm", 10, "fit-select", "selection", "selection-protocol"],
    ["replicationConfirm", 3, "fit-cross", "replication", "replication-protocol"],
    ["deploymentCheck", 9, "prior", "deployment", "deployment-protocol"],
  ];
  for (const [group, size, first, note, design] of experiments) {
    const study = data.research.groups[group];
    assert.equal(study.candidate, first);
    assert.equal(study.reference, "original");
    assert.equal(Object.keys(study.rows).length, size);
    for (const [key, row] of Object.entries(study.rows)) {
      const both = row.probe.allCost.reduce((sum, n) => sum + n, 0) / 12;
      assert.equal(row.probe.decisions, 5376);
      assert.equal(row.probe.allCost.length, 12);
      // The offline dashboard rounds the individual fit and timing means to eight decimals separately.
      assert.ok(Math.abs((row.probe.regret[0] + row.probe.regret[1]) / 2 - both) <= 1.01e-8);
      for (const [i, timing] of ["now", "late"].entries()) {
        const ref = key === "original" ? first : "original";
        const s = view(`#research?group=${group}&first=${key}&ref=${ref}&timing=${timing}`);
        assert.match(s, /Round 9/);
        assert.match(s, /10,752 identical decisions/);
        assert.ok(s.includes(num(both, 6, false)));
        assert.ok(s.includes(num(row.probe.trueEndpoints[i], 6, false)));
        assert.ok(s.includes(`round-9/${note}.md`));
        assert.ok(s.includes(`round-9/${design}.md`));
        assert.match(s, /Moving feedback/);
        assert.equal(row.goals.length, 4);
        assert.ok(s.includes(num(row.goals[3])));
        if (group === "deploymentCheck") {
          assert.match(s, /same frozen weights/);
          if (key === "prior") assert.deepEqual([row.goals[0], row.goals[3]], [0, 0]);
          assert.doesNotMatch(s, /GPU training time|Twelve new training runs/);
        } else {
          assert.match(s, /median of twelve fits/);
        }
        if (group === "selectionConfirm") {
          assert.match(s, /99th percentile for fit 960/);
          assert.match(s, /round-9\/selection-times.md/);
          assert.ok(s.includes(num(row.cost.p99, 2, false) + " ms"));
          assert.doesNotMatch(s, /fit 341/);
        }
        assert.doesNotMatch(s, /Follow-up tests reuse them|Inspect one set of 21 commands|training seed 341/);
        if (group === "replicationConfirm") {
          for (const moment of ["arm-32", i ? "tanks-64" : "tanks-224"])
            assert.ok(
              s.includes(`round=9&amp;moment=${moment}&amp;observer=${row.demo}${i ? "&amp;timing=late" : ""}`),
            );
        }
        assert.equal(s.includes("Skipping slope calibration"), group === "calibrationConfirm");
        assert.equal(s.includes("3,072 additional choices"), ["replicationConfirm", "deploymentCheck"].includes(group));
        assert.match(s, /Reward missed on each body/);
        assert.match(s, /Full visits on four transfer bodies/);
        assert.deepEqual(Object.keys(row.transferVisits), ["Tray", "Crane", "Tanks", "Wheel"]);
        for (const values of Object.values(row.transferVisits)) assert.ok(s.includes(num(values[i])));
        for (const [field, score, count] of [
          ["costByBody", "regret", 7],
          ["costByTransfer", "transfer", 4],
        ]) {
          const costs = Object.values(row.probe[field] ?? {});
          if (!row.probe[score]) {
            assert.equal(costs.length, 0);
            continue;
          }
          assert.equal(costs.length, count);
          for (const values of costs) assert.ok(s.includes(num(values[i], 6, false)));
          assert.ok(Math.abs(costs.reduce((sum, v) => sum + v[i], 0) / count - row.probe[score][i]) < 1.01e-8);
        }
        if (row.probe.transfer) assert.ok(s.includes(num(row.probe.transfer[i], 6, false)));
        assert.equal(
          s.includes("Select forced to equal weights"),
          group === "selectionConfirm" && (key.endsWith("select") || ref.endsWith("select")),
        );
        if (row.probe.uniform) assert.ok(s.includes(num(row.probe.uniform[i], 6, false)));
        if (row.demo && study.rows[ref].demo) {
          const start = { adaptationConfirm: 140000, replicationConfirm: 156000, selectionConfirm: 152000 }[group];
          assert.ok(
            s.includes(
              `model=${row.demo}&amp;reference=${study.rows[ref].demo}&amp;seed=${start}&amp;stop=1${i ? "&amp;delay=40" : ""}`,
            ),
          );
        } else {
          assert.doesNotMatch(s, /href="live\.html\?/);
        }
      }
    }
  }
  assert.equal(
    view("#notes"),
    view(
      "#notes?file=" +
        (data.loop
          ? "round-12/README.md"
          : data.proposals
            ? "round-11/README.md"
            : data.trust
              ? "round-10/README.md"
              : "round-9/README.md"),
    ),
  );
  assert.equal(noteHref("../round-9/live.md", "round-8/live.md"), "#notes?file=round-9/live.md");
  assert.ok(
    noteHref("../../lab/continual/adaptation/", "round-9/reproduce.md").endsWith(
      "/tree/main/lab/continual/adaptation/",
    ),
  );
  assert.match(view("#notes?file=round-9/sensors-transfer.md"), /round-9\/sensor-protocol.md/);
  assert.match(view("#notes?file=round-9/calibration-transfer.md"), /round-9\/calibration-protocol.md/);
});

test("reward examples show the history, adjustment and commands for all four bodies", () => {
  const cases = data.research.rewardExamples;
  const base = "#model?memory=alternatives&round=9";
  assert.equal(Object.keys(cases).length, 16);
  assert.deepEqual(new Set(Object.values(cases).map((e) => e.body)), new Set(["rover", "tracker", "arm", "tanks"]));
  assert.equal(view(base + "&moment=invalid&command=no"), view(base));
  assert.equal(view(base + "&observer=constructor"), view(base));
  assert.ok(
    view("#research?group=adaptationConfirm&first=cross&timing=late").includes(
      "round=9&amp;observer=r9-cross&amp;timing=late",
    ),
  );
  assert.equal(downloadData(data, base), cases["rover-32"]);
  for (const [moment, record] of Object.entries(cases)) {
    const page = base + "&moment=" + moment;
    assert.equal(downloadData(data, page), record);
    const repeat = ["arm", "tanks"].includes(record.body);
    assert.equal(record.driver, repeat ? "r9-980-original" : "r9-original");
    assert.equal(record.selected, repeat ? "r9-980-fit-cross" : "r9-matched");
    assert.equal(record.init, repeat ? 980 : 900);
    assert.equal(record.seed, repeat ? 156000 : 140000);
    assert.ok([32, 64, 128, 224].includes(record.step));
    for (const [field, timing] of [
      ["trials", "now"],
      ["delayed", "late"],
    ]) {
      const sample = record[field];
      assert.equal(Object.keys(sample.observers).length, repeat ? 3 : 12);
      for (const [key, observer] of Object.entries(sample.observers)) {
        const url = page + "&observer=" + key + "&timing=" + timing;
        const html = view(url);
        assert.match(html, /Round 9/);
        assert.match(html, /How recent rewards changed the estimate/);
        assert.equal(html.match(/data-choice="command"/g).length, 21);
        const j = observer.chosen;
        assert.ok(html.includes('data-value="' + j + '" aria-pressed="true"'));
        for (const [i, v] of observer.adaptation.prior[j].entries()) {
          assert.ok(html.includes(num(v, 5)));
          assert.ok(html.includes(num(observer.rewards[j][i] - v, 5)));
        }
        assert.ok(
          html.includes(
            "body=" +
              record.body +
              "&amp;model=" +
              record.driver +
              "&amp;reference=" +
              (key === record.driver ? record.selected : key),
          ),
        );
        assert.ok(html.includes("start " + record.seed + " · decision " + record.step));
        assert.ok(!html.includes("NaN"));
      }
    }
  }
});

function round10Notes() {
  return [
    ...readdirSync(new URL("../../research/round-10/", import.meta.url))
      .filter((s) => s.endsWith(".md"))
      .map((s) => "round-10/" + s),
    "external/when-to-trust-feedback.md",
  ];
}

function sampleTrust() {
  const base = {
    label: "Original",
    primary: false,
    main: 0.015,
    shuffle: 0.015,
    transfer: 0.012,
    wins: 0,
    pass: null,
    reward: 0.3,
    delayed: 0.2,
    ordinaryWins: 0,
    delayedWins: 0,
    cable: 0.2,
    reversal: -0.07,
    failures: { raw_drone: 15, quad: 8, cartpole: 2 },
    checks: { main: false, delayed: false, promote: false, losses: [], increased: [] },
  };
  return {
    fits: 12,
    starts: 96,
    decisions: 10752,
    transfer: 6144,
    notes: round10Notes(),
    methods: {
      original: base,
      prior: { ...base, label: "Prior alone" },
      "switch-value": { ...base, label: "Switch", primary: true, pass: false, shuffle: 0.02 },
      "sequence-value": { ...base, label: "Sequence", primary: true, pass: false },
      "relative-regret": {
        ...base,
        label: "Relative ranking",
        primary: true,
        main: 0.01491,
        shuffle: 0.01486,
        transfer: 0.01201,
        wins: 11,
        pass: true,
        reward: 0.302,
        delayed: 0.196,
        ordinaryWins: 8,
        delayedWins: 6,
        cable: 0.1,
        reversal: 0.07,
        failures: { raw_drone: 14, quad: 9, cartpole: 2 },
        checks: { ...base.checks, increased: ["quad"], losses: ["moving_benefit"] },
      },
      "sequence-margin": { ...base, label: "Sequence margin" },
      "switch-win": { ...base, label: "Switch by wins" },
      "relative-direction": { ...base, label: "Relative direction" },
      "relative-residual": { ...base, label: "Relative residual", checks: { ...base.checks, promote: true } },
    },
  };
}

test("Round 10 separates missed reward, history pairing, driving, cable and ordinary failures", () => {
  const trust = sampleTrust();
  const current = { ...data, loop: undefined, proposals: undefined, trust };
  const page = render(current, "#research");
  assert.match(render(current, "#overview"), /href="#research\?group=trust"/);
  assert.equal(page, render(current, "#research?group=trust&first=relative-regret"));
  for (const invalid of ["original", "__proto__", "%3Cscript%3E", "not-a-controller"]) {
    assert.equal(page, render(current, "#research?group=trust&first=" + invalid + "&ref=prior"));
  }
  assert.equal(downloadData(current, "#research"), trust);
  assert.equal(downloadData(current, "#research?group=trust&first=prior"), trust);
  assert.equal(page.match(/<h1>/g).length, 1);
  assert.match(page, /Round 10/);
  assert.match(page, /Relative ranking vs Original/);
  assert.match(page, /gap to the best command shrank by 0.60%/);
  assert.match(page, /Passed the decision test/);
  assert.match(page, /Did not pass the driving checks/);
  assert.match(page, /The live default is unchanged/);
  assert.match(page, /10,752 decisions and 6,144 transfer decisions/);
  assert.match(page, /96 starts per body/);
  assert.match(page, /Reassigning history missed less reward/);
  assert.match(page, /Moving target feedback/);
  assert.match(page, /More failures<\/strong> · Quadcopter/);
  for (const n of ["11 / 12", "8 / 12", "6 / 12"]) assert.ok(page.includes(n));
  const measure = (label) => page.split('scope="row">' + label + "</th>")[1].split("</tr>")[0];
  assert.equal(measure("Seven main bodies"), '<td>0.014910</td><td>0.015000</td><td class="up">−0.000090</td>');
  assert.equal(measure("Reassigned history"), '<td>0.014860</td><td>0.015000</td><td class="up">−0.000140</td>');
  assert.match(measure("Four transfer bodies"), /class="down">\+0.000010/);
  assert.match(measure("Ordinary motors"), /class="up">\+0.00200/);
  assert.match(measure("40 ms motor delay"), /class="down">−0.00400/);
  assert.match(measure("Reversed goal · final 10 s"), /class="up">\+0.14000/);
  assert.match(measure("Cable · 64 commands"), /class="down">−0.10000/);
  assert.match(measure("Planar drone crashes"), /class="up">−1/);
  assert.match(measure("Quadcopter crashes"), /class="down">\+1/);
  assert.match(measure("Cart and pole falls"), /class="">0/);
  const control = render(current, "#research?group=trust&first=switch-value");
  assert.match(control, /The original pairing missed less reward/);
  assert.match(control, /Did not pass the decision test/);
  const exploratory = render(current, "#research?group=trust&first=relative-residual");
  assert.match(exploratory, /Outside the primary test/);
  assert.match(exploratory, /Passed the driving checks/);
  assert.match(exploratory, /The live default is unchanged/);
  assert.doesNotMatch(exploratory, /href="live\.html\?/);
  const older = { ...current, trust: undefined };
  assert.equal(render(older, "#research"), render(older, "#research?group=adaptationConfirm"));
  assert.equal(render(older, "#notes"), render(older, "#notes?file=round-9/README.md"));
  assert.equal(downloadData(older, "#research?group=trust").rows, data.research.groups.adaptationConfirm.rows);
  const partial = { ...current, trust: { ...trust, notes: ["round-10/live.md"] } };
  assert.match(render(partial, "#notes"), /data-file="round-10\/live.md"/);
  assert.doesNotMatch(render(partial, "#notes"), /round-10\/protocol.md/);
  assert.doesNotMatch(render(partial, "#research"), /round-10\/decisions.md/);
});

test("Round 10 keeps paired observations, repeat fits and installed files distinct", () => {
  const { pairs, repeat, reliability, recovery, installed } = data.trust;
  const page = view("#research?group=trust&first=relative-regret");
  assert.match(page, /3,072 distinct pairs/);
  assert.match(page, /4,608 fixed paths/);
  assert.ok(page.includes(num(pairs.methods["relative-regret"].D[2][0], 6)));
  assert.equal(pairs.methods["relative-regret"].different[0][0], 0);
  assert.equal(reliability.responses.length, reliability.reports.length + 1);
  assert.equal(reliability.responses[1].clean, reliability.responses[1].noisy);
  assert.equal(page.match(/class="reliability-row"/g).length, reliability.reports.length + 1);
  for (const row of reliability.responses) {
    for (const key of ["clean", "noisy"]) {
      assert.ok(row[key] >= 0 && row[key] <= 1);
      assert.ok(page.includes(num(100 * row[key], 1, false) + "%"));
    }
  }
  assert.match(page, /Did ranking work on 12 new fits/);
  assert.equal(Object.keys(repeat.methods).length, 6);
  for (const [key, row] of Object.entries(repeat.methods)) {
    assert.ok(page.includes(num(row.missed, 6, false)));
    if (key === "original") continue;
    for (const metric of ["main", "delayed", "reversal"]) {
      const wins = row.drivingWins[metric];
      assert.ok(Number.isInteger(wins) && wins >= 0 && wins <= repeat.fits);
      assert.ok(page.includes(num(row[metric], 5, false) + " (" + wins + ")"));
    }
  }
  assert.deepEqual(repeat.methods.rank.drivingWins, { main: 8, delayed: 9, reversal: 12 });
  assert.deepEqual(repeat.methods.noisy.drivingWins, { main: 7, delayed: 8, reversal: 11 });
  assert.equal(installed.starts, 96);
  assert.equal(recovery.steps, 64);
  assert.equal(recovery.paths, 4608);
  assert.equal(Object.keys(recovery.rewards).length, 7);
  assert.match(page, /What happened when the models steered/);
  for (const group of Object.values(recovery.rewards)) {
    assert.equal(Object.keys(group).length, 6);
    for (const reward of Object.values(group)) assert.ok(page.includes(num(reward, 5, false)));
  }
  assert.equal(Object.keys(installed.presets).length, 3);
  for (const key of ["r10-rank", "r10-noisy"]) {
    const config = { model: key, ...researchTrials[key], stop: 1 };
    assert.equal(config.seed, 180000);
    assert.ok(page.includes("live.html?" + new URLSearchParams(config).toString().replaceAll("&", "&amp;")));
  }
  for (const row of Object.values(installed.presets)) {
    assert.ok(page.includes(num(row.main, 5, false)));
    assert.ok(page.includes(num(row.delayed_transfer, 5, false)));
  }
  const other = view("#research?group=trust&first=prior");
  assert.doesNotMatch(other, /Did ranking work|class="reliability-row"/);
  assert.match(other, /Comparison of three fixed viewer presets/);
  for (const key of Object.keys(data.trust.methods)) {
    if (key !== "original") {
      const current = view("#research?group=trust&first=" + key);
      assert.equal(current.includes("Action matching after a surprising reward"), Object.hasOwn(pairs.methods, key));
    }
  }
});

test("Round 10 selected methods use the exact available live presets and saved note paths", () => {
  const trust = data.trust ?? sampleTrust();
  const current = { ...data, trust };
  const files = round10Notes();
  assert.deepEqual([...trust.notes].sort(), files.toSorted());
  for (const file of files) {
    const page = render(current, "#notes?file=" + file);
    assert.ok(page.includes('data-file="' + file + '"'), file);
    assert.ok(page.includes('href="/api/notes/' + file + '"'), file);
    assert.match(page, /Round 10/);
  }
  const external = "external/when-to-trust-feedback.md";
  assert.equal(noteHref("../" + external, "round-10/protocol.md"), "#notes?file=" + external);
  assert.equal(
    noteHref("#what-the-literature-adds", external),
    "#notes?file=" + external + "&section=what-the-literature-adds",
  );
  assert.equal(noteHref("../round-10/live.md", "round-9/live.md"), "#notes?file=round-10/live.md");
  assert.match(
    render(current, "#notes?file=round-10/replication-plan.md"),
    /notes\?file=round-10\/replication-plan.md/,
  );
  assert.match(render(current, "#notes?file=round-10/stress-design.md"), /notes\?file=round-10\/stress-design.md/);
  for (const key of Object.keys(trust.methods)) {
    if (key === "original") continue;
    const html = render(current, "#research?group=trust&first=" + key);
    assert.doesNotMatch(html, /undefined|NaN|Infinity|<script|onerror=|javascript:/i, key);
    assert.ok(html.includes('value="' + key + '" selected'), key);
    const model = "r10-" + key;
    const trial = researchTrials[model];
    const url = html.match(/href="live\.html\?([^"]+)"/)?.[1];
    if (!trial) {
      assert.equal(url, undefined, key);
      continue;
    }
    const params = new URLSearchParams(url.replaceAll("&amp;", "&"));
    assert.deepEqual(
      Object.fromEntries(params),
      Object.fromEntries(new URLSearchParams({ ...trial, model, stop: 1 })),
      key,
    );
  }
});

function round11Notes() {
  return readdirSync(new URL("../../research/round-11/", import.meta.url))
    .filter((name) => name.endsWith(".md"))
    .map((name) => "round-11/" + name);
}

test("Round 11 separates candidates, decisions, 20-second reward and real time", () => {
  const study = data.proposals;
  assert.deepEqual(study.primary, ["direct-select", "refine-slope", "hybrid-utility"]);
  assert.equal(study.fits, 12);
  assert.equal(study.starts, 96);
  assert.equal(study.decisions, 10752);
  assert.equal(study.transfer, 6144);
  const old = { ...data, loop: undefined };
  assert.equal(downloadData(old, "#research"), study);
  assert.match(render(old, "#overview"), /href="#research\?group=proposals"/);
  const page = view("#research?group=proposals");
  assert.equal(render(old, "#research"), render(old, "#research?group=proposals&first=refine-slope"));
  assert.equal(page, view("#research?group=proposals&first=refine-slope"));
  assert.equal(page, view("#research?group=proposals&first=baseline"));
  assert.match(page, /Round 11/);
  assert.match(page, /None of the three methods passed/);
  assert.match(page, /Fit 460 remains the live default/);
  assert.match(page, /6 of 12 fits improved/);
  assert.equal(page.match(/class="proposal-interval"/g).length, 3);
  assert.equal(page.match(/aria-current="true"/g).length, 1);
  for (const [key, row] of Object.entries(study.methods)) {
    if (key === "baseline") continue;
    const html = view("#research?group=proposals&first=" + key);
    assert.match(html, /Best available/);
    assert.match(html, /Actually picked/);
    assert.ok(html.includes(row.label + " vs Rank"));
    assert.ok(html.includes(num(row.score, 5, false)));
    assert.ok(html.includes(num(row.timing.p99, 2, false) + " ms"));
    assert.ok(html.includes(num(row.picked, 6, false)));
    assert.ok(html.includes(num(row.best, 6, false)));
    assert.equal(row.primary, study.primary.includes(key));
    assert.equal(html.includes("Does a larger search pay off?"), row.primary);
    if (row.primary) {
      for (const id of ["eleven-" + key, "wide40", "wide128"]) {
        const result = study.budgets[id];
        assert.ok(html.includes(result.label));
        assert.ok(html.includes(num(result.score.mean, 5, false)));
      }
      for (const prefix of ["rescore-", "hold-", "release-"]) {
        const result = study.followup[prefix + key];
        if (result) {
          assert.ok(html.includes(result.label));
          assert.ok(html.includes(num(result.score.mean, 5, false)));
          if (prefix !== "rescore-") {
            const model = "r11-" + prefix + key;
            const link = [...html.matchAll(/href="live\.html\?([^"]+)"/g)]
              .map((m) => Object.fromEntries(new URLSearchParams(m[1].replaceAll("&amp;", "&"))))
              .find((p) => p.model === model);
            assert.deepEqual(
              link,
              Object.fromEntries(
                Object.entries({ model, ...researchTrials[model], stop: 1 }).map(([k, v]) => [k, String(v)]),
              ),
            );
          }
        } else {
          assert.equal(key, "refine-slope");
          assert.doesNotMatch(html, /Hold and Release train/);
        }
      }
    }
    assert.equal(html.includes("diagnostic control."), !row.primary);
    assert.equal(row.eligible, false);
    const preset = researchTrials["r11-" + key];
    assert.equal(row.live, Boolean(preset));
    const live = html.match(/href="live\.html\?([^"]+)"/);
    assert.equal(Boolean(live), Boolean(preset));
    if (live)
      assert.deepEqual(
        Object.fromEntries(new URLSearchParams(live[1].replaceAll("&amp;", "&"))),
        Object.fromEntries(Object.entries({ model: "r11-" + key, ...preset, stop: 1 }).map(([k, v]) => [k, String(v)])),
      );
  }
  const fallback = { ...data, loop: undefined, proposals: undefined };
  assert.equal(render(fallback, "#research"), render(fallback, "#research?group=trust"));
  assert.equal(render(fallback, "#notes"), render(fallback, "#notes?file=round-10/README.md"));
});

test("Round 11 notebook covers all chapters, protocol links and live trials", () => {
  const files = round11Notes();
  assert.deepEqual(files.toSorted(), data.proposals.notes.toSorted());
  for (const key of files) {
    const html = view("#notes?file=" + key);
    assert.match(html, /Round 11/);
    assert.ok(html.includes('data-file="' + key + '"'));
    assert.ok(html.includes("/api/notes/" + key));
  }
  for (const [name, plan] of [
    ["cable", "cable-plan"],
    ["timing", "budget-plan"],
    ["horizon", "horizon-plan"],
    ["selection", "selection-plan"],
    ["driving", "protocol"],
  ]) {
    assert.ok(view("#notes?file=round-11/" + name + ".md").includes("notes?file=round-11/" + plan + ".md"));
  }
  assert.equal(noteHref("direct-scale.md", "round-11/direct.md"), "#notes?file=round-11/direct-scale.md");
});

function round12Notes() {
  return readdirSync(new URL("../../research/round-12/", import.meta.url))
    .filter((name) => name.endsWith(".md"))
    .map((name) => "round-12/" + name);
}

test("Round 12 ties each dashboard view to its own evidence and preserves older studies", () => {
  const loop = data.loop;
  assert.deepEqual(loop.notes.toSorted(), round12Notes().toSorted());
  assert.equal(loop.fits, 12);
  assert.equal(loop.starts, 96);
  assert.equal(loop.parameters, 101640);
  assert.match(view("#overview"), /href="#research\?group=loop"/);
  assert.equal(downloadData(data, "#research"), loop);
  assert.equal(view("#research"), view("#research?group=loop&topic=control&first=physics"));
  assert.equal(view("#research"), view("#research?group=loop&topic=constructor&first=__proto__"));
  assert.equal(downloadData(data, "#research?group=proposals"), data.proposals);
  const older = { ...data, loop: undefined };
  assert.equal(render(older, "#research?group=loop"), render(older, "#research?group=proposals"));
  assert.equal(render(older, "#notes"), render(older, "#notes?file=round-11/README.md"));
  for (const [topic, expected] of [
    ["control", ["Falls and crashes", "Fit 460 remains", num(loop.post.tests.physics.gain)]],
    ["train", ["What does physics practice buy", num(loop.stages.tests.matched.adjusted, 5, false)]],
    [
      "scale",
      [
        "What do more data and more parameters buy",
        "All eight runs",
        "All tied",
        "Wider + longer",
        "Difference in training gains",
        num(loop.capacity.tests.wider.gain),
        num(loop.capacity.interactions.interaction.gain),
      ],
    ],
    [
      "actions",
      [
        "Would a little more force help",
        "Use exchanged slope",
        num(loop.nudges.bz3072.lags["40"].original, 7),
        "Can one motor change what another should do?",
        "Inspect a pair of motors",
        num(loop.interactions.ci3072.lags["0"].mae, 6, false),
      ],
    ],
    [
      "goals",
      [
        "Follow a single goal change",
        "Which results held up across runs and live files",
        "Six planned comparisons",
        num(loop.utility.tests["changing-visible"].gain, 4),
        "Can it adapt a second time?",
        num(loop.volatility.scores.hazard.repeated.memory, 4),
      ],
    ],
    [
      "decisions",
      [
        "Does a better prediction improve the next move?",
        "Did it remember which way the motors work?",
        num(loop.consequences.first.records.amplified.own_gain, 6),
        num(loop.consequences.first.tests["effect-outcome"].adjusted, 5, false),
      ],
    ],
    [
      "transfer",
      [
        "Does it transfer to another physics engine?",
        "Acrobot",
        "Seven paired comparisons",
        num(loop.external.records.physics.tasks[0], 4, false),
      ],
    ],
    [
      "time",
      [
        "Equal-call comparisons",
        num(loop.allocation.records.learned.calls, 2, false),
        num(loop.latency.joint.p99, 3, false),
        "Can it recognize which body needs the call?",
        num(loop.requests.benefit.fresh.time_matched.gain, 6),
      ],
    ],
    [
      "estimates",
      [
        "The delay test",
        "50%",
        num(loop.calibration[0].brier, 5, false),
        num(loop.effects.bo3072["40"].brier, 5, false),
      ],
    ],
    [
      "plans",
      [
        "Does projecting several futures help",
        "Development model AG",
        num(loop.planning.intervention.all.advantage, 7),
        num(loop.planning.fresh.learned, 4),
      ],
    ],
  ]) {
    const fragment = "#research?group=loop&topic=" + topic;
    const page = view(fragment);
    assert.equal(downloadData(data, fragment), loop);
    assert.match(page, /Round 12/);
    assert.equal(page.match(/aria-pressed="true"/g).length, 1);
    assert.doesNotMatch(page, /NaN|undefined|Infinity|<script/);
    for (const text of expected) assert.ok(page.includes(text), text);
  }
  for (const key of ["physics", "direct", "adaptive"]) {
    const page = view("#research?group=loop&first=" + key);
    assert.ok(page.includes(num(loop.post.tests[key].gain)));
    assert.match(page, /live\.html\?model=r12-.*?reference=r10-rank/);
  }
  for (const k of loop.notes) {
    const page = view("#notes?file=" + k);
    assert.match(page, /Round 12/);
    assert.ok(page.includes('data-file="' + k + '"'));
  }
});

test("A motor interaction displays the selected recorded physical change and forecasts", () => {
  const examples = data.loop.interaction_examples;
  const path = "#research?group=loop&topic=actions";
  assert.equal(examples.length, 12);
  assert.equal(view(path), view(path + "&corner=__proto__"));
  assert.equal(view(path), view(path + "&corner=0"));
  assert.equal(new Set(examples.map((v) => v.body + "-" + v.lag)).size, 12);
  for (const [j, v] of examples.entries()) {
    const page = view(path + "&corner=" + j);
    assert.ok(page.includes("Start " + v.start + ", " + (v.cycle * 0.08).toFixed(2) + " s"));
    assert.notEqual(v.motor, v.other);
    assert.equal(v.flipped, Math.min(...v.actual.map(Math.abs)) > 1e-5 && v.actual[0] * v.actual[1] < 0);
    for (const a of [v.actual, v.predicted.ci3072, v.predicted.ci3072_local]) {
      for (const x of a) assert.ok(page.includes(Math.abs(x) > 1e-5 ? num(x, 6) : "Tiny"));
    }
    assert.doesNotMatch(page, /NaN|undefined|<script/);
  }
});

test("A reversal trace always comes from the chosen family and the first independent example", async () => {
  const { moveLoopMarker } = await import("../watch/static/study-loop.js");
  const sample = data.loop.utility.example;
  assert.equal(sample.seed, 460000);
  assert.equal(sample.init, 201260);
  assert.equal(sample.rank, 1020);
  assert.equal(sample.step_ms, 200);
  const route = "#research?group=loop&topic=goals";
  assert.equal(view(route + "&goalWorld=__proto__&goalPolicy=constructor"), view(route));
  assert.deepEqual(Object.keys(sample.series).sort(), ["contact", "lattice", "rotors", "slide"]);
  for (const [family, series] of Object.entries(sample.series)) {
    assert.equal(Object.keys(series).length, 6);
    for (const [key, curves] of Object.entries(series)) {
      assert.equal(curves[0].length, 100);
      assert.equal(curves[1].length, 100);
      assert.deepEqual(curves[0].slice(0, 50), curves[1].slice(0, 50));
      const page = view(route + "&goalWorld=" + family + "&goalPolicy=" + key);
      assert.ok(page.includes('data-curves="' + JSON.stringify(curves) + '"'));
      const link = "live.html?body=hidden-" + family + "&amp;model=";
      assert.ok(page.includes(link + "r12-changing&amp;reference=r12-visible&amp;seed=460000&amp;stop=1"));
      assert.ok(
        page.includes(
          link + (key === "rank" ? "r12-changing&amp;reference=r10-rank" : "r12-" + key + "&amp;reference=previous"),
        ),
      );
    }
  }
  const [a, b] = sample.series.slide.changing;
  const elts = {
    ".loop-marker": { style: {} },
    "[data-sample=time]": {},
    "[data-sample=current]": {},
    "[data-sample=old]": {},
  };
  const control = {
    value: "99",
    dataset: { curves: JSON.stringify([a, b]) },
    closest: () => ({ querySelector: (k) => elts[k] }),
    setAttribute(k, v) {
      this[k] = v;
    },
  };
  moveLoopMarker(control);
  assert.equal(elts[".loop-marker"].style.left, "99.5%");
  assert.equal(control["aria-valuetext"], "19.8–20.0 s");
  assert.equal(Number(elts["[data-sample=current]"].textContent), Number(a[99].toFixed(3)));
  assert.equal(Number(elts["[data-sample=old]"].textContent), Number(b[99].toFixed(3)));
});

test("The control guide compares the viewer files separately from independent training runs", () => {
  const { frequency } = data.loop;
  const panel = view("#research?group=loop&topic=control").split("Try Long Changing in 3D")[1].split("Which bodies improved?")[0];
  for (const k of ["long_changing", "rank"]) {
    for (const field of ["ordinary", "reversal"]) assert.ok(panel.includes(num(frequency.installed[k][field], 4)));
  }
  assert.ok(panel.includes("viewer file " + (frequency.fixedPass ? "passed" : "missed")));
  assert.ok(panel.includes("the method " + (frequency.acrossRuns ? "passed" : "missed")));
  assert.match(panel, /r12-long-changing.*?body=rover.*?reference=r12-long-mixed.*?seed=1120000/);
  assert.match(panel, /model=r12-long-changing&amp;reference=previous&amp;seed=1120000/);
  assert.match(panel, /topic=scale&amp;goalPractice=frequency/);
});

test("Eight viewer rounds separate late reward and time to first failure on each counted body", () => {
  const { scores, visits } = data.loop.endurance;
  assert.equal(visits, 7 * 96 * 7 * 2);
  const root = "#research?group=loop&topic=control";
  assert.equal(view(root), view(root + "&falls=constructor"));
  for (const body of ["raw_drone", "cartpole", "quad"]) {
    const panel = view(root + "&falls=" + body).split("What happens if I leave it running?")[1];
    assert.match(panel, /First failure/);
    assert.match(panel, /endurance\.md/);
    for (const v of Object.values(scores)) {
      assert.equal(v.rounds.length, 8);
      assert.equal(v.failures[body].visits, 192);
      assert.ok(panel.includes(num(v.late, 4)));
      assert.ok(panel.includes(num(v.failures[body].seconds, 2, false) + " s"));
    }
  }
});

test("Flight and transfer keep delay, counts, privileged controls and outside tasks distinct", () => {
  const c = data.loop.coverage;
  const root = "#research?group=loop&topic=coverage";
  assert.equal(view(root), view(root + "&rigBody=constructor&rigLag=999"));
  for (const [body, table] of Object.entries(c.panels)) {
    for (const j of [0, 1]) {
      const screen = view(root + "&rigBody=" + body + "&rigLag=" + j * 40);
      const panel = screen.split("Can it fly and keep its other skills?")[1].split("Which changes held up")[0];
      assert.equal(panel.includes("Privileged expert"), !!table.expert);
      assert.equal(panel.includes("Above zero command"), !!table.zero);
      assert.equal(panel.includes("Clear visits"), !!table.lag.clear);
      for (const v of Object.values(table)) {
        assert.ok(panel.includes(num(v.rewards[j], 4)));
        if (v.clear) assert.ok(panel.includes(v.clear[j] + " / 96"));
      }
      assert.ok(screen.includes(num(c.external.large.idle, 4)));
      assert.ok(screen.includes(num(c.external.standard.lag, 4)));
      for (const id of ["r12-lag", "r12-focus"]) {
        assert.ok(screen.includes("model=" + id + "&amp;body=raw_drone"));
        assert.ok(screen.includes("seed=1300000&amp;delay=" + j * 40 + "&amp;stop=1"));
      }
      assert.match(screen, /coverage-transfer\.md/);
      assert.doesNotMatch(screen, /NaN|undefined/);
    }
  }
});

test("Flight files compare the exact viewer entries on the same starts and distinguish the two delays", () => {
  const files = data.loop.physical_fixed;
  const root = "#research?group=loop&topic=coverage&physical=files";
  assert.equal(view(root), view(root + "&flightFile=constructor&rigLag=20"));
  assert.equal(files.candidate, "preserve");
  assert.equal(files.passed, files.files.preserve.both);
  assert.equal(Object.keys(files.files).length, 8);
  for (const [k, file] of Object.entries(files.files)) {
    if (k === "fit460" || k === "rank") {
      assert.equal(file.both, null);
      continue;
    }
    for (const d of [0, 1]) {
      const screen = view(root + "&flightFile=" + k + "&rigLag=" + d * 40);
      assert.match(screen, /physical-fixed-design\.md/);
      assert.ok(screen.includes("model=" + file.model + "&amp;reference="));
      assert.ok(screen.includes("seed=1380000&amp;stop=1&amp;body=raw_drone&amp;delay=" + d * 40));
      assert.ok(screen.includes(num(file.flight.mean[d], 4)));
      assert.ok(screen.includes(file.flight.clear[d] + " / 96"));
      assert.ok(screen.includes(num(file.reversal, 4)));
      for (const ref of ["fit460", "rank"]) {
        const test = files.tests[k + "-" + ref];
        assert.ok(screen.includes(num(test.adjusted, 5, false)));
        assert.ok(screen.includes(test.positive + " / 12"));
      }
    }
  }
});

test("Air time uses the right delay, horizon and hover reference", () => {
  const root = "#research?group=loop&topic=coverage&rigBody=raw_drone";
  assert.equal(view(root), view(root + "&airTime=constructor"));
  for (const delay of [0, 40]) {
    for (const length of [20, 60]) {
      const page = view(root + "&rigLag=" + delay + "&airTime=" + length);
      const section = page.split("Staying up or following the target?")[1].split("Which changes held up")[0];
      assert.match(section, /Hover at launch/);
      for (const records of Object.values(data.loop.flight.rows)) {
        const row = records[length + "_" + delay];
        assert.ok(section.includes(num(row.rate, 2, false)));
        assert.ok(section.includes(num(row.reward, 4)));
        assert.ok(section.includes(row.free + " / " + row.visits));
      }
    }
  }
  assert.doesNotMatch(view("#research?group=loop&topic=coverage&rigBody=quad"), /Hover at launch/);
});

test("The new file controls and challenger tests refer to the displayed training and timing", () => {
  const { loop } = data;
  const files = view("#research?group=loop&topic=control");
  assert.match(files, /actual viewer files/);
  assert.match(files, /96 new starts/);
  for (const record of Object.values(loop.installed.records)) {
    assert.ok(files.includes(num(record.reversal, 4)));
  }
  for (const [key, study] of Object.entries(loop.consequences)) {
    const page = view("#research?group=loop&topic=decisions&decisionSet=" + key);
    assert.match(page, /Can it recognize a better alternative/);
    assert.match(page, /Can it recognize its own mistakes/);
    assert.match(page, /Equal body weight/);
    for (const v of Object.values(loop.assessment[key])) {
      assert.ok(page.includes(num(100 * v.equal, 1, false) + "%"));
      assert.ok(page.includes(num(v.error_vs_reassigned, 8)));
      assert.ok(page.includes(num(v.probability_vs_constant, 6)));
    }
    assert.match(page, /Does looking at more actions help/);
    assert.deepEqual(Object.keys(loop.breadth[key]), Object.keys(study.records));
    for (const [k, r] of Object.entries(loop.breadth[key])) {
      const selected = view(
        "#research?group=loop&topic=decisions&decisionSet=" + key + "&searchLag=1&searchModel=" + k,
      );
      for (const id of ["random_vs_direct", "targeted_vs_direct", "targeted_realized"])
        assert.ok(selected.includes(num(r[id][1], 6)));
      assert.ok(Math.abs(r.targeted_vs_direct[1] - r.random_vs_direct[1] - r.targeted_realized[1]) < 1e-10);
      assert.match(selected, /Can it separate the two best actions/);
      const pair = loop.shortlist[key][k][1];
      for (const field of ["shortlist", "final", "advantage"]) assert.ok(selected.includes(num(pair[field], 6)));
      for (const field of ["top", "all"])
        if (pair[field] !== null) assert.ok(selected.includes(num(pair[field] * 100, 1, false) + "%"));
      for (const id of ["predicted", "realized", "possible"]) {
        assert.equal(r[id][1].length, 7);
        assert.equal(r[id][1][0], 0);
        for (const v of r[id][1]) assert.ok(selected.includes(num(v, 6)));
      }
      assert.doesNotMatch(selected, /NaN|undefined|Infinity|<script/);
    }
    for (const row of Object.values(study.records)) {
      assert.equal(row.challengers.length, 2);
      for (const check of row.challengers) {
        assert.ok(page.includes(num(check.single_gain, 6)));
        for (const field of ["weighted", "keep", "upside", "downside"]) {
          const value = check[field];
          if (value !== null) assert.ok(page.includes(num(value * 100, 1, false) + "%"));
        }
      }
    }
    assert.doesNotMatch(page, /NaN|undefined|<script/);
  }
});

test("Round 12 measurements link to the protocol for their experiment", () => {
  for (const [result, design] of Object.entries({
    actor: "actor",
    teaching: "teaching",
    "silent-value": "silent-value",
    assessment: "assessment",
    purposes: "purposes",
    shortlist: "shortlist",
    scaling: "capacity",
    consequences: "consequence",
  })) {
    const page = view("#notes?file=round-12/" + result + ".md");
    assert.ok(page.includes('href="#notes?file=round-12/' + design + '-design.md">Experiment design'));
  }
});

test("A purpose switch always scores all feedback conditions against the same target", () => {
  const { wrong, records } = data.loop.purposes;
  const base = "#research?group=loop&topic=goals&purpose=";
  for (const [target, other] of Object.entries(wrong)) {
    const page = view(base + target);
    assert.match(page, /What if only the purpose changes/);
    for (const [key, record] of Object.entries(records)) {
      assert.ok(page.includes(num(record.muted[target], 4)));
      if (["idle", "random"].includes(key)) continue;
      assert.ok(page.includes(num(record[target][target], 4)));
      assert.ok(page.includes(num(record[other][target], 4)));
      if (target === "combined") {
        assert.ok(page.includes(num((record.combined.both - record.seek.both) * 100, 1) + " pp"));
      }
      assert.ok(page.includes(num(record[target].wall * 100, 1, false) + "%"));
    }
  }
  assert.equal(view(base + "__proto__"), view(base + "avoid"));
});

test("Training shows gains in all paired runs at the same update count", () => {
  const { records, tests } = data.loop.external.equal;
  const page = view("#research?group=loop&topic=train");
  const gains = tests["equal-direct"].blocks;
  assert.equal(gains.length, data.loop.fits);
  assert.match(page, /Can physics replace some goal practice/);
  assert.match(page, /href="#research\?group=loop&amp;topic=transfer"/);
  for (const [i, v] of gains.entries()) {
    assert.ok(Math.abs(records.equal.blocks[i] - records.direct.blocks[i] - v) < 1e-10);
    for (const a of [v, records.equal.blocks[i], records.direct.blocks[i]]) assert.ok(page.includes(num(a, 4)));
  }
  const pairs = [...gains].sort((a, b) => a - b);
  assert.ok(page.includes(num((pairs[5] + pairs[6]) / 2, 3)));
});

test("Training shows later steering and matched control schedules", () => {
  const { records, terms, tests } = data.loop.teaching;
  const page = view("#research?group=loop&topic=train");
  assert.match(page, /next batch teach us what to predict/);
  for (const [k, v] of Object.entries(records)) {
    assert.ok(page.includes(num(v.mean, 4)));
    assert.ok(page.includes(num(v.transfer, 4)));
    assert.ok(page.includes(num(v.motion, 5, false)));
    if (k === "learned") continue;
    const paired = tests[k].mean;
    assert.ok(Math.abs(records.learned.mean - v.mean - paired.gain) < 1e-10);
    assert.ok(page.includes(num(paired.gain, 4)));
  }
  for (const key of ["first", "last", "mean"]) {
    const multipliers = Object.values(terms).map((v) => v[key]);
    assert.ok(Math.abs(multipliers.reduce((a, b) => a + b, 0) - 3) < 1e-6);
    for (const v of multipliers) assert.ok(page.includes(num(v, 3, false)));
  }
});

test("Motor update results compare each forecast with the simulator and reassignment", () => {
  for (const [series, records] of Object.entries(data.loop.actor)) {
    const topic = series === "teaching" ? "train" : "decisions&decisionSet=" + series;
    const page = view("#research?group=loop&topic=" + topic);
    assert.match(page, /Would the predictions teach a useful movement/);
    for (const v of Object.values(records)) {
      for (const k of ["command", "parameters"]) assert.ok(page.includes(num(v[k], 3)));
      for (const k of ["forecast", "real", "reassigned"]) assert.ok(page.includes(num(v[k] * 1e6, 3)));
    }
  }
});

test("Private timing distinguishes short interventions from complete lives", () => {
  const page = view("#research?group=loop&topic=plans");
  assert.match(page, /At a single instant we made three copies/);
  for (const windows of Object.values(data.loop.silent_value)) {
    for (const row of Object.values(windows)) {
      for (const k of ["none", "one", "two", "reassigned"]) assert.ok(page.includes(num(row[k], 6)));
      assert.ok(row.hindsight <= 1e-12);
      assert.ok(page.includes(num(-row.hindsight, 6, false)));
    }
  }
});

test("Motor input comparisons show every noise schedule with a fixed action clock", () => {
  const loop = data.loop;
  const page = view("#research?group=loop&topic=train");
  assert.match(page, /tell the motors apart/);
  for (const key of ["direct", "physics", "mixed"]) {
    for (const id of ["usual", "fast", "slow", "fixed", "zero", "shared"])
      assert.ok(page.includes(num(loop.motor_noise[key][id], 4)));
  }
});

test("New physics separates the sensitivity analyses from held-out bodies and paid thinking", () => {
  const { loop } = data;
  const base = "#research?group=loop&topic=transfer";
  const page = view(base);
  assert.match(page, /same 48 starts/);
  assert.match(page, /larger bodies/);
  assert.match(page, /Was it just more training/);
  assert.ok(page.includes(num(loop.external.crossed.tests["physics-direct"].gain, 4)));
  for (const entry of Object.values(loop.external.unseen.records)) {
    assert.ok(page.includes(num(entry.mean, 4, false)));
  }
  for (const entry of Object.values(loop.external.response.external.methods)) {
    for (const n of Object.values(entry.means)) assert.ok(page.includes(num(n, 5, false)));
  }
  assert.equal(view(base + "&transferModel=__proto__"), page);
  for (const k of ["mixed", "direct", "rank40", "visible", "changing"]) {
    const selected = view(base + "&transferModel=" + k);
    assert.doesNotMatch(selected, /NaN|undefined|Infinity|<script/);
    for (const n of loop.external.records[k].tasks) assert.ok(selected.includes(num(n, 4, false)));
  }
  const plans = view("#research?group=loop&topic=plans");
  assert.match(plans, /learn when to think between readings/);
  assert.equal(Object.keys(loop.private_timing.tests).length, 5);
  for (const key of ["metered", "exchanged", "none", "one", "two", "practice", "parent"]) {
    for (const group of ["main", "transfer"])
      assert.ok(plans.includes(num(loop.private_timing.records[key][group].net, 5)));
  }
  assert.match(plans, /update its memory/);
  assert.match(plans, /on the right occasions/);
  assert.equal(Object.keys(loop.spare_exchange).length, 8);
  for (const [k, row] of Object.entries(loop.spare_exchange)) {
    const v = loop.spare[k];
    for (const n of [row.main.gain, row.transfer.gain, v.learned.transfer - v.none.transfer])
      assert.ok(plans.includes(num(n, 4)));
  }
  for (const row of Object.values(loop.spare)) {
    if (!row.learned) continue;
    for (const arm of ["learned", "age", "shuffled", "even", "none"]) assert.ok(plans.includes(num(row[arm].mean, 4)));
    assert.ok(plans.includes(num(row.learned.transfer, 4)));
  }
});

test("Warm-up separates retained predictions, actual decisions and the final control comparisons", () => {
  const base = "#research?group=loop&topic=retention";
  const w = data.loop.warmup;
  assert.equal(view(base + "&checkpoint=constructor&retained=__proto__"), view(base));
  assert.equal(Object.keys(w.labels).length, 6);
  for (const stage of ["warm","goals","online"]) {
    for (const metric of ["main","additional","motion","reward","order","choice","failures"]) {
      const page = view(base + "&checkpoint=" + stage + "&retained=" + metric);
      const chart = page.split("129 weights can move first")[0];
      for (const [k,v] of Object.entries(w.stages[stage])) {
        assert.ok(chart.includes(w.labels[k]), k);
        const x = v[metric];
        const display = metric === "failures" ? x.toLocaleString("en-US") :
          metric === "order" ? num(x *100,1,false)+"%" : num(x, metric==="choice"?6:4, !["motion","reward"].includes(metric));
        assert.ok(chart.includes(display), stage + " " + k + " " + metric);
      }
      for (const t of Object.values(w.tests)) assert.ok(page.includes(num(t.adjusted,5,false)));
      for (const v of Object.values(w.transfer)) {
        assert.ok(page.includes(num(v.standard,4)));
        assert.ok(page.includes(num(v.large,4)));
      }
      assert.ok(page.includes("round-12/warm-transfer.md"));
    }
  }
});

test("Failure counts stay attached to each model and body at both motor delays", () => {
  const base = "#research?group=loop&topic=retention";
  assert.equal(view(base+"&stabilitySet=constructor"),view(base));
  for (const [key,study] of Object.entries(data.loop.stability)) {
    const page = view(base+"&stabilitySet="+key).split("Do the models lose control more often?")[1];
    for (const v of Object.values(study.records)) {
      const cells = ["raw_drone","cartpole","quad"].map((b)=>v.ordinary[b]+v.delayed_failures[b]);
      assert.equal(cells.reduce((a,b)=>a+b,0),v.total);
      const values = [...cells,v.total].map(v=>v.toLocaleString("en-US"));
      assert.ok(page.split("</tr>").some(row=>values.every(n=>row.includes(">"+n+"<"))), key);
    }
    assert.ok(page.includes("round-12/stability.md"));
    if(key.startsWith("frequency"))assert.ok(page.includes("seed=1120005"));
  }
});

test("Practice length compares matched worlds, early and late, with independent reading rates", () => {
  const base = "#research?group=loop&topic=scale";
  assert.equal(view(base + "&practiceWorlds=constructor&practiceMetric=__proto__"), view(base));
  for (const g of ["all", "stationary", "stabilize"]) {
    for (const m of ["reward", "requests"]) {
      const render = (study) => view(base + "&clockStudy=" + study + "&practiceWorlds=" + g + "&practiceMetric=" + m)
        .split("What if the training worlds keep running?")[1].split("Full time course")[0];
      const panel = render("refit") + render("exposure");
      assert.match(panel, /First 2.56 s/);
      assert.match(panel, /Last 10 s/);
      assert.equal(panel.includes("Would more readings help later?"), m === "reward");
      if (m === "reward") {
        const late = data.loop.laterReadings[g];
        const comparison = panel.split("Would more readings help later?")[1];
        assert.ok(comparison.includes(num(late.idle, 5)));
        for (const k of ["longer","expanded"]) {
          for (const v of Object.values(late[k])) assert.ok(comparison.includes(num(v, 5)));
          assert.equal(late[k].requested, data.loop.practiceLength[k][g].reward.late);
        }
      }
      for (const row of Object.values(data.loop.practiceLength)) {
        for (const value of Object.values(row[g][m])) {
          assert.ok(panel.includes(m === "reward" ? num(value, 5) : num(value * 100, 1, false) + "%"));
        }
      }
    }
  }
});

test("Lifetimes separates practice duration, elapsed time and transfer", () => {
  const base = "#research?group=loop&topic=lifetimes";
  const study = data.loop.lifetime;
  assert.deepEqual(study.seconds,[2.56,10.24,20,40.96,163.84,327.68,655.36]);
  const panel = view(base);
  assert.equal(view(base+"&lifePractice=constructor&lifeReference=__proto__&lifeBody=toString&lifeMetric=bogus"),panel);
  assert.match(panel,/Can it keep going for eleven minutes/);
  assert.match(panel,/Across eight independent runs/i);
  assert.match(panel,/655.36 s/);
  assert.match(panel,/14 tasks/);
  for (const [k,v] of Object.entries(study.records)) {
    const root=base+"&lifePractice="+k;
    assert.equal(view(root+"&lifeReference="+k),view(root));
    for (const group of ["main","extra","cartpole","wheel"]) {
      for (const metric of ["reward","calls","crashes"]) {
        const page=view(root+"&lifeBody="+group+"&lifeMetric="+metric+"&lifeReference=longer");
        const trace=page.split('class="loop-trace loop-life"')[1].split("Which changes held up")[0];
        const data=v.groups[group][metric];
        assert.equal(data.length,study.seconds.length);
        for (const [j,x] of data.entries()) {
          const value=metric==="reward" ? num(x,4) : metric==="calls" ? num(x*100,1,false)+"%" : num(60*x/study.seconds[j],2,false);
          assert.ok(trace.includes(value),[k,group,metric,j,value].join(" "));
        }
        assert.ok(page.includes(num(v.transfer.standard,4)));
        assert.ok(page.includes(num(v.transfer.large,4)));
      }
    }
  }
});

test("Body and memory training use separate paired comparisons from practice duration", () => {
  const all=view("#research?group=loop&topic=lifetimes");
  const section=all.split("What should carry over during practice?")[1].split("Does older memory help")[0];
  const d=data.loop.continuity;
  assert.deepEqual(Object.keys(d.tests).sort(),["body","exchange","memory"]);
  for (const [k,v] of Object.entries(d.scores)) {
    assert.ok(section.includes(d.labels[k]));
    for (const x of Object.values(v)) assert.ok(section.includes(num(x,4)));
  }
  for (const test of Object.values(d.tests)) assert.ok(section.includes(num(test.adjusted,5,false)));
  assert.equal(d.scores.s64.mean,data.loop.lifetime.records.s64.groups.main.reward.at(-1));
  assert.equal(d.scores.s4096.late,data.loop.lifetime.records.s4096.groups.main.late);
});

test("Removing old recurrent state keeps matching starting histories and the two body groups distinct", () => {
  const base="#research?group=loop&topic=lifetimes";
  const {age,records}=data.loop.historyProbe;
  assert.deepEqual(age,[2.56,20,163.84,327.68]);
  assert.equal(view(base+"&historyModel=constructor&historySet=constructor&historyMetric=__proto__"),view(base));
  for (const [k,row] of Object.entries(records)) {
    for (const [g,arms] of Object.entries(row)) {
      for (const field of ["prefix","mean","late","requests","crashes"]) {
        const page=view(base+"&historyModel="+k+"&historySet="+g+"&historyMetric="+field);
        const panel=page.split("Does older memory help the next twenty seconds?")[1];
        assert.equal(arms.actual[field][0],arms.recent[field][0]);
        for (const arm of Object.values(arms)) {
          for (const v of arm[field]) {
            const value=field==="requests" ? num(v*100,1,false)+"%" : num(v,4,field!=="crashes");
            assert.ok(panel.includes(value),[k,g,field,value].join(" "));
          }
        }
      }
    }
  }
});

test("Testing wider models with requested readings keeps calls separate from physical reward", () => {
  const base = "#research?group=loop&topic=scale";
  assert.equal(view(base + "&readings=__proto__"), view(base));
  assert.equal(view(base + "&clockStudy=constructor"), view(base));
  assert.equal(view(base + "&clockChoice=__proto__"), view(base));
  for (const study of ["cadence", "refit", "exposure"]) {
  for (const [k,v] of Object.entries(data.loop[study].timeline)) {
    if (k === "longer") continue;
    const trend = view(base + "&clockStudy=" + study + "&clockChoice=" + k).split("Requests by interval")[1].split("</details>")[0];
    assert.ok(trend.includes("225–250"));
    for (const rate of v) assert.ok(trend.includes(num(rate * 100, 1, false) + "%"));
    const calls = data.loop[study].records[k].requested.calls;
    assert.ok(Math.abs(1 + v.reduce((t,y,i) => t+y*(i===7?26:32),0)/250 - calls) < 1e-10);
  }
  for (const [metric, calls] of [["mean", "calls"], ["transfer", "extra_calls"]]) {
    const panel = view(base + "&clockStudy=" + study + "&readings=" + metric)
      .split("What if the network chooses when to read again?")[1]
      .split("Does the motion forecast")[0];
    assert.ok(panel.includes("round-12/" + study + ".md"));
    assert.equal(panel.includes("Half rate vs wider"), study === "refit");
    assert.equal(panel.includes("Full long visits vs short visits"), study === "exposure");
    for (const row of Object.values(data.loop[study].records)) {
      for (const arm of Object.values(row)) assert.ok(panel.includes(num(arm[metric], 4)));
      assert.ok(panel.includes(num(row.requested[calls], 3, false)));
      assert.ok(Math.abs(row.requested[calls] - row.traded[calls]) < 1e-10);
    }
  }
  }
});

test("Longer goal practice separates independent fits, transfer and fixed viewer files", () => {
  const base = "#research?group=loop&topic=scale";
  const d = data.loop.duration;
  assert.equal(view(base + "&growth=__proto__"), view(base));
  assert.equal(view(base + "&goalPractice=constructor"), view(base));
  const second = view(base + "&goalPractice=frequency&growth=reversal");
  assert.match(second, /Reversal vs longer \+ mixed/);
  assert.match(second, /body=hidden-slide&amp;model=r12-long-changing&amp;reference=previous&amp;seed=1120000/);
  assert.ok(second.includes("round-12/frequency-fixed.md"));
  for (const row of Object.values(data.loop.frequency.records)) assert.ok(second.includes(num(row.reversal, 4)));
  assert.equal(Object.keys(d.installed).length, 5);
  assert.equal(Object.keys(d.records).length, 7);
  for (const metric of ["ordinary", "reversal", "previous", "additional", "standard", "large"]) {
    const section = view(base + "&growth=" + metric).split("Can one controller keep both improvements?")[1];
    const chart = section.split('class="table-wrap"')[0];
    for (const record of Object.values(d.records)) {
      if (metric in record) assert.ok(chart.includes(num(record[metric], 4)));
    }
    for (const row of Object.values(d.installed)) {
      assert.ok(section.includes(num(row.ordinary, 4)));
      assert.ok(section.includes(num(row.reversal, 4)));
    }
    assert.ok(section.includes("body=hidden-slide&amp;model=r12-long-mixed&amp;reference=previous"));
    assert.ok(section.includes("round-12/duration-fixed.md"));
  }
});

test("A good action now and a good action later use the same seven-command trial", () => {
  const base = "#research?group=loop&topic=decisions&decisionSet=first";
  const initial = view(base);
  assert.match(initial, /Does the quickest win last/);
  assert.equal(view(base + "&horizonWorld=__proto__&horizon=3"), initial);
  for (const [k, windows] of Object.entries(data.loop.horizons)) {
    const visit = base + "&horizonWorld=" + k;
    for (const [span, rows] of Object.entries(windows)) {
      const page = view(visit + "&horizon=" + span);
      const chart = page.split("Does the quickest win last?")[1].split('class="table-wrap"')[0];
      for (const v of Object.values(rows)) assert.ok(chart.includes(num(v, 5)));
      assert.ok(rows["best" + span] >= rows.forecast && rows["best" + span] >= 0);
    }
  }
  assert.doesNotMatch(view("#research?group=loop&topic=decisions&decisionSet=scaled"), /Does the quickest win last/);
  const scaled = view("#research?group=loop&topic=decisions&decisionSet=scaled");
  assert.match(scaled, /model=r12-action-long&amp;body=arm&amp;reference=r12-changes-long/);
  assert.match(scaled, /model=r12-changes-long&amp;reference=r12-changes-short&amp;seed=575000/);
});

test("Comparisons of request training keep each controller's own schedules", () => {
  const base = "#research?group=loop&topic=plans";
  const { depth } = data.loop;
  assert.equal(depth.decisions, 1920);
  assert.equal(Object.keys(depth.tests).length, 7);
  const initial = view(base);
  assert.match(initial, /Can the network learn when thinking is worth the cost/);
  assert.equal(view(base + "&depthMethod=__proto__"), initial);
  for (const [k, rows] of Object.entries(depth.rows)) {
    assert.ok(initial.includes(num(rows.requested.mean, 4)));
    const pane = view(base + "&depthMethod=" + k)
      .split("<details open><summary>Test the same network with different schedules")[1]
      .split("</details>")[0];
    for (const [key, v] of Object.entries(rows))
      if (key !== "parent") {
        assert.ok(pane.includes(num(v.net, 5)));
        assert.ok(pane.includes(num(v.transfer, 5)));
      }
  }
});

test("The learned horizon view distinguishes a prediction span from reward weights", () => {
  const base = "#research?group=loop&topic=train";
  const { terms, records } = data.loop.temporal;
  const initial = view(base);
  assert.equal(view(base + "&durationStage=__proto__"), initial);
  for (const entry of Object.values(records)) {
    assert.ok(initial.includes(num(entry.mean, 4)));
    assert.ok(initial.includes(num(entry.transfer, 4)));
  }
  for (const [stage, v] of Object.entries(terms)) {
    const page = view(base + "&durationStage=" + stage);
    assert.ok(page.includes("Mean prediction span " + num(v.duration_ms, 0, false) + " ms"));
    assert.ok(page.includes(num(100 * v.impulse.slice(0, 4).reduce((a, b) => a + b, 0), 1, false) + "%"));
    assert.ok(Math.abs(v.impulse.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  }
  assert.ok(Math.abs(terms.uniform.duration_ms - 660) < 1e-10);
  assert.ok(Math.abs(terms.uniform.reward_ms - 350) < 1e-10);
});

test("Physical follow-up separates delay, previous skills and longer flights", () => {
  const panel = data.loop.refinement;
  const root = "#research?group=loop&topic=coverage&physical=skills";
  assert.equal(view(root), view(root + "&rigBody=constructor&airTime=bad&rigLag=20"));
  for (const [body, scores] of Object.entries(panel.panels)) {
    for (const delay of [0, 40]) {
      const shown = view(root + "&rigBody=" + body + "&rigLag=" + delay + "&airTime=60");
      const entries = shown.split("Where did performance change?")[1].split("Which changes held up?")[0];
      assert.equal(entries.includes("Hover at launch"), body === "raw_drone");
      assert.equal(entries.includes("Clear visits"), !!scores.parent.events);
      assert.equal(entries.includes("Privileged expert"), !!scores.expert);
      for (const v of Object.values(scores)) assert.ok(entries.includes(num(v.rewards[delay / 40], 4)));
      if (body === "raw_drone") {
        for (const records of Object.values(panel.flight)) {
          const v = records[delay + "_60"];
          assert.ok(entries.includes(num(v.reward, 4)));
          assert.ok(entries.includes(v.free + " / " + v.visits));
        }
      }
      assert.ok(shown.includes(num(panel.means.preserve.old, 4)));
      assert.ok(shown.includes(num(panel.external.standard.varied, 4)));
      assert.match(shown, /refinement-transfer\.md/);
      assert.match(shown, /Varied − Preserve/);
    }
  }
});

test("Learning from falls separates numerical checks, trained comparisons, intermediate files and order", () => {
  const root = "#research?group=loop&topic=coverage&physical=learning";
  const s = data.loop.recovery;
  const basic = view(root);
  assert.equal(basic, view(root + "&flightPractice=constructor&rigLag=20"));
  assert.equal(basic, view(root + "&practiceBody=__proto__"));
  for (const [body, record] of Object.entries(s.curves[0].bodies)) {
    const side = view(root + "&practiceBody=" + body).split("Inspect motor commands")[1].split("Every intermediate file")[0];
    for (const v of record.saturation) assert.ok(side.includes(num(v * 100, 1, false) + "%"));
    for (const v of record.reward) assert.ok(side.includes(num(v, 4)));
  }
  assert.match(basic, /Attached Focus − Focus/);
  assert.match(basic, /recovery-design\.md/);
  for (const key of ["original", "attached"]) {
    const row = s.derivative.finite.all[key];
    assert.ok(basic.includes(num(row.gain, 6)));
  }
  for (const v of Object.values(s.tests)) assert.ok(basic.includes(num(v.adjusted, 5, false)));
  for (const { paired: v } of Object.values(s.order)) {
    assert.ok(basic.includes("<td>" + v.gained + "</td><td>" + v.reduced + "</td><td>" + v.erased + "</td>"));
  }
  for (const k of new Set(s.curves.filter((r) => r.step).map((r) => r.case))) {
    for (const d of [0, 1]) {
      const shown = view(root + "&flightPractice=" + k + "&rigLag=" + d * 40);
      const part = shown.split("What changed during practice?")[1].split("Did the next four updates")[0];
      assert.ok(part.includes("flight at " + d * 40 + " ms"));
      for (const row of s.curves.filter((r) => r.case === k || r.case === "parent")) {
        assert.ok(part.includes(num(row.air[d], 4)));
        assert.ok(part.includes(row.clear[d] + " / 24"));
      }
      assert.match(part, /coverage-curves\.md/);
    }
  }
});

test("Sample count ties visits, gradients, clipping and training hardware to their source rows", () => {
  const root = "#research?group=loop&topic=coverage&physical=counts";
  const initial = view(root);
  const percent = (v) => num(v * 100, 1, false) + "%";
  assert.equal(initial, view(root + "&sampleCheck=constructor"));
  assert.match(initial, /All scores use 24 starts/);
  assert.match(initial, /equal ticks and scaled rate/);
  assert.match(initial, /320 · scaled rate/);
  assert.match(initial, /1,024 · lower rate/);
  for (const row of Object.values(data.loop.batch_scale)) {
    for (const v of [...row.flight, row.other, row.hidden]) assert.ok(initial.includes(num(v, 4)));
    assert.ok(initial.includes(row.clear.join(" / ")));
  }
  const budget = view(root + "&sampleCheck=budget");
  assert.match(budget, /Separate runs with completed schedules/);
  assert.match(budget, /Step 4,096 of 16,384/);
  const effect = data.loop.batch_scale.long_run.vs_extended;
  for (const v of [effect.gain, effect.low, effect.high]) assert.ok(budget.includes(num(v, 4)));
  for (const change of [data.loop.batch_scale.step_8192.vs_step_4096, data.loop.batch_scale.long_run.vs_step_8192]) {
    assert.ok(budget.includes(num(change.low, 4) + " to " + num(change.high, 4)));
    assert.ok(budget.includes(num(change.gain, 4)));
  }
  assert.equal(budget.includes("did not clear"), effect.gain <= 0.1);
  for (const id of ["gentle", "extended", "step_1024", "step_2048", "step_4096", "step_8192", "long_run"]) {
    const row = data.loop.batch_scale[id];
    for (const v of [row.motor.early, row.bodies.rover, row.hidden]) assert.ok(budget.includes(num(v, 4)));
  }
  const gradient = view(root + "&sampleCheck=gradient");
  assert.match(gradient, /Lag after 512 updates/);
  for (const pair of Object.values(data.loop.gradient_share.records)) {
    for (const v of [pair.off, pair.normal]) {
      assert.ok(gradient.includes(percent(v.share)));
      assert.ok(gradient.includes(percent(v.low) + " to " + percent(v.high)));
    }
  }
  const clips = root + "&sampleCheck=clips";
  assert.equal(view(clips), view(clips + "&clipLayout=constructor"));
  for (const key of Object.keys(data.loop.batch_scale.gpu_lag.clips)) {
    const page = view(clips + "&clipLayout=" + encodeURIComponent(key));
    for (const row of Object.values(data.loop.batch_scale)) {
      if (!row.clips) continue;
      const v = row.clips[key];
      for (const n of [v.norm, v.after, row.limit]) assert.ok(page.includes(num(n, 4, false)));
      assert.ok(page.includes(percent(v.clipped)));
    }
  }
  const device = view(root + "&sampleCheck=device");
  for (const row of Object.values(data.loop.device_effects)) {
    for (const v of Object.values(row)) {
      assert.ok(device.includes(num(v.mean)));
      assert.ok(device.includes(num(v.mean_absolute, 4, false)));
    }
  }
});

test("Independent repeats keep new training runs separate from the discovery files", () => {
  const html = view("#research?group=loop&topic=coverage&physical=counts&sampleCheck=repeat");
  const { primary: p, sources, references } = data.loop.flight_budget;
  assert.match(html, /flight-budget-design\.md/);
  assert.match(html, /flight-budget\.md/);
  assert.equal(html.includes("did not pass"), !p.passed);
  assert.ok(html.includes(p.positive + " of eight gains"));
  assert.ok(html.includes(num(p.p, 6, false)));
  const [repeated, original] = html.split("Discovery files on the same 64 fresh starts");
  for (const v of [p.gain, p.low, p.high, ...p.blocks]) assert.ok(repeated.includes(num(v, 4)));
  const check = (scope, flight) => {
    for (const { all, delays } of Object.values(flight)) {
      assert.ok(scope.includes(all.clear + " / " + all.visits));
      for (const r of [all, ...delays]) assert.ok(scope.includes(num(r.reward, 4)));
    }
  };
  for (const f of Object.values(references)) check(repeated, f);
  for (const [source, scope] of [[sources.independent, repeated], [sources.discovery, original]]) {
    for (const r of Object.values(source)) {
      check(scope, r.flight);
      for (const v of [r.other, r.bodies.quad.reward, r.bodies.rover.reward, r.tracker.early,
        r.tracker.steady_early, r.goal[0][2], r.goal[1][2]]) assert.ok(scope.includes(num(v, 4)));
    }
  }
});

test("In-flight motor changes report eligible flights and separate the tracker from the plane", () => {
  const html = view("#research?group=loop&topic=coverage&physical=counts&sampleCheck=wiring");
  const r = data.loop.long_wiring;
  assert.match(html, /long-wiring-design\.md/);
  assert.match(html, /long-wiring\.md/);
  assert.equal(html.includes("did not meet"), !r.promising);
  for (const v of [r.changes.early, r.changes.steady_late, r.changes.flight, r.changes.goals,
    ...Object.values(r.trajectory).flatMap(Object.values)]) {
    for (const value of [v.gain, v.low, v.high]) assert.ok(html.includes(num(value, 4)));
  }
  for (const key of ["long_run", "both_16384"]) {
    for (const v of r.recovery[key].flatMap(Object.values)) {
      assert.ok(html.includes(num(v.early, 4)));
      assert.ok(html.includes(num(v.late, 4)));
      if (v.clear10) assert.ok(html.includes(v.clear20 + " / " + v.clear10));
    }
  }
});

test("Wiring changes distinguish steady resets, switched drives and frozen histories", () => {
  const root = "#research?group=loop&topic=coverage&physical=memory";
  const s = data.loop.wiring_reset;
  const initial = view(root);
  assert.equal(initial, view(root + "&resetBody=constructor&resetWhen=first&resetWindow=0-8"));
  assert.ok(initial.includes(num(data.loop.motor_memory.replication.comparison.cost.p, 6, false)));
  assert.ok(initial.includes(data.loop.state_distance.check.positive + " of five"));
  assert.match(initial, /state-distance-design\.md/);
  for (const body of ["arm", "rover", "tracker"]) {
    for (const when of ["later","at_switch"]) {
      for (const window of s.windows) {
        const page = view(root + "&resetBody=" + body + "&resetWhen=" + when + "&resetWindow=" + window);
        assert.equal(page.includes("before the late reset"), when === "later" && window !== "14-20");
        for (const row of Object.values(s.records)) {
          const v = row[body][when][window];
          for (const k of ["steady_effect", "switched_effect","corrected"]) assert.ok(page.includes(num(v[k].gain, 4)));
          assert.ok(page.includes(num(v.corrected.low, 4) + " to " + num(v.corrected.high, 4)));
        }
      }
    }
  }
});

test("Practice with changes uses the expanded endpoints only for tracker and hidden goals", () => {
  const root = "#research?group=loop&topic=coverage&physical=changes";
  const s = data.loop.changing;
  assert.equal(view(root), view(root + "&practiceChange=constructor&changeTime=10-16"));
  for (const test of ["old", "switched", "reversal"]) {
    for (const window of ["10-12","10-20"]) {
      const page = view(root + "&practiceChange=" + test + "&changeTime=" + window);
      assert.equal(page.includes("the first eight starts are part"), test !== "old");
      assert.ok(page.includes((test === "old" ? 8 : 32) + " starts per run"));
      for (const [k,v] of Object.entries(s.tests)) {
        if (!k.endsWith("-" + test)) continue;
        assert.ok(page.includes(num(v.adjusted,6,false)));
        assert.ok(page.includes(num(v.low,4) + " to " + num(v.high,4)));
        if (test !== "old") assert.ok(page.includes(num(s.sensitivity[k]["8"].gain,4)));
      }
      for (const x of Object.values(s.isolated)) {
        const row = x[window];
        for (const motor of ["motor_0", "motor_1", "average"]) assert.ok(page.includes(num(row[motor].mean,4)));
      }
      assert.match(page, /changing-design\.md/);
    }
  }
});

test("Rover commands separate the parent history from driving and score reward only on autonomous runs", () => {
  const root = "#research?group=loop&topic=coverage&physical=rover";
  const s = data.loop.rover_history;
  assert.equal(view(root), view(root + "&roverFile=constructor&roverDelay=50"));
  for (const [file, row] of Object.entries(s.records)) {
    for (const d of ["both", "0", "40"]) {
      const page = view(root + "&roverFile=" + file + "&roverDelay=" + d);
      assert.match(page, /rover-history-design\.md/);
      const value = (k) => d === "both" ? row[k] : row.by_delay[k][Number(d)/40];
      const top = page.split("What explains the difference")[0];
      assert.ok(top.includes(num(value("reward"), 4)));
      assert.ok(top.includes(num(value("turns"), 2, false)));
      const chart = page.split("Percent of motor outputs")[1].split("<table")[0];
      for (const field of ["saturation", "forced_saturation"]) assert.ok(chart.includes(num(value(field) * 100, 1, false) + "%"));
      for (const key of ["forced_saturation", "history", "saturation"]) {
        const change = s.contrasts[file][key];
        assert.ok(page.includes(num(change.low * 100, 2) + " to " + num(change.high * 100, 2)));
      }
    }
  }
});

test("Practice order matches each comparison and applies both flight margins", () => {
  const s = data.loop.batching;
  const root = "#research?group=loop&topic=coverage&physical=order";
  assert.equal(view(root), view(root + "&batchOutcome=constructor"));
  for (const endpoint of ["old", "reversal"]) {
    const page = view(root + "&batchOutcome=" + endpoint);
    const rows = page.split("What did each schedule keep?")[0];
    for (const k of Object.keys(s.changes)) {
      const v = s.tests[k + "-" + endpoint];
      const pair = k.split("-").map((m) => s.labels[m]).join(" − ");
      const row = rows.split(pair)[1].split("</tr>")[0];
      assert.ok(row.includes(num(v.adjusted, 5, false)));
      assert.ok(row.includes(v.positive + " / 12"));
      assert.ok(row.includes(v.joint ? "Gain within flight margin" : v.passed ? "Gain only" : "Inconclusive"));
    }
    for (const key of ["now", "late", "old", "reversal"])
      assert.ok(page.includes(num(s.means.blended[key], 4)));
    assert.match(page, /batching-design\.md/);
  }
  for (const endpoint of ["old", "rover", "reversal"]) {
    const page = view(root + "&restartOutcome=" + endpoint);
    const restart = page.split("Were the first weight updates too large?")[1].split("What did each schedule")[0];
    for (const k of Object.keys(s.restart)) {
      const row = restart.split(k.split("-").map((m) => s.labels[m]).join(" − "))[1].split("</tr>")[0];
      const v = s.restart_tests[k + "-" + endpoint];
      assert.ok(row.includes(num(v.adjusted, 5, false)));
      assert.ok(row.includes(v.positive + " / 12"));
    }
    assert.ok(page.includes(num(s.means.split.rover, 4)));
    assert.match(page, /Blended − Split/);
    assert.match(restart, /restart-design\.md/);
  }
});

test("Hidden bodies show all frozen entries while the four primary comparisons stay fixed", () => {
  const root = "#research?group=loop&topic=coverage&physical=sealed";
  const blind = data.loop.blind;
  assert.equal(view(root), view(root + "&unseenBody=constructor&rigLag=20"));
  assert.equal(Object.keys(blind.tests).length, 4);
  for (const body of [0, 1]) {
    const cases = blind.bodies[body];
    assert.equal(Object.keys(cases).length, 19);
    for (const d of [0, 1]) {
      const screen = view(root + "&unseenBody=" + body + "&rigLag=" + 40 * d);
      const [headline, details] = screen.split("Compare behavior on a hidden body");
      for (const row of Object.values(blind.tests)) assert.ok(headline.includes(num(row.adjusted, 5, false)));
      for (const row of Object.values(cases)) {
        const sample = row.delay[d];
        assert.ok(details.includes(num(sample.reward, 4)));
        assert.ok(details.includes(num(sample.active_reward, 4)));
        assert.ok(details.includes(sample.clear + " / " + sample.visits));
      }
      assert.match(details, /Safety only/);
      assert.match(screen, /blind-design\.md/);
      assert.match(screen, /blind\.md/);
    }
  }
});
