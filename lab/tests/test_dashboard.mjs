import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

import { downloadData, nav, noteHref, notes, pages, parseRoute, render } from "../watch/static/dashboard.js";
import { markdown } from "../watch/static/markdown.js";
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
    const html = view(`#model?rank=${rank}`);
    assert.equal(html.match(/data-choice="rank"/g).length, 25);
    assert.ok(html.includes(`<dt>Predicted total</dt><dd>${num(score)}</dd>`));
    assert.ok(html.includes(`<dt>Actual at 100 ms</dt><dd>${rank ? "Untried" : num(d.observed)}</dd>`));
    assert.equal(downloadData(data, "#model"), d);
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
  assert.deepEqual(files.sort(), Object.keys(notes).sort());
  for (const file of files) {
    const html = view(`#notes?file=${file}`);
    assert.ok(html.includes(`data-file="${file}"`));
    const rendered = markdown(get(study + file));
    assert.match(rendered, /<h2>/);
    assert.doesNotMatch(rendered, /<h1>|<script>/);
    for (const [, raw] of rendered.matchAll(/href="([^"]+)"/g)) {
      const resolved = noteHref(raw);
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
