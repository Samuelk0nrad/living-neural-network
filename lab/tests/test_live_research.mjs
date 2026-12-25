import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { directReadout, modelGroups, researchDemo, researchTrials, specification } from "../watch/static/live-core.js";

const groups = {
  "Round 12 · One recurrent network": ["r12-joint", "r12-budget", "r12-value", "r12-private", "r12-skip", "r12-practiced", "r12-stream", "r12-full", "r12-single", "r12-physics", "r12-base"],
  "Round 12 · Goal training": ["r12-parent", "r12-visible", "r12-fixed", "r12-changing", "r12-mixed"],
  "Round 12 · Longer training": ["r12-long", "r12-long-mixed", "r12-long-changing"],
  "Round 12 · Learning from alternatives": ["r12-changes-short", "r12-changes-long", "r12-action-long"],
  "Round 12 · Physical practice": ["r12-lag","r12-focus","r12-extended","r12-preserve","r12-varied","r12-flight-long"],
  "Round 12 · Development pilots": ["r12-measured", "r12-prefix", "r12-ongoing", "r12-no-extra"],
  "Round 11 · Action generation": ["r11-direct-select", "r11-refine-slope", "r11-hybrid-utility", "r11-solo"],
  "Round 11 · Longer training targets": [
    "r11-hold-direct-select",
    "r11-hold-hybrid-utility",
    "r11-release-direct-select",
    "r11-release-hybrid-utility",
  ],
  "Round 10 · Experimental controls": ["r10-original", "r10-prior"],
  "Round 10 · Experimental models": ["r10-switch-value", "r10-sequence-value", "r10-relative-regret"],
  "Round 10 · Experimental follow-ups": ["r10-sequence-margin", "r10-relative-direction", "r10-switch-win"],
  "Round 10 · Experimental repeat": ["r10-rank", "r10-noisy"],
  "Round 9 · Reward adaptation": [
    "r9-original",
    "r9-ridge",
    "r9-window",
    "r9-ridge-window",
    "r9-slope",
    "r9-ridge-slope",
    "r9-window-slope",
    "r9-matched",
  ],
  "Round 9 · Sensor interactions": ["r9-local", "r9-cross", "r9-matched-local", "r9-matched-cross"],
  "Round 9 · Correction repeat": ["r9-980-original", "r9-980-fit-local", "r9-980-fit-cross"],
  "Round 9 · Sensor weighting": ["r9-960-original", "r9-960-fit-self", "r9-960-fit-uniform", "r9-960-fit-select"],
  "Round 7 · Training changes": ["r7-wide", "r7-practice", "r7-direction", "r7-signed"],
  "Round 7 · Model size": ["r7-small", "r7-medium", "r7-attention", "r7-large-attention", "r7-wide-base"],
  "Round 7 · Sensors and goals": ["r7-sensors", "r7-goals", "r7-mirror"],
  "Round 8 · Training on alternatives": ["r8-pairs", "r8-soft", "r8-regret", "r8-effects", "r8-zero", "r8-original"],
  "Round 8 · Training stages": ["r8-physics", "r8-world", "r8-restart"],
  "Round 7 · Memory": ["r7-history8", "r7-history32", "r7-history128", "r7-transformer"],
};
const demos = Object.values(groups).flat();
const main = ["candidate", "adaptive", "gpu", "selected"];
const models = { older: { control: true }, timing: { timing: true } };
for (const [group, keys] of Object.entries(groups)) {
  for (const id of keys) {
    models[id] = {
      research: true,
      group,
      label: id,
      parameters: 4073,
      study: "round-" + id.slice(1, id.indexOf("-")),
      report: id.startsWith("r7-") ? "scale.md" : "live.md",
      control: true,
      timing: true,
      latency: true,
      bodies: ["arm", "polar", "rover", "tracker", "cartpole", "quad", "raw_drone", "tanks"],
      frozen: [...main, ...demos].filter((r) => r !== id),
      slow: [],
    };
  }
}
models["r7-wide"].report = "width.md";
models["r7-wide"].parameters = 1075130;
models["r7-wide-base"].parameters = 1075130;
models["r7-history128"].report = "horizon-results.md";
for (const id of main.toReversed()) {
  models[id] = {
    label: id,
    control: true,
    timing: true,
    latency: true,
    bodies: ["arm", "polar"],
    frozen: id === "gpu" ? ["adaptive", "candidate"] : ["neutral", ...demos],
    slow: id === "gpu" ? [] : ["neutral", "frozen"],
  };
}
const menu = { models, defaultModel: "candidate", defaultSeed: 56000 };
const trial = (options) => specification(menu, new URLSearchParams(options));

test("the model list puts the main files and all research groups before older studies", () => {
  const keys = Object.keys(models);
  const original = keys.slice();
  const ordered = modelGroups(menu, keys);
  assert.deepEqual([...ordered.keys()], ["Main models", ...Object.keys(groups), "Command sizes", "Timing"]);
  assert.deepEqual(ordered.get("Main models"), main);
  for (const [group, members] of Object.entries(groups)) assert.deepEqual(ordered.get(group), members);
  assert.deepEqual(keys, original);
  assert.deepEqual([...ordered.values()].flat().sort(), keys.slice().sort());
  assert.equal(trial({}).model, "candidate");
});

test("suggesting one research reference neither duplicates it nor changes defaults or legal links", () => {
  for (const model of demos) {
    const refs = models[model].frozen;
    const preferred = refs[0];
    const groups = modelGroups(menu, refs, preferred);
    assert.deepEqual(groups.get("Suggested comparison"), [preferred]);
    assert.deepEqual([...groups.values()].flat().sort(), [...refs].sort());
    assert.equal(trial({ model, reference: model }).reference, preferred);
    for (const reference of refs) {
      assert.deepEqual(trial({ model, reference, body: "polar", method: "slow", delay: 60, onset: 10, seed: 44004 }), {
        model,
        reference,
        body: "polar",
        method: "frozen",
        delay: 60,
        onset: 10,
        seed: 44004,
      });
    }
  }
});

test("a research file on either side links to the training study without presenting a benchmark result", () => {
  for (const reference of ["adaptive", "candidate", "selected", "gpu", "r7-small"]) {
    const demo = researchDemo(menu, trial({ model: "r7-wide", reference }));
    assert.equal(demo.href, "dashboard.html#notes?file=round-7/width.md");
    assert.match(demo.text, /1,075,130 fixed weights/);
    assert.match(demo.text, /live run only/);
  }
  for (const model of ["adaptive", "selected", "candidate"]) {
    const ghost = trial({ model, reference: "r7-history128", method: "slow" });
    assert.equal(ghost.method, "frozen");
    assert.equal(ghost.reference, "r7-history128");
    assert.equal(researchDemo(menu, ghost).href, "dashboard.html#notes?file=round-7/horizon-results.md");
    assert.equal(trial({ model, reference: "neutral", method: "slow" }).method, "slow");
    assert.equal(researchDemo(menu, trial({ model })), null);
  }
  assert.equal(researchDemo(menu, trial({ model: "gpu", reference: "adaptive" })), null);
});

test("the two widest quadcopter controllers distinguish elapsed time from simulated time", () => {
  const pair = { model: "r7-wide", reference: "r7-wide-base", body: "quad" };
  assert.match(researchDemo(menu, trial(pair)).text, /slower than real time.*80 ms/);
  assert.doesNotMatch(researchDemo(menu, trial({ ...pair, body: "arm" })).text, /slower/);
  assert.doesNotMatch(researchDemo(menu, trial({ ...pair, reference: "r7-small" })).text, /slower/);
});

test("every research preset is selectable and matches its live guide", () => {
  const guide = [7, 8, 9, 10, 11, 12]
    .map((round) => readFileSync(new URL(`../../research/round-${round}/live.md`, import.meta.url), "utf8"))
    .join("\n");
  const queries = new Set([...guide.matchAll(/live\.html\?([^)]*)\)/g)].map(([, query]) => query));
  const links = [...queries].map((query) => new URLSearchParams(query));
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r7-")).length, 7);
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r8-")).length, 9);
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r9-")).length, 7);
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r10-")).length, 10);
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r11-")).length, 8);
  assert.equal(Object.keys(researchTrials).filter((key) => key.startsWith("r12-")).length, 32);
  assert.equal(researchDemo(menu, trial({ model: "r12-stream", reference: "r10-rank" })).href, "dashboard.html#notes?file=round-12/live.md");
  assert.equal(
    researchDemo(menu, trial({ model: "r11-solo", reference: "r10-rank" })).href,
    "dashboard.html#notes?file=round-11/live.md",
  );
  for (const [model, reference] of [
    ["r10-relative-regret", "r10-original"],
    ["r10-noisy", "r10-rank"],
    ["candidate", "r10-switch-value"],
  ]) {
    assert.equal(researchDemo(menu, trial({ model, reference })).href, "dashboard.html#notes?file=round-10/live.md");
  }
  assert.equal(
    researchDemo(menu, trial({ model: "r9-cross", reference: "r9-local" })).href,
    "dashboard.html#notes?file=round-9/live.md",
  );
  for (const [model, reference] of [
    ["r8-pairs", "r8-zero"],
    ["candidate", "r8-original"],
  ]) {
    assert.equal(researchDemo(menu, trial({ model, reference })).href, "dashboard.html#notes?file=round-8/live.md");
  }
  for (const [model, options] of Object.entries(researchTrials)) {
    const matches = links.filter((p) => p.get("model") === model &&
      Number(p.get("delay") ?? 0) === (options.delay ?? 0) &&
      Object.entries(options).every(([key,v]) => p.get(key) === String(v)));
    assert.equal(matches.length, 1, model);
    const [params] = matches;
    assert.equal(params.get("stop"), "1");
    assert.deepEqual(specification(menu, params), { model, seed: 44004, ...options, method: "frozen" });
  }
});

test("direct readouts distinguish single, held and updated outputs and disclose the prediction target", () => {
  const single = directReadout({action:[0.5,-0.6],calls:1});
  assert.match(single.commands,/Sent \+0.50 \/ −0.60/);
  assert.doesNotMatch(single.summary,/chance/);
  const step={firstAction:[0.25],action:[0.5],calls:2,requestChance:0.33,winChance:0.51};
  const update=directReadout(step);
  assert.match(update.summary,/33%.*51%.*random.*40 ms/);
  assert.match(update.commands,/First \+0.25 · Then \+0.50/);
  assert.match(directReadout({...step,fullRate:true}).summary,/Every update is granted/);
  assert.match(directReadout({...step,calls:1}).selection,/Held/);
  const paths = { ...step, calls: 5, maxDepth: 2, continuous: true,
    pathBefore: [2,0,1], pathAfter:[1,0,0], pathPredictions:[0.02,-0.5,0.5] };
  const projected = directReadout(paths);
  assert.match(projected.selection, /Updated at 40 ms · 4 projections/);
  assert.deepEqual(projected.paths, [
    ["1","+0.020","2","1"], ["2","−0.500","0","0"], ["3","+0.500","1","0"],
  ]);
  assert.doesNotMatch(projected.summary, /requesting/);
  assert.equal(directReadout({ ...paths, continuous: false }).paths[0][3], "—");
  const memory=directReadout({...step,calls:5,privateLimit:2,privateCalls:[2,1]})
  assert.match(memory.selection,/2 then 1/)
  assert.match(memory.summary,/no new readings/)
  assert.doesNotMatch(memory.summary,/chance|predict|undefined|NaN/)
  assert.match(directReadout({...step,privateLimit:0,privateCalls:[0,0]}).summary,/disabled/)
});

test("Goal practice displays a real command revision without an unsupported confidence estimate", () => {
  for (const commandChange of [0, 0.1]) {
    const row = directReadout({ firstAction: [0.2], action: [0.2 + commandChange], commandChange, calls: 2 });
    assert.match(row.summary, /difference across motors/);
    assert.doesNotMatch(row.summary, /chance|NaN|undefined/);
    assert.match(row.commands, /First .*Then/);
  }
});
