import test from "node:test";
import assert from "node:assert/strict";
import { pairedChanges, sameCohort } from "../watch/static/run-comparison.js";
import { researchAgenda } from "../watch/static/results.js";

test("the optional research agenda stays separate from controller scores", () => {
  assert.equal(researchAgenda(undefined), "");
  assert.equal(researchAgenda({ priorities: [] }), "");
  const agenda = {
    title: "Test <title>",
    priorities: [
      { name: "One", question: "Can it predict?" },
      { name: "Two", question: "Does it transfer?" },
      { name: "Three", question: "Does it remember?" },
    ],
    experiment: "Test A & B.",
    notes: "round-4/README.md",
  };
  const html = researchAgenda(agenda);
  assert.equal(html.match(/<li>/g).length, 3);
  assert.match(html, /Test &lt;title&gt;/);
  assert.match(html, /Does it remember\?/);
  assert.match(html, /Test A &amp; B\./);
  assert.match(html, /href="\/api\/notes\/round-4\/README\.md"/);
  assert.doesNotMatch(html, /data-world|data-status/);
  assert.doesNotMatch(researchAgenda({ ...agenda, notes: "../private.md" }), /href=/);
});

function run(final = [.5, .25]) {
  return {
    world_stamp: "v1", scale: 1, seeds: [3, 4],
    lives: { course: {
      metrics: { final: .5 }, per_seed: final.map(value => ({ final: value })),
      flight_per_seed: [{ last_half_crashes: 2 }, { last_half_crashes: 5 }],
    } },
  };
}

test("keep different seed groups, simulator versions and durations apart", () => {
  const a = run();
  for (const mismatch of [{ seeds: [4, 3] }, { seeds: [3] }, { scale: .5 }, { world_stamp: "v2" }]) {
    const b = { ...a, ...mismatch };
    assert.equal(sameCohort(a, b), false);
    assert.deepEqual(pairedChanges(a, b, "course"), []);
  }
  for (const seeds of [[], [3, 3], [3, null]]) {
    assert.equal(sameCohort({ ...a, seeds }, { ...a, seeds }), false);
  }
  assert.equal(sameCohort(a, { ...a, world_stamp: null }), true);
});

test("keep negative changes and exact crash counts for each seed", () => {
  const a = run(), b = run([.25, 1]);
  b.lives.course.flight_per_seed[0].last_half_crashes = 4;
  assert.deepEqual(pairedChanges(a, b, "course"), [
    { label: "final", changes: [.25, -.75] },
    { label: "Crashes in second half", changes: [-2, 0] },
  ]);
  assert.deepEqual(pairedChanges(a, b, "other"), []);
  b.lives.course.per_seed[1].final = null;
  assert.equal(pairedChanges(a, b, "course").length, 1);
  b.lives.course.flight_per_seed.pop();
  assert.deepEqual(pairedChanges(a, b, "course"), []);
});

test("exclude incompatible memory windows, missing scores and broken commands", () => {
  const a = run(), b = run();
  for (const row of [a, b]) {
    const life = row.lives.course;
    delete life.flight_per_seed;
    life.metrics = { a_kept: .7, a_held: .3 };
    life.per_seed = [{ a_kept: .4, a_held: .5 }, { a_kept: 1, a_held: .1 }];
  }
  assert.equal(pairedChanges(a, b, "course").length, 2);
  delete b.lives.course.metrics.a_held;
  assert.deepEqual(pairedChanges(a, b, "course"), []);
  for (const failure of [{ faults: 2 }, { errors: ["exception"] }, { metrics: null }]) {
    const broken = run();
    Object.assign(broken.lives.course, failure);
    assert.deepEqual(pairedChanges(run(), broken, "course"), []);
  }
});
