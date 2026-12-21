import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  Playback,
  clock,
  compareOutcomes,
  distance,
  physical,
  position,
  signed,
  specification,
  target,
} from "../watch/static/live-core.js";

const menu = {
  tickMs: 20,
  ticks: 5,
  steps: 200,
  models: {
    centered: { bodies: ["arm", "tracker"], frozen: ["neutral", "random"], slow: ["neutral", "random", "frozen"] },
    switch: { bodies: ["arm", "offsets"], frozen: ["neutral"], slow: ["neutral", "frozen"] },
  },
};

function frame(number, finished = false) {
  const ticks = Array.from({ length: 5 }, (_, i) => (number - 1) * 5 + i + 1);
  return {
    number,
    step: ((number - 1) % 200) + 1,
    finished,
    model: { poses: ticks },
    reference: { poses: ticks.map((x) => -x) },
    transition: number === 201 ? { name: "tracker" } : null,
  };
}
function example() {
  const requests = [],
    ticks = [],
    commits = [],
    switches = [];
  const player = new Playback(menu, {
    send(packet) {
      requests.push(packet);
    },
    pose(p, r, i) {
      assert.equal(p, i);
      assert.equal(r, -p);
      ticks.push(i);
    },
    result(f) {
      assert.equal(ticks.at(-1), f.number * 5);
      commits.push(f.number);
    },
    scene(info) {
      switches.push([info.name, ticks.length]);
    },
  });
  return { player, requests, ticks, commits, switches };
}

test("the viewer uses live inference without reading the saved study or modifying the classic session", () => {
  const read = (file) => readFileSync(new URL("../watch/static/" + file, import.meta.url), "utf8");
  const script = read("live.js"),
    html = read("live.html");
  assert.match(script, /\/ws\/experiment/);
  assert.match(script, /new WebSocket/);
  assert.doesNotMatch(script, /study\.json|api\/watch|localStorage|fetch\(/);
  assert.doesNotMatch(html, /<(?:script|link|img)[^>]+https?:/);
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, id] of script.matchAll(/\bel\("([^"]+)"\)/g)) assert.ok(ids.includes(id), id);
  for (const [, asset] of html.matchAll(/(?:src|href)="([^"/?]+\.(?:js|css|svg))"/g))
    assert.ok(read(asset).length > 100);
});

test("one request in flight and exactly five actual ticks for every committed decision", () => {
  const { player, requests, ticks, commits } = example();
  player.play(true);
  for (let t = 0; t <= 20; t += 10) player.animate(t);
  assert.equal(requests.length, 1);
  assert.equal(ticks.length, 0);
  player.receive(frame(1));
  player.animate(40);
  assert.deepEqual(ticks, [1, 2]);
  assert.equal(commits.length, 0);
  player.animate(100);
  assert.deepEqual(ticks, [1, 2, 3, 4, 5]);
  assert.deepEqual(commits, [1]);
  assert.equal(requests.length, 2);
  player.animate(20000);
  assert.equal(requests.length, 2);
  player.receive(frame(2));
  player.animate(20005);
  assert.equal(requests.length, 3);
  assert.equal(commits.length, 2);
});

test("pausing and stepping land on boundaries even with a late reply", () => {
  const { player, requests, ticks, commits } = example();
  player.play(true);
  player.play(false);
  player.receive(frame(1));
  assert.equal(ticks.length, 5);
  assert.equal(requests.length, 1);
  player.request();
  player.request();
  assert.equal(requests.length, 2);
  player.receive(frame(2));
  assert.deepEqual(commits, [1, 2]);
  player.play(true);
  player.receive(frame(3));
  player.animate(50);
  player.animate(70);
  assert.equal(ticks.length, 11);
  player.play(false);
  player.animate(5000);
  assert.equal(ticks.length, 15);
  assert.equal(requests.length, 3);
  assert.equal(player.playing, false);
});

test("a hidden tab finishes at most the pending decision and requests nothing more", () => {
  const { player, requests, commits } = example();
  player.play(true);
  player.visibility(false);
  player.receive(frame(1));
  player.animate(100);
  player.animate(500000);
  assert.equal(requests.length, 1);
  assert.deepEqual(commits, [1]);
  player.visibility(true);
  player.animate(500010);
  player.receive(frame(2));
  player.animate(500035);
  assert.deepEqual(commits, [1]);
  player.play(false);
  player.visibility(false);
  player.visibility(true);
  assert.equal(requests.length, 2);
});

test("a programmed reversal starts at decision 101, survives a pause and never skips the body switch", () => {
  const { player, requests, ticks, commits, switches } = example();
  player.speed = 4;
  player.reverseAt = 101;
  player.pauseAtEnd = true;
  player.play(true);
  player.animate(0);
  for (let n = 1; n <= 200; n++) {
    player.receive(frame(n));
    player.animate(n * 25);
  }
  assert.equal(requests.length, 200);
  assert.ok(requests.slice(0, 100).every((m) => !m.reverse));
  assert.ok(requests.slice(100, 200).every((m) => m.reverse));
  assert.equal(ticks.length, 1000);
  assert.equal(commits.length, 200);
  assert.equal(player.playing, false);
  player.request();
  player.receive(frame(201, true));
  assert.deepEqual(switches, [["tracker", 1000]]);
  player.play(true);
  player.request();
  player.animate(40000);
  assert.equal(player.playing, false);
  assert.equal(requests.length, 201);
});

test("camera and target coordinates preserve the simulator conventions", () => {
  const arm = { hand: [1, 0], target: [1, 0.5] };
  for (const k of ["arm", "delayed_arm", "polar"]) assert.equal(distance(k, arm), 0.5);
  assert.equal(physical("delayed_rover"), "rover");
  const drone = { pos: [-1, 2], target: [2, 6] };
  assert.deepEqual(position("raw_drone", drone), [-1, 0, 2]);
  assert.deepEqual(target("raw_drone", drone), [2, 0, 6]);
  assert.equal(distance("raw_drone", drone), 5);
  assert.equal(distance("quad", { pos: [1, 2, 3], target: [2, 4, 5] }), 3);
  assert.ok(Math.abs(distance("cartpole", { angle: Math.PI / 6 }) - 30) < 1e-12);
  assert.equal(clock(59.999), "01:00.00");
  assert.equal(clock(120), "02:00.00");
  assert.equal(signed(-0.2, 3), "−0.200");
  assert.equal(signed(undefined), "—");
});

test("deep links keep a legal model, body, reference and exact simulation seed", () => {
  const get = (spec) => specification(menu, new URLSearchParams(spec));
  assert.deepEqual(get("model=switch&body=offsets&reference=frozen&method=slow&seed=0"), {
    model: "switch",
    body: "offsets",
    reference: "frozen",
    method: "slow",
    seed: 0,
  });
  assert.deepEqual(get("model=constructor&seed=-2&body=__proto__&reference=frozen"), get(""));
  assert.equal(get("model=switch&body=tracker").body, "arm");
  assert.equal(get("seed=2147483648").seed, 27100);
  assert.equal(get("seed=2.5").seed, 27100);
  assert.equal(get("seed=12345678").seed, 12345678);
  assert.throws(() => specification({ models: {} }, new URLSearchParams()), /No saved models/);
  const single = { models: { switch: menu.models.switch } };
  assert.equal(specification(single, new URLSearchParams()).model, "switch");
});

test("the alternative summary distinguishes a reset, a tie and a genuine missed opportunity", () => {
  assert.match(compareOutcomes([-1, -1, -1], 2).message, /All 3 commands earned the same/);
  const tie = compareOutcomes([0.6, 0.6 - 1e-13, 0.45], 1);
  assert.match(tie.message, /tied/);
  assert.deepEqual(tie.winners, [true, true, false]);
  assert.match(compareOutcomes([0.6, 0.59, 0.5], 0).message, /highest-reward/);
  assert.match(compareOutcomes([0.6, 0.59, 0.5], 2).message, /Command 1 earned 0.100/);
  assert.match(compareOutcomes([0.59, 0.5901], 0).message, /less than 0.001/);
});
