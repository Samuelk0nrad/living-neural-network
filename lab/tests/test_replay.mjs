// Run with node --test lab/tests/test_replay.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import test from "node:test";
import { elapsed, indexFlight, poseAt } from "../watch/static/flight-time.js";

const film = {
  version: 1, ticks: 15, dt: 0.02,
  frames: [
    { tick: 1, down: false, reached: 0, crashes: 0 },
    { tick: 4, down: false, reached: 1, crashes: 0 },
    { tick: 5, down: false, reached: 1, crashes: 0 },
    { tick: 7, down: true, reached: 1, crashes: 1 },
    { tick: 10, down: true, reached: 1, crashes: 1 },
    { tick: 11, down: false, reached: 1, crashes: 1 },
    { tick: 15, down: false, reached: 1, crashes: 1 },
  ],
  summary: { targets: 1, crashes: 1, longest_flight_s: 0.12 },
};

test("event ticks, first and last sample, interpolation and discontinuity", () => {
  const { events, longest, duration } = indexFlight(film);
  assert.deepEqual(events, [{ type: "Target", tick: 4, number: 1 }, { type: "Crash", tick: 7, number: 1, age: 0.14 }]);
  assert.deepEqual(longest, { tick: 1, duration: 6 });
  assert.equal(duration, 0.3);
  assert.equal(poseAt(film, -1).current.tick, 1);
  assert.equal(poseAt(film, 100).current.tick, 15);
  assert.equal(poseAt(film, 0.12).next, null);
  assert.equal(poseAt(film, 0.14).current.down, true);
  assert.equal(poseAt(film, 0.21).next, null);
  assert.equal(poseAt(film, 0.22).current.down, false);
  assert.ok(Math.abs(poseAt(film, 0.26).fraction - 0.5) < 1e-7);
  assert.equal(elapsed(1200), "20:00");
});

test("count flight age from release, keep the midpoint and the exact three-second boundary", () => {
  const hits = [8, 11, 13, 16, 20];
  const frames = Array.from({ length: 20 }, (_, i) => ({
    tick: i + 1, reached: 0, crashes: hits.filter(t => t <= i + 1).length, down: hits.includes(i + 1),
  }));
  const movie = {
    version: 1, dt: 1, ticks: 20, frames,
    summary: { crashes: 5, targets: 0, longest_flight_s: 7, last_half_crashes: 4, last_half_targets: 0 },
  };
  const { events, late, halfway } = indexFlight(movie);
  assert.equal(halfway, 10);
  assert.deepEqual(events.map(x => x.age), [8, 2, 1, 2, 3]);
  assert.deepEqual(late, { targets: 0, crashes: 4, short: 3, longestStreak: 2, streakStart: 12 });
  assert.throws(() => indexFlight({ ...movie, summary: { ...movie.summary, last_half_crashes: 5 } }));
  frames[8].down = true;
  frames[9].down = true;
  assert.throws(() => indexFlight(movie), /relaunch/);
});

test("missing frames, lost events and incompatible counters cannot silently play", () => {
  assert.throws(() => indexFlight({ ...film, version: 2 }));
  assert.throws(() => indexFlight({ ...film, frames: film.frames.slice(1) }));
  assert.throws(() => indexFlight({ ...film, frames: film.frames.toReversed() }));
  assert.throws(() => indexFlight({ ...film, frames: [film.frames[0], ...film.frames.slice(3)] }));
  assert.throws(() => indexFlight({ ...film, summary: { ...film.summary, targets: 2 } }));
});

test("every published flight recording agrees with its measured run", () => {
  const results = new URL("../../research/results/", import.meta.url);
  for (const file of readdirSync(results).filter((name) => name.endsWith(".json"))) {
    const data = JSON.parse(readFileSync(new URL(file, results)));
    for (const [life, row] of Object.entries(data.lives || {})) {
      if (!row.replay_per_seed) continue;
      assert.equal(row.replay_per_seed.length, data.seeds.length);
      for (const [i, id] of row.replay_per_seed.entries()) {
        assert.match(id, /^[0-9a-f]{64}$/);
        const bytes = readFileSync(new URL(`../flights/${id}.json.gz`, results));
        assert.equal(createHash("sha256").update(bytes).digest("hex"), id);
        const movie = JSON.parse(gunzipSync(bytes));
        assert.equal(movie.brain, data.brain);
        assert.equal(movie.life, life);
        assert.equal(movie.seed, data.seeds[i]);
        assert.deepEqual(movie.summary, row.flight_per_seed[i]);
        const { duration, events, late, halfway } = indexFlight(movie);
        assert.ok(Math.abs(duration - 1200 * data.scale) <= movie.dt / 2);
        assert.equal(late.crashes, movie.summary.last_half_crashes);
        assert.equal(late.targets, movie.summary.last_half_targets);
        assert.equal(halfway, Math.floor(movie.ticks / 2) * movie.dt);
        if (data.brain === "reflex2:inner='tumble'" && life === "course" && movie.seed === 5 && data.scale === 1) {
          assert.equal(late.short, 34);
          assert.equal(late.longestStreak, 27);
        }
        for (const event of events) assert.equal(poseAt(movie, event.tick * movie.dt).current.tick, event.tick);
      }
    }
  }
});
