import base64
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lab import bench, checkpoint
from lab.brains import load
from lab.flight import Flight
from lab.life import live
from lab.replay import Recorder, publish
from lab.suite import DT, LIVES


class FlightTests(unittest.TestCase):
    def test_midpoint_counters_and_speed(self):
        flight = Flight(6)
        world = SimpleNamespace(target=np.array([1., 0.]), pos=np.zeros(2), vel=np.array([.3, .7]))
        for tick in range(6):
            world.down = tick in (1, 2, 5)
            world.crashes = int(tick >= 1) + int(tick >= 5)
            world.reached = int(tick >= 3)
            flight(tick, world, None, None, 0)
        data = flight.result()
        self.assertEqual((data["targets"], data["crashes"]), (1, 2))
        self.assertEqual((data["last_half_targets"], data["last_half_crashes"]), (1, 1))
        self.assertEqual(data["longest_flight_s"], DT * 2)
        self.assertEqual(data["airborne_min"], DT * 3 / 60)
        self.assertAlmostEqual(data["last_half_air_pct"], 200 / 3)
        self.assertAlmostEqual(data["last_half_approach_m_s"], .3)

    def test_never_invents_airtime_or_a_failed_measurement(self):
        flight = Flight(1)
        with self.assertRaises(ValueError):
            flight.result()
        flight(0, SimpleNamespace(crashes=1, reached=0, down=True), None, None, -1)
        self.assertEqual(flight.result()["last_half_air_pct"], 0)
        self.assertIsNone(flight.result()["last_half_approach_m_s"])

    def test_observer_cannot_change_a_flight(self):
        for name in ("pilot", "course", "rough_pilot"):
            with self.subTest(name=name):
                life = LIVES[name].scaled(.003)
                control = live(life, 2, load("noise")(2))
                observer = Flight(len(control.valence))
                observed = live(life, 2, load("noise")(2), watch=observer)
                np.testing.assert_array_equal(control.valence, observed.valence)
                np.testing.assert_array_equal(control.tags, observed.tags)
                result = observer.result()
                self.assertEqual(result["airborne_min"], int(np.sum(observed.tags == 0)) * DT / 60)
                self.assertEqual(result["crashes"], np.sum(np.diff(observed.tags.astype(int), prepend=0) == 1))

    def test_cached_results_include_the_same_flight_counters(self):
        scale = .003
        job = ("noise", "course", 2, scale, bench._source_stamp())
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "CACHE", Path(tmp)):
            _, _, baseline, _, plain = bench._one_life(job)
            # A previous, unobserved trajectory is not a cache hit for a
            # request for flight counters.
            checkpoint.completed_life(Path(tmp), "flight", job[-1], "noise",
                                      LIVES["course"].scaled(scale), 2, load("noise")(2))
            _, _, fresh, _, observed = bench._one_life(job, "flight")
            with patch.object(checkpoint, "live", side_effect=AssertionError("cache miss")):
                _, _, repeat, _, restored = bench._one_life(job, "flight")
            self.assertEqual(plain, observed)
            self.assertEqual(observed, restored)
            np.testing.assert_array_equal(baseline.valence, fresh.valence)
            np.testing.assert_array_equal(fresh.valence, repeat.valence)

    def test_recording_is_passive_and_captures_every_transition(self):
        for name in ("pilot", "course", "rough_pilot"):
            with self.subTest(name=name):
                life = LIVES[name].scaled(.0051)
                expected = live(life, 1, load("noise")(1))
                movie = Recorder(len(expected.tags), "noise", name, 1)
                actual = live(life, 1, load("noise")(1), watch=movie)
                np.testing.assert_array_equal(expected.valence, actual.valence)
                np.testing.assert_array_equal(expected.tags, actual.tags)
                data = movie.result()
                tape = json.loads(gzip.decompress(base64.b64decode(data.pop("recording"))))
                self.assertEqual(tape["summary"], data)
                frames = tape["frames"]
                ticks = [frame["tick"] for frame in frames]
                self.assertEqual(ticks, sorted(set(ticks)))
                self.assertEqual((ticks[0], ticks[-1]), (1, len(expected.valence)))
                self.assertLessEqual(max(np.diff(ticks)), 5)
                changes = set((np.flatnonzero(np.diff(expected.tags)) + 2).tolist())
                self.assertTrue(changes.issubset(ticks))
                self.assertEqual(sum(f["down"] and not p["down"] for p, f in zip(frames, frames[1:])),
                                 data["crashes"])
                self.assertEqual(frames[-1]["reached"], data["targets"])
                self.assertEqual(len(frames[0]["rays"]) * 3, len(tape["room"]["ray_dirs"]))
                self.assertEqual(bool(tape["room"]["boxes"]), name == "course")

    def test_replay_cache_keeps_real_frames_separate_from_plain_counters(self):
        job = ("noise", "course", 3, .003, bench._source_stamp())
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "CACHE", Path(tmp)):
            _, _, baseline, _, counters = bench._one_life(job, "sample")
            _, _, fresh, _, recorded = bench._one_life(job, "sample", record_flights=True)
            with patch.object(checkpoint, "live", side_effect=AssertionError("cache miss")):
                _, _, repeat, _, restored = bench._one_life(job, "sample", record_flights=True)
            self.assertEqual(restored, recorded)
            encoded = recorded.pop("recording")
            self.assertEqual(counters, recorded)
            np.testing.assert_array_equal(baseline.valence, fresh.valence)
            np.testing.assert_array_equal(fresh.valence, repeat.valence)
            key = publish(encoded, Path(tmp))
            movie = Path(tmp, key + ".json.gz")
            self.assertEqual(hashlib.sha256(movie.read_bytes()).hexdigest(), key)
            movie.unlink()
            self.assertEqual(publish(restored["recording"], Path(tmp)), key)
            self.assertTrue(movie.exists())
