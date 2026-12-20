import base64
import copy
import gzip
import json
import unittest

import numpy as np

from lab.brains import load
from lab.life import live
from lab.replay import Recorder
from lab.suite import DT, LIVES
from research.tools.flight_paths import audit, nearest
from research.tools.flight_warnings import Trial, count, quiet, signals, thresholds


class PathTests(unittest.TestCase):
    def test_distance_to_the_four_surface_categories_and_a_tie(self):
        room = dict(room=[-5, -5, 0, 5, 5, 4], radius=.2, boxes=[[0, 0, 0, 1, 1, 3]],
                    cylinders=[[3, 3, 1, 0, 4]])
        for expected, pos in (
            ("floor", [-2, 0, .1]), ("ceiling", [-2, 0, 3.9]), ("wall", [4.85, 0, 2]),
            ("obstacle", [-.15, .5, 2]), ("obstacle", [1.9, 3, 2]), ("ambiguous", [4.85, 0, .152]),
        ):
            with self.subTest(pos=pos):
                self.assertEqual(nearest({"pos": pos}, room), expected)
        with self.assertRaises(ValueError):
            nearest({"pos": [-2, 0, 1]}, room)

    def test_events_spanning_window_boundaries(self):
        # First target is hit across the midpoint, second expires, third
        # is still in play at the end. Only the second resolves wholly late.
        film = {"ticks": 20, "summary": {"targets": 1, "last_half_targets": 1,
                "crashes": 0, "last_half_crashes": 0}, "frames": []}
        for tick, target, won, near in ((1, 0, 0, 0), (10, 0, 0, .98), (11, 3, 1, 0),
                                         (15, 3, 1, .6), (19, 5, 1, 0), (20, 5, 1, 0)):
            film["frames"].append(dict(tick=tick, target=[target, 0, 1], reached=won, crashes=0,
                                       pos=[target + (.1 if near else 2), 0, 1], near=near, down=False))
        full, late = audit(film), audit(film, late=True)
        self.assertEqual((full["resolved"], full["won"], full["held_half_s"]), (2, 1, 2))
        self.assertEqual((late["resolved"], late["won"], late["targets"]), (1, 0, 1))

    def test_calibration_excludes_late_readings_and_incomplete_windows(self):
        seconds = np.arange(.1, 20.1, .1)
        early = Trial(0, seconds, {"Nearest": seconds.copy()}, 10., 20., np.array([4., 15.]),
                      np.array(["floor", "obstacle"]))
        late = copy.deepcopy(early)
        late.scores["Nearest"][90:] = 100
        self.assertEqual(thresholds([early], .05), thresholds([late], .05))
        safe = quiet(early, False)
        self.assertFalse(safe[29])  # three seconds, one second before the first hit
        self.assertTrue(safe[28])
        self.assertFalse(safe[90])
        self.assertFalse(quiet(early, True)[190])

    def test_warning_counts_each_impact_once_and_keeps_late_alerts_separate(self):
        t = Trial(0, np.array([10.1, 11., 11.5, 11.7, 11.9, 13.9, 14.6]),
                  {"alarm": np.ones(7)}, 10., 20., np.array([12., 14., 18.]),
                  np.array(["obstacle", "floor", "wall"]))
        self.assertEqual(count(t, "alarm", .5), dict(clean=2, false=2, hits=3, warned=1,
                         obstacles=1, warned_obstacles=1, last_moment=1))

    def test_replay_diagnostic_cannot_see_a_future_range(self):
        life = LIVES["course"].scaled(.01)
        observer = Recorder(round(life.phases[0].minutes * 60 / DT), "noise", "course", 1)
        live(life, 1, load("noise")(1), watch=observer)
        film = json.loads(gzip.decompress(base64.b64decode(observer.result()["recording"])))
        normal = signals(film)
        self.assertEqual(len(normal.impacts), audit(film)["crashes"])
        self.assertGreater(len(normal.impacts), 0)
        for f in film["frames"]:
            if f["tick"] > film["ticks"] // 2:
                f["rays"] = [0] * len(f["rays"])
        changed = signals(film)
        for key in normal.scores:
            mask = normal.seconds <= normal.midpoint
            np.testing.assert_array_equal(normal.scores[key][mask], changed.scores[key][mask])
        film["life"] = "rough_pilot"
        with self.assertRaises(ValueError):
            signals(film)
