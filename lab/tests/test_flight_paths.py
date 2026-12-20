import base64
from collections import deque
import copy
import gzip
import json
import unittest

import numpy as np

from lab.brains import load
from lab.life import live
from lab.replay import Recorder
from lab.suite import DT, LIVES
from research.tools.flight_actions import PUSH, SIGNAL, STEPS, future, menu, moments, state, summarize
from research.tools.flight_follow import CHOICES, cue, run as follow_route
from research.tools.flight_paths import audit, nearest
from research.tools.flight_timing import LEADS, assess, incidents
from research.tools.flight_warnings import Trial, count, quiet, signals, thresholds


class PathTests(unittest.TestCase):
    def test_route_warning_uses_three_live_samples_and_drops_stale_approaches(self):
        readings = dict(lidar=np.array([.1, .2]), updown=np.array([.3, .4]))
        peaks = deque(maxlen=3)
        for tick in range(1, 15):
            self.assertFalse(cue(peaks, tick, readings, 0., .98))
        readings["lidar"][0] = .6
        self.assertTrue(cue(peaks, 15, readings, 0., .98))
        self.assertFalse(cue(peaks, 20, readings, -1., .98))
        readings["lidar"][0] = 1.
        self.assertFalse(cue(peaks, 25, readings, 0., .98))
        self.assertFalse(cue(peaks, 30, readings, 0., .98))
        self.assertTrue(cue(peaks, 35, readings, 0., .98))

    def test_no_alert_reproduces_the_entire_route_in_every_arm(self):
        result = follow_route(0, 10., scale=.008)
        self.assertEqual(result["checked_ticks"], 240)
        base = result["choices"]["continue"]
        self.assertEqual(base["alerts"], 0)
        for label in CHOICES:
            self.assertEqual(result["choices"][label], base)

    def test_timing_pairs_same_impacts_and_separates_short_flights(self):
        film = {"ticks": 2000, "frames": [
            {"tick": t, "down": x} for t, x in (
                (1, False), (1020, True), (1030, True), (1050, False),
                (1090, True), (1110, False), (1260, True), (1290, False),
                (1830, True), (1860, False),
            )
        ]}
        starts = incidents(film)
        # Too early, one short flight, a full match, then an incomplete window.
        self.assertEqual(starts.pop(1090 - LEADS[0]),
                         dict(impact=1090, lead=LEADS[0], paired=False))
        self.assertEqual(starts, {1260 - lead: dict(impact=1260, lead=lead, paired=True)
                                  for lead in LEADS})

    def test_timing_counts_a_rescue_only_through_the_extra_second(self):
        rows = []
        for late, size in ((75, .2), (76, .4), (25, 0.)):
            rows.append({"outcomes": {"continue": {"first": 25, "mean_valence": 0.},
                                      "release": {"first": late, "mean_valence": .1,
                                                  "modified_ticks": 0 if size == 0 else 25,
                                                  "max_distance": size}}})
        results = assess(rows, LEADS[0])
        self.assertEqual(results["preventable"], 1)
        self.assertEqual(results["unavailable"], 1)
        self.assertEqual(results["median"], .2)

    def test_trial_selection_uses_the_cue_and_a_refractory_period_only(self):
        times = np.array([3., 10., 10.1, 10.2, 14., 14.1, 14.2, 16., 16.1])
        trial = Trial(0, times, {SIGNAL: np.ones(len(times))}, 10., 20., np.array([]), np.array([]))
        chosen = moments(trial, .8)
        self.assertEqual(chosen, [505, 705])
        trial.impacts = times + .01
        self.assertEqual(moments(trial, .8), chosen)

    def test_control_and_order_probes_share_the_same_commands(self):
        requests = np.random.default_rng(42).uniform(-1, 1, (PUSH, 4))
        paths = menu(requests, 2, 199)
        np.testing.assert_array_equal(paths["reverse_order"], -requests[::-1])
        self.assertEqual(sorted(map(tuple, paths["reverse_order"])), sorted(map(tuple, paths["shuffled_order"])))
        np.testing.assert_allclose(np.linalg.norm(paths["opposite"], axis=1), np.linalg.norm(paths["random"], axis=1))
        self.assertIsNone(paths["continue"])

    def test_unmodified_copy_reproduces_every_future_tick(self):
        brain = load("reflex2:inner='tumble'")(2)
        expected = []
        observed = []

        def watch(tick, world, senses, actions, feeling):
            if tick == 70:
                row, predictions = future(brain, world, 2, senses, feeling, None)
                self.assertEqual(row["modified_ticks"], 0)
                expected.extend(predictions)
                future(brain, world, 2, senses, feeling, np.zeros((PUSH, 4)))
            if 70 < tick <= 70 + STEPS:
                observed.append(state(world, feeling))

        record = live(LIVES["course"].scaled(.005), 2, brain, watch=watch)
        self.assertFalse(record.error)
        self.assertEqual(len(expected), STEPS)
        np.testing.assert_array_equal(expected, observed)

    def test_avoided_and_new_crashes_are_both_counted(self):
        def pair(a, b):
            return {"outcomes": {"continue": {"first": a, "mean_valence": 0.},
                                 "release": {"first": b, "mean_valence": 0.1}}}
        rows = [pair(10, None), pair(None, 100), pair(25, 30)]
        early = summarize(rows, "release", 1)
        late = summarize(rows, "release", 4)
        self.assertEqual((early["prevented"], early["caused"]), (1, 0))
        self.assertEqual((late["prevented"], late["caused"]), (1, 1))
        self.assertEqual(summarize(rows, "any_clear", 4)["still_crash"], 1)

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
