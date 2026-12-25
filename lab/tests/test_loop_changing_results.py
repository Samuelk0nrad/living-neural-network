"""Use synthetic paired starts to distinguish learning, retention and transfer."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, coverage_eval, flight, guards, motor_memory
from lab.continual.loop import changing_results as report

PLAN = report.PLAN
INDEX = PLAN.cases.index
TRACKER = motor_memory.BODIES.index("tracker")
AIR = archive.BODIES.index("raw_drone")


def sample():
    data = {k: np.zeros((12, *shape)) for k, shape in coverage_eval.shapes(PLAN).items()}
    airborne = np.zeros((12, *flight.shapes(PLAN)["values"]))
    airborne[..., 3:5] = np.array([1000, 3000])[None, :, None]
    airborne[..., 2] = [20, 60]
    return data, airborne


def expanded(data):
    """Repeat the eight artificial starts to keep the original examples' means."""
    tracker = np.zeros((12, len(PLAN.learned), 32, 4, 2))
    goals = np.zeros((12, len(PLAN.learned), 32, 4, 3))
    for j, k in enumerate(PLAN.learned):
        trial = data["switch"][:, INDEX(k), :, TRACKER]
        tracker[:, j, :, 0] = np.tile(trial[..., :2], (1, 4, 1))
        tracker[:, j, :, 1] = np.tile(trial[..., 2:], (1, 4, 1))
        goals[:, j] = np.tile(data["reversal"][:, INDEX(k), :, :, 0], (1, 4, 1, 1))
    return {"tracker": tracker, "goals": goals}


def matched(data):
    """Keep initial trajectories, sham motor changes and truthful feedback paired."""
    native = data["values"][:, :, :7, 0].swapaxes(2, 3)
    delayed = data["lag"][:, :, :, 1]
    delayed[..., 1] = native[..., 1]
    delayed[..., 0] = native[..., 0] + (delayed[..., 2] - native[..., 2]) / 2
    motors = [archive.BODIES.index(b) for b in motor_memory.BODIES]
    data["switch"][..., 3] = np.take(native[..., 2], motors, axis=3)
    data["goals"][..., guards.GOALS.index("reversal")] = data["reversal"][..., 0, 2]
    return data


def treatment():
    data, airborne = sample()
    native = data["values"]
    native[:, :, :7, 0, :, 2] = 0.375
    data["lag"][:, :, :, 1, :, 2] = 0.25
    tracker = data["switch"][..., TRACKER, :]
    tracker[..., 2] = 0.5
    tracker[:, INDEX("rewire"), :, 2] = 0.375
    tracker[:, INDEX("flips"), :, 1] = -0.6
    data["switch"][:, INDEX("flips"), :, 0, 0] = -0.9
    for k, switched, goal in (
        ("lag", 0.125, 0.1),
        ("rewire", 0.375, -0.2),
        ("flips", 0.25, 0.15),
        ("both_changes", 0.625, 0.3),
        ("fixed_offset", -0.125, 0.2),
        ("new_offset", 0.25, 0.35),
        ("quiet", 0.0, 0.5),
    ):
        tracker[:, INDEX(k), :, 0] = switched
        goals = data["reversal"][:, INDEX(k)]
        goals[..., 0] = 0.75
        goals[..., 0, 1] = 0.2
        goals[..., 0, 2] = goal + np.array([-0.15, -0.05, 0.05, 0.15])
        goals[..., 1, 2] = -0.8
    native[:, INDEX("flips"), ..., 0] = -0.15
    native[:, INDEX("flips"), AIR, ..., 0] = 0.0
    native[:, INDEX("quiet"), :, :, :, 0] = np.array([0.1, 0.3])[:, None]
    native[:, INDEX("quiet"), AIR, :, :, 0] = np.array([0.7, -0.051])[:, None]
    native[:, INDEX("fixed_offset"), AIR, 0, :, 0] = -0.09
    native[:, INDEX("new_offset"), AIR, 0, :, 0] = -0.08
    both = native[:, INDEX("both_changes")]
    both[..., 0] = 0.4
    both[:, archive.BODIES.index("tray"), ..., 0] = -0.1
    both[:, AIR, 0, 0, 3] = 1
    air = airborne[:, flight.cases(PLAN).index("both_changes"), 0]
    air[..., 0] = 0.4
    air[:, 0, 0, 1:5] = (1, 2, 900, 899)
    air[:, 0, 1, 1:5] = (3, 2, 2700, 2697)
    air[:, 1, 1, 1:5] = (1, 25, 2900, 2899)
    return matched(data), airborne


class ChangedPractice(TestCase):
    def test_exact_family_and_direction(self):
        data, air = treatment()
        study = report.summarize(data, air, expanded(data))
        expected = {
            "rewire-lag-switched": 0.25,
            "flips-lag-switched": 0.125,
            "both_changes-lag-switched": 0.50,
            "both_changes-lag-reversal": 0.2,
            "new_offset-fixed_offset-reversal": 0.15,
            "new_offset-fixed_offset-switched": 0.375,
            "quiet-lag-old": 0.2,
            "quiet-lag-reversal": 0.4,
        }
        self.assertEqual(list(study["tests"]), list(expected))
        for key, gain in expected.items():
            trial = study["tests"][key]
            np.testing.assert_allclose(trial["blocks"], np.full(12, gain))
            self.assertEqual(trial["adjusted"], 8 / 4096)
            self.assertTrue(trial["passed"])
        means = study["means"]["both_changes"]
        self.assertAlmostEqual(means["cost"], -0.125)
        self.assertAlmostEqual(means["goal_before"], 0.75)
        self.assertAlmostEqual(means["goal_two"], 0.2)
        self.assertAlmostEqual(means["goal_drop"], 0.45)
        self.assertAlmostEqual(means["lag_cost"], 0.125)
        self.assertAlmostEqual(means["rover"], 0.4)
        self.assertAlmostEqual(means["old"], 0.35)
        self.assertAlmostEqual(study["changes"]["rewire-lag"]["cost"]["gain"], -0.375)
        self.assertAlmostEqual(study["interaction"]["switched"]["gain"], 0.125)
        self.assertAlmostEqual(study["interaction"]["reversal"]["gain"], 0.45)

    def test_margins_distinguish_named_reference_and_lag(self):
        data, air = treatment()
        trials = report.summarize(data, air, expanded(data))["tests"]
        self.assertTrue(trials["both_changes-lag-reversal"]["useful"])
        for key, failed in (
            ("rewire-lag-switched", "lag_steady"),
            ("flips-lag-switched", "lag_old"),
            ("new_offset-fixed_offset-reversal", "lag_flight"),
        ):
            self.assertTrue(trials[key]["joint"])
            self.assertFalse(trials[key][failed])
            self.assertFalse(trials[key]["useful"])
        self.assertFalse(trials["quiet-lag-old"]["kept_flight"])
        self.assertFalse(trials["quiet-lag-old"]["joint"])
        data["values"][:, INDEX("fixed_offset"), AIR, 0, :, 0] = 0.08
        data["values"][:, INDEX("new_offset"), AIR, 0, :, 0] = 0.02
        matched(data)
        changes = report.summarize(data, air, expanded(data))["changes"]
        key = "new_offset-fixed_offset-switched"
        trial = report.primary(changes)[key]
        self.assertTrue(trial["lag_flight"])
        self.assertFalse(trial["kept_flight"])
        self.assertFalse(trial["useful"])
        limits = changes["new_offset-fixed_offset"]["now"]
        limits["low"] = -0.05
        self.assertFalse(report.primary(changes)[key]["useful"])
        limits["low"] = float(np.nextafter(-0.05, 0.0))
        self.assertTrue(report.primary(changes)[key]["useful"])

    def test_ties_holm_and_fits_instead_of_start_votes(self):
        data, air = sample()
        t = data["switch"][..., TRACKER, :]
        # A lower steady score reduces cost without any gain on switched motors.
        t[:, INDEX("flips"), :, 2] = -0.7
        t[:10, INDEX("rewire"), :, 0] = 0.25
        t[10:, INDEX("rewire"), :, 0] = 0.0625
        t[10:, INDEX("rewire"), 0, 0] = -0.9375
        t[:9, INDEX("both_changes"), :, 0] = 0.25
        t[:11, INDEX("new_offset"), :, 0] = 0.02
        t[11, INDEX("new_offset"), :, 0] = -0.16
        study = report.summarize(data, air, expanded(data))
        tests = study["tests"]
        self.assertLess(study["changes"]["flips-lag"]["cost"]["gain"], 0)
        self.assertEqual(tests["flips-lag-switched"]["positive"], 0)
        rewired = tests["rewire-lag-switched"]
        self.assertEqual((rewired["positive"], rewired["negative"]), (10, 2))
        self.assertEqual(rewired["p"], 79 / 4096)
        self.assertEqual(rewired["adjusted"], 6 * 79 / 4096)
        self.assertFalse(rewired["passed"])
        tied = tests["both_changes-lag-switched"]
        self.assertEqual(tied["p"], 1 / 512)
        self.assertLess(tied["adjusted"], 0.05)
        self.assertFalse(tied["passed"])
        mixed = tests["new_offset-fixed_offset-switched"]
        self.assertGreater(mixed["gain"], 0)
        self.assertLess(mixed["low"], 0)
        self.assertFalse(mixed["passed"])

    def test_independent_guards_retention_and_crash_counts(self):
        from lab.continual.loop import change_starts

        data, air = treatment()
        extra = expanded(data)
        matrices = [{k: v[i] for k, v in extra.items()} for i in range(12)]
        with (
            patch.object(report.refinement_results, "paired_visits", return_value=(data, air)) as visits,
            patch.object(change_starts, "read", side_effect=matrices) as loader,
        ):
            study = report.summary()
            visits.assert_called_once_with(PLAN)
            self.assertEqual([call.args for call in loader.call_args_list], [(i,) for i in range(1240, 1252)])
        self.assertEqual(study["below"]["both_changes"], ["tray"])
        self.assertFalse(study["protections"]["both_changes"]["retained"])
        self.assertEqual(len(set(report.GUARDS)), 21)
        record = study["guards"]["both_changes"]
        self.assertTrue(set(report.GUARDS) <= record["changes"].keys())
        self.assertIn("tray", record["decision"]["losses"])
        self.assertIn("raw_drone", record["decision"]["increased"])
        self.assertFalse(record["decision"]["against_rank"])
        flights = study["flight"]["both_changes"]
        self.assertEqual((flights["0_20"]["free"], flights["0_20"]["events"]), (84, 12))
        self.assertEqual((flights["0_60"]["free"], flights["0_60"]["events"]), (72, 48))
        self.assertEqual(flights["40_60"]["free"], 96)
        self.assertAlmostEqual(flights["0_20"]["first"], 17.75)
        text = report.results(study)
        self.assertEqual(text, report.results(json.loads(json.dumps(study, allow_nan=False, sort_keys=True))))
        for term in (
            "New offset − Fixed offset",
            "Motor interaction",
            "84/96",
            "72/96",
            "21 protected",
            "Rank (8 starts)",
            "Lag (32 starts)",
            "Rewire − Lag on rover",
            "Motor 0 vs Lag",
            "Means at 32",
        ):
            self.assertIn(term, text)

    def test_missing_or_unmatched_measurements_rejected(self):
        data, air = sample()
        extra = expanded(data)
        with self.assertRaises(ValueError):
            report.summarize(data, air[:-1], extra)
        with self.assertRaises(ValueError):
            report.summarize(data | {"switch": data["switch"][:, :, :7]}, air, extra)
        data["switch"][0, 0, 0, TRACKER, 3] = 0.3
        with self.assertRaises(ValueError):
            report.summarize(data, air, extra)
        data["switch"].fill(0.0)
        data["reversal"][0, 0, 0, 0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            report.summarize(data, air, extra)

    def test_expanded_trackers_and_goals_leave_native_guards_unchanged(self):
        data, air = treatment()
        data["switch"][:, INDEX("rank"), :, TRACKER, 0] = 0.45
        extra = expanded(data)
        index = PLAN.learned.index
        extra["tracker"][:, index("rewire"), 8:, 0, 0] = -0.125
        extra["tracker"][:, index("both_changes"), 8:, 1, 0] = 0.25
        extra["goals"][:, index("quiet"), 8:] = [0.25, -0.2, -0.5]
        study = report.summarize(data, air, extra)
        self.assertEqual(study["starts"], {"fits": 12, "native": 8, "expanded": 32, "rank": 8})
        tests = study["tests"]
        self.assertEqual(len(tests), 8)
        for key, trial in tests.items():
            self.assertEqual(trial["starts"], 8 if key == "quiet-lag-old" else 32)
            self.assertEqual(len(trial["blocks"]), 12)
            nested = study["sensitivity"][key]
            self.assertNotIn("p", nested["8"])
            if key == "quiet-lag-old":
                self.assertIsNone(nested["32"])
            else:
                self.assertEqual(nested["32"]["gain"], trial["gain"])
                self.assertEqual(nested["32"]["positive"], trial["positive"])
                self.assertNotIn("p", nested["32"])
        for key, first, all_starts in (("rewire-lag-switched", 0.25, -0.125), ("quiet-lag-reversal", 0.4, -0.35)):
            self.assertAlmostEqual(study["sensitivity"][key]["8"]["gain"], first)
            self.assertEqual(study["sensitivity"][key]["8"]["positive"], 12)
            self.assertAlmostEqual(tests[key]["gain"], all_starts)
            self.assertEqual(tests[key]["positive"], 0)
            self.assertFalse(tests[key]["passed"])
        self.assertTrue(tests["both_changes-lag-switched"]["joint"])
        self.assertFalse(tests["both_changes-lag-switched"]["lag_steady"])
        self.assertFalse(tests["both_changes-lag-switched"]["useful"])
        self.assertAlmostEqual(study["means"]["rank"]["switched"], 0.45)
        self.assertAlmostEqual(study["means"]["both_changes"]["cost"], -0.3125)
        self.assertAlmostEqual(study["interaction"]["switched"]["gain"], 0.5)
        self.assertAlmostEqual(study["means"]["quiet"]["goal_before"], 0.375)
        self.assertAlmostEqual(study["means"]["quiet"]["goal_two"], -0.1)
        self.assertAlmostEqual(study["means"]["quiet"]["goal_drop"], 0.625)
        self.assertAlmostEqual(study["guards"]["quiet"]["means"]["reversal"], 0.5)
        self.assertAlmostEqual(study["guards"]["rewire"]["means"]["early"], 0.375 / 3)

    def test_single_motor_average_is_paired_before_resampling(self):
        data, air = sample()
        extra = expanded(data)
        tracker = extra["tracker"]
        lag = PLAN.learned.index("lag")
        rewired = PLAN.learned.index("rewire")
        varying = np.arange(12)[:, None] / 64
        tracker[:, lag, :, 2:, 0] = (0.25, -0.125)
        tracker[:, rewired, :, 2, 0] = 0.375 + varying
        tracker[:, rewired, :, 3, 0] = 0.125 - varying
        tracker[:, rewired, 8:, 2:, 1] = (0.75, -0.5)
        study = report.summarize(data, air, extra)
        self.assertEqual(set(study["isolated"]), set(PLAN.learned))
        first = study["isolated"]["rewire"]["10-12"]
        late = study["isolated"]["rewire"]["10-20"]
        np.testing.assert_array_equal(first["motor_0"]["blocks"], 0.125 + varying.ravel())
        np.testing.assert_array_equal(first["motor_1"]["blocks"], 0.25 - varying.ravel())
        self.assertEqual(first["average"]["mean"], 0.25)
        self.assertEqual(first["average"]["low"], 0.1875)
        self.assertEqual(first["average"]["high"], 0.1875)
        self.assertEqual(late["average"]["gain"], 0.09375)
        self.assertEqual(late["motor_1"]["gain"], -0.375)
        for window in (first, late):
            for record in window.values():
                self.assertNotIn("p", record)
                self.assertNotIn("passed", record)
        self.assertEqual(study["tests"]["rewire-lag-switched"]["gain"], 0)

    def test_expanded_rows_must_match_every_original_start(self):
        data, air = treatment()
        extra = expanded(data)
        for missing in (None, {}, {"goals": extra["goals"]}, {"tracker": extra["tracker"]}):
            with self.assertRaises(ValueError):
                report.summarize(data, air, missing)
        for key in extra:
            for corrupt in (extra[key][:-1], extra[key][:, :, :31], extra[key].astype(np.float32)):
                with self.assertRaises(ValueError):
                    report.summarize(data, air, extra | {key: corrupt})
        for key, start, field, window, value in (
            ("tracker", 7, 0, 1, 0.11),
            ("tracker", 1, 1, 0, 0.22),
            ("goals", 0, 3, 2, 0.33),
            ("goals", 7, 1, 0, 0.44),
            ("goals", 31, 0, 2, np.nan),
            ("tracker", 8, 2, 1, np.inf),
            ("tracker", 31, 3, 0, 1.1),
        ):
            corrupt = extra[key].copy()
            corrupt[-1, -1, start, field, window] = value
            with self.assertRaises(ValueError):
                report.summarize(data, air, extra | {key: corrupt})
