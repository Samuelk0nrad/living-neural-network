"""Cross-check analytical shortlist treatment against explicit orderings."""

from itertools import permutations
from unittest import TestCase

import numpy as np

from lab.continual.loop import cohort, effects, shortlist


class Shortlist(TestCase):
    def test_bad_final_choice_versus_missing_the_best_pair(self):
        y = np.array([[0.9, 0.8, 0.2, 0.1, 0.4, 0.6, 0.7]])
        p = y.copy()
        p[:, :2] = [0.8, 0.9]
        r = shortlist.measure(p, y)
        self.assertAlmostEqual(r["shortlist"], 0)
        self.assertAlmostEqual(r["final"], 0.1)
        self.assertTrue(r["all"] > 0.9)
        self.assertEqual(r["top"], 0)
        self.assertAlmostEqual(r["gain"], -0.1)
        self.assertEqual(r["advantage"], 0)
        q = shortlist.measure(-y, y)
        self.assertAlmostEqual(q["shortlist"], 0.7)
        self.assertAlmostEqual(q["final"], 0.1)
        self.assertAlmostEqual(q["normalized"], 0.875)
        self.assertAlmostEqual(q["advantage"], -0.7)

    def test_expected_regret_with_ties_at_either_boundary(self):
        y = np.array([5, 2, 4, 0, 1, 1, 3], float)
        for p in (np.ones(7), np.array([2, 4, 2, 2, 2, 2, 1]), np.array([1, 0, 0, 0, 3, 3, 3])):
            best = []
            choice = []
            for order in permutations(range(7)):
                first, second, *_ = sorted(order, key=lambda i: -p[i])
                best.append(max(y[first], y[second]))
                choice.append(y[first])
            row = shortlist.measure(p[None], y[None])
            self.assertAlmostEqual(row["shortlist"], max(y) - np.mean(best))
            self.assertAlmostEqual(row["final"], np.mean(best) - np.mean(choice))
            self.assertAlmostEqual(row["advantage"], np.mean(best) - 5)

    def test_tied_runners_and_flat_questions_do_not_change_weight(self):
        p = np.array([[0, 1, 0, -1, -1, -1, -1], [0, 2, 2, 2, 2, 2, 2], [4, 2, 0, 0, 0, 0, 0]])
        y = np.array([[3, 2, 2, 0, 0, 0, 0], [4, 4, 2, 2, 1, 1, 1], [4, 1, 0, 0, 0, 0, 0]])
        # First row gets 0 and half credit against its two runners. The
        # second has no consequential top pair. The last has a gap of three.
        self.assertAlmostEqual(shortlist.measure(p, y)["top"], (0.25 + 3) / 4)
        same = shortlist.measure(p, np.full_like(p, 0.12345, dtype=float))
        self.assertIsNone(same["top"])
        self.assertIsNone(same["all"])
        self.assertEqual(same["normalized"], 0)
        with self.assertRaises(ValueError):
            shortlist.measure(p[:, :-1], y)

    def test_common_history_uses_parent_futures_and_both_delays(self):
        rng = np.random.default_rng(35898)
        shape = (2, 7, 2, 8, 2, 7)
        y = rng.random(shape + (4,))
        forecasts = rng.random(shape)
        data = {
            "models": ["parent", "practice"],
            "forecast": forecasts,
            "trace": y,
            "common": np.stack((forecasts[0], y[0].mean(-1))),
        }
        rows = shortlist.block(data)
        for j, q in enumerate(rows["practice"]["actor"]):
            baseline = effects.choice(forecasts[1, :, j], y[1, :, j].mean(-1))
            self.assertAlmostEqual(q["gain"], baseline["gain"])
            self.assertAlmostEqual(q["shortlist"] + q["final"], baseline["missed"])
        for q in rows["practice"]["parent"]:
            self.assertAlmostEqual(q["shortlist"], 0)
            self.assertAlmostEqual(q["final"], 0)
            self.assertEqual(q["all"], 1)
        with self.assertRaises(ValueError):
            shortlist.summarize([rows])
        summary = shortlist.summarize([rows for _ in cohort.FITS])
        self.assertAlmostEqual(summary["practice"]["parent"]["contrasts"]["shortlist"]["gain"], 0)
        self.assertIn("Pair advantage", shortlist.results({"first": summary}))
