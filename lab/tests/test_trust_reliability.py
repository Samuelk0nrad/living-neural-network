"""Report-quality interventions share one physical trajectory per four observers."""

import importlib.util
import unittest

import numpy as np

from lab.continual.trust import archive, scoring
from lab.continual.trust import reliability as r


class Channels(unittest.TestCase):
    def test_assignment_includes_permanent_and_switching_channels(self):
        actual = np.array([0.3, -0.5])
        noisy = np.array([0.7, -0.2])
        matrix = r.reports(actual, noisy, np.array([True, False]))
        np.testing.assert_array_equal(matrix, [[0.3, 0.3, 0.7, 0.7], [-0.5, -0.2, -0.5, -0.2]])
        np.testing.assert_array_equal(r.PAIR[r.PAIR], np.arange(4))
        np.testing.assert_array_equal(matrix[0], matrix[0, r.PAIR])
        self.assertTrue(np.all(matrix[1] != matrix[1, r.PAIR]))

    def test_balanced_physics_and_targets(self):
        with self.assertRaises(ValueError):
            r.schedule(3)
        for layout in r.LAYOUTS:
            world, _ = r.paths(1020, layout)
            d, g, e = r.schedule()
            self.assertEqual(len(world.kind), 192)
            np.testing.assert_array_equal(world.body._delay[:, 0] * 20, d)
            np.testing.assert_array_equal(world.kind, g)
            np.testing.assert_array_equal(world.event, e)
            np.testing.assert_array_equal(np.all(world.goal == 0, axis=1), g == "center")
            for goal in r.GOALS:
                for delay in r.DELAYS:
                    np.testing.assert_array_equal(
                        np.unique(e[(d == delay) & (g == goal)], return_counts=True)[1], [16, 16]
                    )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs the optional training environment")
    def test_single_pair_has_no_future_signal_and_uses_ordinary_scoring(self):
        bases, _ = r.source()
        tape = r.collect(r.predictor(1020, bases), 1020, 0, "cpu", count=2)
        h, m = tape["history"], tape["menu"]
        # Feedback switches only after the control. Earlier records still contain the same observations.
        np.testing.assert_array_equal(h[:, 0], h[:, 0][:, r.PAIR])
        np.testing.assert_array_equal(h[:, 1, :, :-1], h[:, 1, :, :-1][:, r.PAIR])
        np.testing.assert_array_equal(h[:, 1, :, -1, 2:], h[:, 1, :, -1, 2:][:, r.PAIR])
        self.assertTrue((h[:, 1, :, -1, 1] != h[:, 1, :, -1, 1][:, r.PAIR]).any())
        np.testing.assert_array_equal(m[..., :3], np.repeat(m[:, :, :1, :, :3], 4, axis=2))
        choice = scoring.choose(m, scoring.endpoints(m)[0])
        np.testing.assert_array_equal(choice, np.repeat(choice[:, :, :1], 4, axis=2))


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = archive.arrays(r.FILE)
        cls.values = r.validate(cls.raw)

    def test_actual_rewards_include_only_available_choices(self):
        raw = self.raw
        for path, age in ((0, 0), (1, 3), (101, 6)):
            width = 19 + 2 * ((int(r.schedule()[2][path]) + r.REPORTS[age]) % 2)
            y = raw["rewards"][0, 0, path, age, :width]
            for ch in range(len(r.CHANNELS)):
                ix = raw["index"][0, 0, path, age, ch]
                np.testing.assert_array_equal(self.values[0, 0, path, age, ch], max(y) - y[ix])
        # Every option may be poor. Padded zeroes must not count as a better option.
        ys = raw["rewards"].copy()
        ys[0, 0, 0, 0, :19] = -1
        np.testing.assert_array_equal(r.cost(raw["index"], ys)[0, 0, 0, 0], 0.0)

    def test_reject_index_padding_and_early_information(self):
        x, y = self.raw["index"].copy(), self.raw["rewards"]
        x[0, 0, 0, 0, 0, 0, 0] = 19
        with self.assertRaisesRegex(ValueError, "Invalid proposed"):
            r.cost(x, y)
        x[0, 0, 0, 0, 0, 0, 0] = (int(x[0, 0, 0, 0, 1, 0, 0]) + 1) % 19
        with self.assertRaisesRegex(ValueError, "Future"):
            r.cost(x, y)
        x = self.raw["index"].copy()
        x[0, 0, 0, 4, 0, -1, 1] = (int(x[0, 0, 0, 4, 0, -1, 0]) + 1) % 19
        with self.assertRaisesRegex(ValueError, "negative control"):
            r.cost(x, y)

    def test_fit_level_resampling_and_note(self):
        tests = r.tests(self.values)
        self.assertEqual(len(tests), 3)
        a, b = (r.CASES.index(k) for k in ("noisy", "noisy-menu"))
        expected = [v[:, :, 1:, :, a, 0].mean() - v[:, :, 1:, :, b, 0].mean() for v in self.values]
        np.testing.assert_allclose(tests["Noisy without extra record"]["diff"], expected, atol=1e-14)
        for test in tests.values():
            self.assertEqual(len(test["diff"]), 12)
            self.assertGreaterEqual(test["holm"], test["p"])
        self.assertTrue(r.PAGE.read_text().endswith(r.report(self.raw)))

    def test_change_in_favoring_the_correction_uses_the_same_menu(self):
        # Reconstruct the rate independently. Do not equate history exchange with noisy feedback.
        index = self.raw["index"]
        counts = []
        rank = r.CASES.index("rank")
        for fit in index:
            clean = bad = total = 0
            for block in fit:
                for path in block:
                    for age in path[1:]:
                        for k, options in enumerate(age):
                            live = options[0, 0]
                            if live != options[1, 0]:
                                total += 1
                                clean += int(options[rank, k % 2] == live)
                                bad += int(options[rank, 1 - k % 2] == live)
            counts.append((clean / total, bad / total))
        post, before, *_ = r.response(index, "rank")
        np.testing.assert_allclose([post["clean"], post["noisy"]], np.mean(counts, axis=0))
        self.assertEqual(before["clean"], before["noisy"])
        self.assertEqual(r.response(index, "noisy-menu")[0]["change"]["diff"], [0.0] * 12)

    def test_matched_endpoints_only_use_actual_records(self):
        index = self.raw["index"]
        counts = r.unmodified(index)
        self.assertEqual(counts[:2], (8552, 55296))
        damaged = index.copy()
        damaged[..., 1] = 100
        self.assertEqual(r.unmodified(damaged), counts)
        damaged[0, 0, 0, 1, 0, 1, 0] = 100
        with self.assertRaisesRegex(ValueError, "changed the prior"):
            r.unmodified(damaged)
