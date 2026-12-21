"""Proposal clocks, action distributions and exact selection controls."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import (
    balanced,
    command_interval,
    latency_selection,
    screen,
    selection,
    timing_check,
)
from lab.continual import proposal_sampling as study


class ProposalSamplingTests(TestCase):
    def test_budget_signs_draws_and_bounds(self):
        for motors in (1, 2, 4):
            seed = latency_selection.seeds(340)[0]
            uniform = list(command_interval.proposals(seed, motors, 4, "budget"))
            for mode in study.MODES:
                menus = list(study.menus(seed, motors, mode))
                self.assertEqual(list(map(len, menus)), [19, 21] * 125)
                self.assertEqual(sum(map(len, menus)), 5000)
                for base, menu in zip(uniform, menus, strict=True):
                    split = 1 + len(menu) // 2
                    self.assertFalse(menu[0].any())
                    self.assertTrue(np.all(np.abs(menu) <= 1))
                    self.assertTrue(np.array_equal(menu[1:split], -menu[split:]))
                    self.assertTrue(np.array_equal(np.sign(base), np.sign(menu)))
                    if mode == "uniform":
                        self.assertTrue(np.array_equal(base, menu))

    def test_vector_maps_preserve_direction_and_coordinate_maps_have_the_intended_strength(self):
        x = np.array([[0.5, 0.25, 0.125], [0.0625, -0.25, 0.0], [1.0, -0.5, 0.5], [0, 0, 0]])
        raw = np.concatenate((np.zeros((1, 3)), x, -x))
        original = raw.copy()
        radius = np.max(abs(x), axis=1)
        with np.errstate(all="raise"):
            for name, power in (("radius-square", 2), ("radius-root", 0.5), ("flat-radius", 3)):
                vectors = study.transform(raw, name)[1 : len(x) + 1]
                np.testing.assert_allclose(np.max(abs(vectors), axis=1), radius**power)
                np.testing.assert_allclose(vectors * radius[:, None], x * radius[:, None] ** power)
            small = study.transform(raw, "square")
            large = study.transform(raw, "root")
            np.testing.assert_allclose(abs(small), abs(raw) ** 2)
            np.testing.assert_allclose(abs(large) ** 2, abs(raw))
            self.assertTrue(np.array_equal(study.transform(raw, "uniform"), raw))
        np.testing.assert_array_equal(raw, original)

    def test_mixture_uses_near_and_far_commands_and_preserves_surplus_pair(self):
        for raw in list(command_interval.proposals(44000, 3, 4, "budget"))[:2]:
            mixed = study.transform(raw, "mixture")
            for j, mode in enumerate(("uniform", "radius-square", "radius-root")):
                indices = np.arange(1 + j, 1 + len(raw) // 2, 3)
                np.testing.assert_array_equal(mixed[indices], study.transform(raw, mode)[indices])

    def test_uniform_adapter_observes_only_ordinary_outcomes_and_keeps_weights_frozen(self):
        seed = latency_selection.seeds(340)[0]
        net = selection.configure(balanced.BalancedProbe(340, "motion", True, width=8), "p0.001")
        weights = [x.copy() for x in net.weights]
        for delayed in (False, True):
            a, b = screen.body("tracker", seed), screen.body("tracker", seed)
            if delayed:
                a, b = timing_check.Delay(a), timing_check.Delay(b)
            expected = command_interval.visit(net, a, seed, 4, "budget")
            actual, power, zero = study.visit(net, b, seed, "uniform")
            self.assertEqual(study.encode(actual), study.encode(expected))
            np.testing.assert_array_equal(a.observation, b.observation)
            self.assertTrue(0 <= power <= 1)
            self.assertTrue(0 <= zero <= 250)
        for previous, current in zip(weights, net.weights, strict=True):
            np.testing.assert_array_equal(previous, current)

    def test_refuses_unrecognized_runs_before_touching_weights(self):
        with patch.object(study.demo, "load", side_effect=AssertionError):
            for bad in (339, 346):
                with self.assertRaises(ValueError):
                    study.load(bad)
                with self.assertRaises(ValueError):
                    study.evaluate(bad, "uniform")
            with self.assertRaises(ValueError):
                study.evaluate(340, "unlisted")
        with self.assertRaises(ValueError):
            study.transform(np.zeros((3, 2)), "unlisted")

    def test_saved_records_have_exact_controls_and_keep_delay_and_fit_blocks_separate(self):
        data = json.loads(study.OUTPUT.read_text())
        self.assertEqual(study.OUTPUT.read_bytes(), study.encode(data))
        summaries = list(study.summarize(data))
        self.assertEqual(len(summaries), 2 * len(study.MODES))
        for row in summaries:
            self.assertEqual(row["visits"], 168)
            self.assertEqual(len(row["by_fit"]), 6)
            self.assertEqual(list(row["by_body"]), list(screen.BODIES))
            self.assertAlmostEqual(row["gain"], np.mean(list(row["by_body"].values())))
            self.assertTrue(0 <= row["zero"] <= row["visits"] * 250)
            self.assertTrue(0 <= row["power"] <= 1)
            if row["mode"] == "uniform":
                self.assertEqual((row["gain"], row["wins"], row["fits"]), (0, 0, 0))
        first = data["runs"][0]["delayed"][0]
        for key in ("seed", "decisions", "proposals", "mean"):
            old = first[key]
            first[key] += 0.00001
            with self.assertRaises(ValueError):
                study.paired(data)
            first[key] = old
        with self.assertRaises(ValueError):
            study.paired({**data, "runs": data["runs"][:-1]})
        with self.assertRaises(ValueError):
            study.paired({**data, "runs": [*data["runs"], data["runs"][0]]})
