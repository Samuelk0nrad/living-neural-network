import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import balanced
from lab.continual.context import examples
from lab.continual.gain_diagnostic import diagnose
from lab.continual.goals import shifted_examples
from lab.continual.lifetime import STEPS, schedule
from lab.continual.units import UnitBody, visit
from lab.continual.wire_probe import WireProbe
from lab.continual.worlds import generate


class BalancedTests(unittest.TestCase):
    def setUp(self):
        data = generate(np.random.default_rng(42), 3, 12, family="contact", sensors=5, motors=3)
        self.data = shifted_examples(examples, 22)(*data, 8)

    def test_baseline_keeps_every_gradient_and_evaluation_score(self):
        for mode in balanced.MODES:
            baseline = WireProbe(22, mode)
            probe = balanced.BalancedProbe(22, mode, False)
            self.assertEqual(sum(w.size for w in probe.weights), 4058)
            for model in (baseline, probe):
                model.importance[-1][:] = np.linspace(-0.2, 0.3, 24)
            expected, gradients = baseline.loss_and_gradients(*self.data)
            loss, actual = probe.loss_and_gradients(*self.data)
            self.assertEqual(expected, loss)
            for a, b in zip(gradients, actual, strict=True):
                np.testing.assert_array_equal(a, b)
            seed = 1942
            scores = visit(baseline, UnitBody("slide", seed, "quarter"), seed)
            measured = balanced.visit(probe, UnitBody("slide", seed, "quarter"), seed)
            stats = measured.pop("gain")
            self.assertEqual(measured, scores)
            self.assertEqual(stats["plans"], sum(not e for e, _, _ in schedule(seed, 0, 3, STEPS, grid=False)))
            self.assertIsNone(probe.gains)

    def test_centering_removes_common_offsets_per_example_and_handles_one_wire(self):
        model = balanced.BalancedProbe(22, "reward", True)
        z = np.array([[-0.3, -0.5, 0.4], [1.0, -0.1, 0.3]])
        outputs = model._gain_values(z)
        np.testing.assert_allclose(model._gain_values(z + [[5.0], [-4.5]]), outputs, atol=1e-14)
        np.testing.assert_allclose(model._gain_values(z[:, [2, 0, 1]]), outputs[:, [2, 0, 1]], atol=1e-14)
        grad = model._gain_backward(outputs, np.array([[1.0, 2.0, -1.0], [1.0, -1.0, 2.0]]))
        np.testing.assert_allclose(grad.sum(axis=-1), 0, atol=1e-14)
        for logits in (z[:, :1], z[0, :1]):
            gain = model._gain_values(logits)
            np.testing.assert_array_equal(gain, 1)
            np.testing.assert_array_equal(model._gain_backward(gain, logits), 0)
        data = generate(np.random.default_rng(16), 2, 12, family="slide", sensors=1, motors=1)
        model.importance[-1][:] = np.linspace(-0.2, 0.3, 24)
        loss, gradients = model.loss_and_gradients(*examples(*data, 8))
        self.assertTrue(np.isfinite(loss))
        for grad in gradients[-3:]:
            np.testing.assert_array_equal(grad, 0)

    def test_centered_gradient_paths_with_both_inputs(self):
        rng = np.random.default_rng(21)
        for mode in balanced.MODES:
            model = balanced.BalancedProbe(42, mode, True, width=8, features=7)
            model.importance[-1][:] = rng.normal(0, 0.2, 7)
            _, grads = model.loss_and_gradients(*self.data)
            self.assertGreater(np.linalg.norm(grads[-1]), 0)
            for w, g in zip(model.weights, grads, strict=True):
                initial = w.copy()
                direction = rng.normal(size=w.shape)
                eps = 1e-6
                w[:] = initial + eps * direction
                high = model.loss_and_gradients(*self.data)[0]
                w[:] = initial - eps * direction
                low = model.loss_and_gradients(*self.data)[0]
                w[:] = initial
                self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=2e-8)

    def test_logging_records_actual_gains_and_reversed_uses_the_same_fit(self):
        memory = self.data[0][9, :-1, 8:]
        model = balanced.BalancedProbe(42, "reward", True)
        model.importance[-1][:] = np.linspace(-0.2, 0.3, 24)
        other = model.diagnostic()
        self.assertTrue(other.centered)
        self.assertTrue(all(a is b for a, b in zip(model.weights, other.weights, strict=True)))
        gains = []
        for view in (model, other):
            view.gains = []
            _, _, gain = view.adjust(memory)
            np.testing.assert_array_equal(view.gains[0], gain[:, 0])
            gains.append(gain)
        self.assertFalse(np.allclose(*gains))
        sample = balanced.gain_stats([[0.005, 1.995], [0.01, 1.99]])
        self.assertEqual(sample["plans"], 2)
        self.assertAlmostEqual(sample["mean"], 1.0)
        self.assertAlmostEqual(sample["span"], 1.985)
        self.assertEqual(sample["near_limit"], 0.5)

    def test_matched_replay_detects_changed_inputs_even_when_the_gain_is_constant(self):
        model = WireProbe(22, "reward")
        seed = 1942
        scores = visit(model, UnitBody("slide", seed, "quarter"), seed)
        row = {"seed": seed, "body": "slide", "test": "quarter", **scores}
        summary = diagnose(model, {"mode": "reward", "init": 22, "trials": [row], "native": []})
        self.assertEqual(summary["verified_visits"], 1)
        self.assertGreater(summary["plans"], 0)
        self.assertEqual(summary["plans"], summary["changed_input"])
        self.assertEqual(summary["changed_gain"], 0)
        self.assertEqual(summary["changed_total"], 0)
        self.assertEqual(summary["changed_command"], 0)
        self.assertEqual(summary["first"]["gain"], [1.0] * 5)

    def test_paired_grid_and_one_fit_per_input_and_centering_condition(self):
        for init, mode, centered in product((150, 155), balanced.MODES, (False, True)):
            first = 22000 + 4 * (init - 150)
            model = balanced.BalancedProbe(init, mode, centered)
            with (
                patch.object(balanced, "fit", return_value=(model, 8192)) as fit,
                patch.object(balanced, "visit", return_value={"mean": 0.0}),
                patch.object(balanced, "reference_visit", return_value={"mean": 0.0}),
            ):
                entries = balanced.measure(init, mode, centered)
            fit.assert_called_once_with(init, mode, centered)
            self.assertEqual([r["mode"] for r in entries], ["motion"] if mode == "motion" else ["reward", "reversed"])
            for record in entries:
                self.assertEqual(record["centered"], centered)
                trials = record["trials"]
                native = record["native"]
                self.assertEqual(len(trials), 48)
                self.assertEqual(len(native), 8)
                self.assertEqual(
                    {(r["body"], r["test"], r["seed"]) for r in trials},
                    set(
                        product(
                            ("slide", "lattice", "rotors", "contact"),
                            ("original", "quarter", "random"),
                            range(first, first + 4),
                        )
                    ),
                )
                self.assertEqual(
                    {(r["body"], r["seed"]) for r in native},
                    set(product(("tracker", "arm"), range(first + 100, first + 104))),
                )
