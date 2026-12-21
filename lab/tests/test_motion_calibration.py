import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, screen, selection, soft_planning
from lab.continual import motion_calibration as mc
from lab.continual.context import ContextAgent
from lab.continual.core import advance
from lab.transfer.model import SCALE


class MotionCalibrationTests(unittest.TestCase):
    def setUp(self):
        net = balanced.BalancedProbe(330, "motion", True, width=8, features=7)
        self.model = selection.configure(net, "p0.001")
        rng = np.random.default_rng(330)
        self.actions = rng.uniform(-1, 1, (12, 3))
        self.frames = rng.normal(0, 0.1, (13, 6))
        self.menu = soft_planning.commands(43000, 3, "none")[0][2]

    def recorded(self, variant, steps=12):
        agent = mc.MotionAgent(self.model, 43000, *mc.CASES[variant])
        agent.connect(6, 3)
        for t, u in enumerate(self.actions[:steps]):
            agent.observe(u, self.frames[t + 1] - self.frames[t], before=self.frames[t])
        return agent

    def test_empty_fit_uses_only_pretrained_motion_and_issued_actions(self):
        reference = ContextAgent(self.model, "frozen", 43000)
        reference.connect(6, 3)
        original = reference.forecasts(self.frames[0], self.menu, horizon=2)
        for variant in mc.CASES:
            with self.subTest(variant=variant):
                agent = self.recorded(variant, 0)
                np.testing.assert_array_equal(agent.forecasts(self.frames[0], self.menu, horizon=2), original)
                self.assertIsNone(agent.fit_motion())
                agent = self.recorded(variant)
                scores = agent.forecasts(self.frames[-1], self.menu, horizon=2)
                self.assertTrue(np.all(np.isfinite(scores)))
                action = agent.choose(self.frames[-1], self.menu, horizon=2)
                np.testing.assert_array_equal(action, self.menu[scores.mean(axis=1).argmax()])
                self.assertEqual(agent.learning.seen, 12)
                self.assertIsNone(agent.learning.optimizer)

    def test_constant_correction_is_measured_before_advancing_and_clipped(self):
        agent = self.recorded("bias-1.0", 0)
        errors = []
        for i, action in enumerate(self.actions):
            expected = self.model.dynamics.predict(agent.past, action[None])[0]
            actual = self.frames[i + 1] - self.frames[i]
            actual[0] = 100.0
            errors.append(np.clip((actual[:-1] - expected) / SCALE, -4, 4))
            agent.observe(action, actual, before=self.frames[i])
            recent = np.asarray(errors[-8:])
            np.testing.assert_allclose(agent.fit_motion()[0], recent.sum(0) / (len(recent) + 0.3), atol=1e-13)
        self.assertEqual(len(agent.records), 8)
        agent.connect(6, 3)
        self.assertEqual(len(agent.records), 8)
        agent.connect(4, 2)
        self.assertIsNone(agent.fit_motion())
        self.assertEqual(len(self.recorded("recent-6").records), 6)

    def test_leave_one_out_matches_explicitly_removing_each_row(self):
        for variant in ("bias-wire", "bias-pooled", "hybrid-wire", "hybrid-pooled"):
            with self.subTest(variant=variant):
                agent = self.recorded(variant)
                design, errors = (np.stack(col) for col in zip(*agent.records, strict=True))
                predictions = np.empty_like(errors)
                fits = []
                for i in range(errors.shape[1]):
                    x = design if design.ndim == 2 else design[:, i]

                    def ridge(rows, x=x, errors=errors, i=i):
                        a, b = x[rows], errors[rows, i]
                        return np.linalg.solve(a.T @ a + 0.3 * np.eye(x.shape[1]), a.T @ b)

                    fits.append(ridge(slice(None)))
                    for t in range(len(x)):
                        predictions[t, i] = x[t] @ ridge(np.arange(len(x)) != t)
                axis = 0 if variant.endswith("wire") else None
                scale = (errors * predictions).sum(axis) / ((predictions**2).sum(axis) + 0.01)
                expected = np.stack(fits, axis=1) * np.clip(scale, 0, 1)
                result = agent.fit_motion()
                if result.ndim == 3:
                    result = result[..., 0].T
                np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_forward_blend_predicts_from_preceding_rows(self):
        agent = self.recorded("forward-6")
        y = np.stack([r[1] for r in agent.records])
        pred = np.stack([y[:i].sum(0) / (i + 0.3) for i in range(1, len(y))])
        scale = np.clip((pred * y[1:]).sum(0) / ((pred**2).sum(0) + 0.01), 0, 1)
        np.testing.assert_allclose(agent.fit_motion()[0], y.sum(0) * scale / (len(y) + 0.3), atol=1e-12)

    def test_two_step_forecast_never_fits_on_its_imagined_history(self):
        agent = self.recorded("bias-1.0")
        past, memory = agent.past.copy(), agent.memory.copy()
        weights = [w.copy() for w in self.model.weights]
        obs = self.frames[-1].copy()
        motion = agent.fit_motion().copy()
        correction = SCALE * motion[0]
        readout = self.model.adjust(memory, past)
        first = self.model.dynamics.predict(past, self.menu) + correction
        second = self.model.dynamics.predict(advance(past, self.menu, first), self.menu) + correction
        expected = np.stack(
            [self.model.score(obs[:-1] + first, readout), self.model.score(obs[:-1] + first + second, readout)],
            axis=1,
        )
        np.testing.assert_allclose(agent.forecasts(obs, self.menu, horizon=2), expected, atol=1e-13)
        np.testing.assert_array_equal(agent.fit_motion(), motion)
        np.testing.assert_array_equal(agent.past, past)
        np.testing.assert_array_equal(agent.memory, memory)
        for w, old in zip(self.model.weights, weights, strict=True):
            np.testing.assert_array_equal(w, old)

    def test_forecast_diagnostics_leave_reference_trajectory_unchanged(self):
        def body():
            return screen.body("tracker", 43000)

        original, monitored = body(), body()
        with patch.object(original, "step", wraps=original.step) as a:
            greedy = soft_planning.visit(self.model, original, 43000, 0.0, "none")
        with patch.object(monitored, "step", wraps=monitored.step) as b:
            checked = mc.visit(self.model, monitored, 43000, "immediate", check=True)
        self.assertEqual(len(a.call_args_list), mc.STEPS)
        for sent, replay in zip(a.call_args_list, b.call_args_list, strict=True):
            np.testing.assert_array_equal(sent.args[0], replay.args[0])
        self.assertEqual(set(checked["mae"]), {"immediate", *mc.PROBES})
        self.assertTrue(all(0 <= v < np.inf for v in checked["mae"].values()))
        zero = mc.visit(self.model, body(), 43000, "zero")
        reference = soft_planning.visit(self.model, body(), 43000, None, "none")
        for key in ("mean", "early", "late", "crashes"):
            self.assertEqual(checked[key], greedy[key])
            self.assertEqual(zero[key], reference[key])

    def test_invalid_rules_and_wrong_fit_are_rejected(self):
        for config in (("bias", 1, 0), ("bias", 1, 0.3, 10), ("lag", "forward", 0.3), ("hidden", -1, 0.3)):
            with self.assertRaises(ValueError):
                mc.MotionAgent(self.model, 43000, *config)
        with self.assertRaises(ValueError):
            mc.measure(329, "immediate")
        with self.assertRaises(ValueError):
            mc.visit(self.model, screen.body("tracker", 43000), 43000, "zero", check=True)
