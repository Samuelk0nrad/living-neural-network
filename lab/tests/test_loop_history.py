"""Prediction errors may teach memory without teaching the body to stand still."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import config, effects


class Schedule(TestCase):
    def test_only_the_credit_path_changes(self):
        for history, local in config.HISTORY.items():
            current = effects.schedule(history)
            current.shapes()
            self.assertEqual(replace(current, clock=local), effects.schedule(local))
            self.assertEqual(config.INTERVENTIONS[history], config.INTERVENTIONS[local])
            self.assertEqual(config.COUPLING[history], config.COUPLING.get(local, ("single", local)))
            for invalid in [{"availability": 0.8}, {"auxiliary": 0.0}, {"cost": 0.01}]:
                with self.assertRaises(ValueError):
                    replace(current, **invalid).shapes()
        with self.assertRaises(ValueError):
            replace(effects.schedule("history_joint_crossed_slope"), batch=1).shapes()


@skipUnless(find_spec("torch"), "Training environment required")
class Credit(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(613)
        self.model = Loop(12, change=40.0, attention=True)
        self.env = Practice(5, 16, 4, 2, "cpu", variety=4, fast=1.0)

    def visit(self, clock):
        import torch

        from lab.continual.loop import effect_learning, online

        cfg = replace(effects.schedule(clock), width=12, steps=16, batch=5, layouts="4x2")
        cfg.shapes()
        original = effect_learning.supervise_effect
        first = []
        states, terms = [], []

        def observe(net, env, world, i, h, y, *args, **kwargs):
            states.append(h)
            term = original(net, env, world, i, h, y, *args, **kwargs)
            terms.append(term)
            return term

        def issued(u, i):
            first.append(u)
            return u

        self.model.zero_grad()
        torch.manual_seed(784)
        with patch.object(effect_learning, "supervise_effect", observe), patch.object(self.env, "issued", issued):
            loss, stats = online.live(self.model, self.env, cfg)
        self.assertEqual(len(states), 2)
        self.assertEqual(len(first), 16)
        # Backpropagate just the final forecasting example, bypassing reward.
        earlier, *through_action = torch.autograd.grad(
            terms[-1], [states[0], *first], allow_unused=True, retain_graph=True
        )
        self.assertTrue(all(g is None for g in through_action))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))
        return torch.stack(states).detach(), stats, torch.get_rng_state(), earlier, self.model.mix.weight.grad.clone()

    def test_past_writes_learn_with_identical_inputs_and_no_forecast_gradient_to_the_real_trajectory(self):
        import torch

        for history, local in config.HISTORY.items():
            with self.subTest(history=history):
                a, b = self.visit(local), self.visit(history)
                for x, y in zip(a[:3], b[:3], strict=True):
                    torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)
                self.assertIsNone(a[3])
                self.assertGreater(float(b[3].abs().sum()), 0)
                self.assertFalse(torch.equal(a[4], b[4]))

    def test_equal_initial_push_for_weighted_order_and_amplified_gap(self):
        import torch

        from lab.continual.loop.effect_learning import pair_loss

        truth = torch.tensor([[0.7, 0.9], [0.2, 0.9], [-0.25, 0.9]], dtype=torch.float64)
        p = torch.ones_like(truth, requires_grad=True)
        derivatives = []
        for key in ("amplify", "order", "strong"):
            (g,) = torch.autograd.grad(pair_loss(p, truth, key), p)
            self.assertTrue(torch.equal(g[:, 1], torch.zeros(3, dtype=g.dtype)))
            derivatives.append(g)
            good = pair_loss(truth, truth, key)
            self.assertLess(float(good), float(pair_loss(-truth, truth, key)))
            torch.testing.assert_close(good, pair_loss(truth.flip(0), truth.flip(0), key))
            torch.testing.assert_close(good, pair_loss(truth + 3.0, truth, key))
        torch.testing.assert_close(derivatives[0], derivatives[1], rtol=0, atol=1e-12)
        torch.testing.assert_close(8 * derivatives[0], derivatives[2], rtol=0, atol=1e-12)
        self.assertEqual(float(pair_loss(-p.detach(), truth * 0, "order")), 0.0)
        with self.assertRaises(ValueError):
            pair_loss(truth[:2], truth[:2], "order")
