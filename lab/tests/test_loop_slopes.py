"""Check a physical command derivative and the separation between teaching and acting."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("torch"), "Training environment required")
class CommandDerivative(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        before = torch.get_default_dtype()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(790101)
            try:
                torch.set_default_dtype(torch.float64)
                self.net = Loop(12, attention=True, change=40.0)
                env = Practice(5, 8, 4, 2, "cpu", variety=4, fast=1.0)
            finally:
                torch.set_default_dtype(before)
        self.env = env
        world = env.start()
        x = env.observe(world)
        r = env.price
        price = r + 0.25
        h, y = self.net(self.net.start(x, env.u), x, 0 * x, r, r, env.u, env.noise[0], env.elapsed, price)
        self.args = (self.net, env, world, 0, h, x, r, price)
        self.commands = torch.cat((self.net.motor(y)[None], env.commands[:5]))

    def test_action_derivative_matches_reclosed_physics(self):
        import torch

        from lab.continual.loop import effect_learning as el

        for delay in (0.0, 1.0):
            self.env.delay.fill_(delay)
            trace, dx, g = el.action_continuations(*self.args, self.commands)
            for left, right in zip((trace, dx), el.continuations(*self.args, self.commands), strict=True):
                torch.testing.assert_close(left, right, atol=0.0, rtol=0.0)
            self.assertFalse(any(v.requires_grad for v in (trace, dx, g)))
            self.assertFalse(any(p.grad is not None for p in self.net.parameters()))
            self.assertEqual(g.shape, self.commands.shape)
            self.assertGreater(float(g.abs().amax()), 1e-5)
            i, j, d = (int(v) for v in torch.unravel_index(g.abs().argmax(), g.shape))
            u = self.commands.detach()
            du = torch.zeros_like(u)
            du[i, j, d] = 1e-6
            plus, minus = (el.continuations(*self.args, u + sign * du)[0] for sign in (1, -1))
            if delay == 1:
                self.assertTrue(torch.equal(plus[:, 0], minus[:, 0]))
            numeric = (plus - minus).mean(1).squeeze(-1) / 2.0e-6
            value = float(numeric[i, j])
            numeric[i, j] = 0.0
            self.assertFalse(numeric.any())
            self.assertAlmostEqual(value, float(g[i, j, d]), places=7)

    def test_local_motor_gradient_cannot_teach_the_slope_to_inflate(self):
        import torch

        from lab.continual.loop.effect_learning import guidance_loss

        motor = self.commands[0].detach().requires_grad_()
        estimate = self.commands[:3].detach().requires_grad_()
        target = (estimate.detach() + 0.25).requires_grad_()
        reference = guidance_loss(motor, estimate, target, "slope")
        (base,) = torch.autograd.grad(reference, estimate)
        for key, direction in (
            ("own_slope", estimate[0]),
            ("real_slope", target[0]),
            ("crossed_slope", estimate[0].roll(1, dims=0)),
        ):
            value = guidance_loss(motor, estimate, target, key)
            self.assertTrue(torch.equal(value, reference))
            dm, de, dt = torch.autograd.grad(value, (motor, estimate, target), allow_unused=True)
            torch.testing.assert_close(dm, -4 * direction / len(motor))
            torch.testing.assert_close(de, base)
            self.assertIsNone(dt)

    def test_effect_derivative_loss_matches_independent_parameter_difference(self):
        import torch

        from lab.continual.loop.effect_learning import guidance_loss

        net, env, _, _, h, x, r, price = self.args
        u = self.commands[:3].detach().requires_grad_()
        blank = torch.zeros_like(r)

        def estimate():
            def query(command):
                return net(h.detach(), x, 0 * x, r, blank, command, env.noise[0], blank, price)[1][..., 2].mean((1, 2))

            return torch.autograd.grad(torch.vmap(query)(u).sum() / 5, u, create_graph=True)[0]

        def term():
            return guidance_loss(u[0], estimate(), u.detach(), "slope")

        p = net.mix.weight
        (analytic,) = torch.autograd.grad(term(), p)
        self.assertTrue(analytic.isfinite().all())
        row, col = (int(i) for i in torch.unravel_index(analytic.abs().argmax(), analytic.shape))
        self.assertGreater(float(analytic[row, col].abs()), 1.0e-6)
        center = p[row, col].detach().clone()
        delta = 1.0e-5
        diff = []
        for sign in (1, -1):
            with torch.no_grad():
                p[row, col] = center + sign * delta
            diff.append(float(term().detach()))
        self.assertAlmostEqual(float(analytic[row, col]), (diff[0] - diff[1]) / (2 * delta), places=6)


class MatchedVisits(TestCase):
    def test_wrong_clock_and_wrong_parent_are_rejected(self):
        from lab.continual.loop import development, effects

        s = effects.pilots(development.ROOT, ("w3072", "aq3072"), (835000, 835001), ("online", "local_value"))
        self.assertEqual(len(s.metadata()["sources"]), 2)
        for bad in (replace(s, paths=s.paths[::-1]), replace(s, seeds=(5, 5)), replace(s, names=("a", "a"))):
            with self.assertRaises(ValueError):
                bad.metadata()

    def test_distinct_perturbations_match_the_entire_original_history(self):
        from lab.continual.loop import development, direction, effects

        survey = effects.pilots(development.ROOT, ("w3072", "aq3072"), (899120, 899121), ("online", "local_value"))
        readers = survey.readers()
        checks = (0, 3, 7)
        data = direction.collect(readers, 1, starts=survey.seeds, bodies=("polar",), checks=checks, length=10)
        for j, lag in enumerate((0, 40)):
            record = effects.audit(
                readers["w3072"],
                "polar",
                survey.seeds,
                lag,
                readers=tuple(readers.values()),
                checks=checks,
                length=10,
                sensor_test=True,
            )
            np.testing.assert_array_equal(data["trace"][0, j, ..., 0, :], record[4][..., 0, :])
            np.testing.assert_array_equal(data["forecast"][:, 0, j, ..., 0], record[6][..., 0])
            self.assertFalse(np.array_equal(data["trace"][0, j, ..., 1, :], record[4][..., 1, :]))
