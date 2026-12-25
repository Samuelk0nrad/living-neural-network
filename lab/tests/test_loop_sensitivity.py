"""Prediction weights should come from downstream consequences, with no release to acting."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Training environment required")
class SensorSensitivity(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(738200)
        # Double precision for an independent two-sided finite-difference calculation.
        with torch.random.fork_rng(devices=[]):
            before = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                self.net = Loop(14, attention=True, change=40.0)
                self.world = Practice(6, 8, 5, 3, "cpu", variety=4, fast=1.0)
            finally:
                torch.set_default_dtype(before)
        env = self.world
        env.delay.zero_()
        self.start = env.start()
        self.x = env.observe(self.start)
        self.r = env.price
        self.price = env.price + 0.25
        self.h, _ = self.net(
            self.net.start(self.x, env.u),
            self.x,
            0 * self.x,
            self.r,
            self.r,
            env.u,
            env.noise[0],
            env.elapsed,
            self.price,
        )
        self.args = (self.net, env, self.start, 0, self.h, self.x, self.r, self.price, env.commands[:6])

    def test_derivative_matches_perturbing_one_packet_on_one_life(self):
        import torch

        from lab.continual.loop import effect_learning as el

        t, dx, g = el.sensitive_continuations(*self.args)
        for a, b in zip((t, dx), el.continuations(*self.args), strict=True):
            torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
        self.assertFalse(any(z.requires_grad for z in (t, dx, g)))
        self.assertFalse(any(p.grad is not None for p in self.net.parameters()))
        self.assertEqual(g.shape, (6, 6, 5))
        self.assertGreater(float(g.abs().amax()), 1e-5)
        # Reconstruct just this branch without the vectorized simulator.
        j, n, d = (int(i) for i in torch.unravel_index(g.abs().argmax(), g.shape))
        env = self.world

        @torch.no_grad()
        def reclose(e):
            u = env.commands[j]
            prev, r, h = self.x, self.r, self.h
            state, score = env.step(self.start, u, 0)
            trace = [score]
            for at in (1, 2, 3):
                x = env.observe(state, at)
                if at == 1:
                    x[n, d] += e
                observed = env.feedback(score, at)
                h, y = self.net(
                    h, x, x - prev, observed, observed - r, u, env.noise[at - at % 2], 0.5 * env.elapsed, self.price
                )
                u = self.net.motor(y)
                state, score = env.step(state, u, at)
                prev, r = x, observed
                trace.append(score)
            return torch.stack(trace)

        eps = 1.0e-6
        direct = (reclose(eps) - reclose(-eps)) / (2 * eps)
        self.assertFalse(direct[0].any())
        self.assertFalse(direct[:, torch.arange(6) != n].any())
        self.assertAlmostEqual(float(direct.sum()), float(g[j, n, d]), places=7)

    def test_weights_keep_mass_and_have_an_exact_shuffled_control(self):
        import torch

        from lab.continual.loop import effect_learning as el

        g = torch.randn(3, 5, 6, requires_grad=True)
        a, b = [el.importance(g, mode) for mode in ("own", "other")]
        self.assertFalse(a.requires_grad)
        self.assertGreaterEqual(float(a.amin()), 0.5)
        torch.testing.assert_close(a.mean(-1), torch.ones_like(a[..., 0]))
        torch.testing.assert_close(a.sort(1).values, b.sort(1).values, rtol=0.0, atol=0.0)
        self.assertFalse(torch.equal(a, b))
        torch.testing.assert_close(el.importance(g * 0, "own"), torch.ones_like(a))
        self.assertRaises(ValueError, el.importance, g[:, :1], "other")

    def test_constant_motors_remove_sensor_sensitivity(self):
        import torch

        from lab.continual.loop.effect_learning import sensitive_continuations

        with torch.no_grad():
            self.net.read.weight[0].zero_()
            self.net.read.bias[0].zero_()
        _, _, g = sensitive_continuations(*self.args)
        self.assertFalse(g.any())

    def test_equal_error_target_and_absence_of_future_gradient_paths(self):
        import torch

        from lab.continual.loop.learning import prediction

        p = torch.randn(3, 4, 2, 8, requires_grad=True)
        dx = torch.ones(3, 4)
        dr = torch.ones(3, 1)
        ordinary = prediction(p, dx, dr)
        copy = prediction(p, dx, dr, motion_weight=torch.ones_like(dx))
        self.assertTrue(torch.equal(ordinary, copy))
        self.assertRaises(ValueError, prediction, p, dx, dr, motion_weight=torch.ones_like(dx, requires_grad=True))
        self.assertRaises(ValueError, prediction, p, dx, dr, motion_weight=torch.ones(4))


class InterventionClock(TestCase):
    def test_matched_readers_never_steer_the_reference(self):
        import numpy as np

        from lab.continual.loop import cohort, effects, exercises

        net, other = [exercises.model(k, cohort.FOLDER / "development")[0] for k in ("w3072", "aq3072")]
        for delay in (0, 40):
            args = net, "cartpole", [741000, 741001], delay
            options = {"length": 6, "checks": (0, 2, 4)}
            stock = effects.audit(*args, **options)
            extra = effects.audit(*args, **options, readers=(net, other), sensor_test=True)
            for x, y in zip(stock, extra[:5], strict=True):
                np.testing.assert_array_equal(x, y)
            sensor, common, paired = extra[5:]
            np.testing.assert_array_equal(common[0], stock[3])
            np.testing.assert_array_equal(paired[0], sensor[..., [0, 2]])
            self.assertTrue((abs(paired[1] - paired[0]) > 0).any())

    def test_zero_displacement_is_exactly_the_unchanged_control(self):
        from dataclasses import replace

        import numpy as np

        from lab.continual.loop import cohort, effects, exercises

        net = exercises.model("w3072", cohort.FOLDER / "development")[0]
        read, bias = net.read.copy(), net.read_bias.copy()
        read[1], bias[1] = 0.0, 0.0
        net = replace(net, read=read, read_bias=bias)
        for delay in (0, 40):
            *_, sensor = effects.audit(
                net, "arm", [741011, 741012], delay, length=6, checks=(0, 2, 4), sensor_test=True
            )
            np.testing.assert_array_equal(sensor[..., 0], sensor[..., 1])
            np.testing.assert_array_equal(sensor[..., 2], sensor[..., 3])
