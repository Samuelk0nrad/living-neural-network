"""Future observations can label an earlier decision but cannot change that decision."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import config


@skipUnless(find_spec("torch"), "Training environment required")
class EffectTraining(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(1249)
        self.net = Loop(12, change=40.0, attention=True)
        self.env = Practice(5, 16, 4, 2, "cpu", variety=4, fast=1.0)
        self.cfg = config.Recipe(
            width=12,
            batch=5,
            steps=16,
            clock="effect",
            variety=4,
            depth=2,
            fast=1.0,
            auxiliary=0.065,
            local=4,
            replay=1,
            availability=1.0,
            compare=1,
            cost=0.0,
        )

    def test_return_centering_is_independent_of_the_three_queries(self):
        import torch

        from lab.continual.loop.effect_learning import targets

        data = torch.arange(6.0)[:, None, None, None].expand(6, 4, 2, 1).clone()
        data[1, 0] = 0.0
        r = torch.ones((2, 1))
        x, p = targets(data, r, 1, True)
        y, q = targets(data, r, 1, False)
        torch.testing.assert_close(x, y - 3.0)
        torch.testing.assert_close(p, q)
        torch.testing.assert_close(p, 0.1 * r)
        data[2, 0] = 123.0
        after, _ = targets(data, r, 1, True)
        torch.testing.assert_close(after[:2], x[:2])
        _, long = targets(data, r, 4, True)
        torch.testing.assert_close(long, r * 0)

    def test_continuations_respect_the_issued_motor_and_reclose_with_real_packets(self):
        import torch

        from lab.continual.loop.effect_learning import continuations

        env, net = self.env, self.net
        w = env.start()
        x = env.observe(w)
        r = env.price
        price = r + 0.25
        env.delay.fill_(0.5)
        h, y = net(net.start(x, env.u), x, x * 0, r, r, env.u, env.noise[0], env.elapsed, price)
        choices = torch.cat((net.motor(y)[None], env.commands[:5]))
        scores, dx = continuations(net, env, w, 0, h, x, r, price, choices)
        self.assertFalse(scores.requires_grad)
        self.assertFalse(dx.requires_grad)
        torch.testing.assert_close(scores[:, 0], scores[:1, 0].expand_as(scores[:, 0]))
        self.assertGreater(float(scores[:, 1:].std(0).max()), 0.0)
        with torch.no_grad():
            for j, u in enumerate(choices):
                before, z, prev, last = w, h, x, r
                reward = None
                for t in range(4):
                    if t:
                        obs = env.observe(before, t)
                        feedback = env.feedback(reward, t)
                        z, o = net(
                            z,
                            obs,
                            obs - prev,
                            feedback,
                            feedback - last,
                            u,
                            env.noise[2 * (t // 2)],
                            env.elapsed * 0.5,
                            price,
                        )
                        u = net.motor(o)
                        prev, last = obs, feedback
                    before, reward = env.step(before, u, t)
                    torch.testing.assert_close(scores[j, t], reward)
                    if t == 0:
                        torch.testing.assert_close(dx[j], env.observe(before, 1) - x)

    def test_objectives_share_forward_actions_draws_and_clock(self):
        import torch

        from lab.continual.loop.online import live

        states = []
        for clock in config.INTERVENTIONS:
            cfg = replace(self.cfg, clock=clock)
            cfg.shapes()
            self.net.zero_grad()
            torch.manual_seed(5)
            loss, stats = live(self.net, self.env, cfg)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))
            self.assertEqual(float(stats[-1]), 1.0)
            self.assertGreater(float(self.net.read.weight.grad[6].abs().sum()), 0.0)
            states.append((stats[:3], torch.get_rng_state(), self.net.mix.weight.grad.clone()))
        for result, draws, grad in states[1:]:
            torch.testing.assert_close(result, states[0][0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(draws, states[0][1])
            self.assertFalse(torch.equal(grad, states[0][2]))
        for overrides in ({"steps": 18}, {"availability": 0.8}, {"local": 0}, {"pretrain": 1024}, {"cost": 0.02}):
            with self.assertRaises(ValueError):
                replace(self.cfg, **overrides).shapes()

    def test_return_only_practice_has_the_same_draws_and_no_forecast_gradient(self):
        from unittest.mock import patch

        import torch

        from lab.continual.loop import effects, online

        for stage in ("later_effect", "motor_only"):
            effects.schedule(stage).shapes()
        with self.assertRaises(ValueError):
            replace(self.cfg, clock="motor_only").shapes()
        cfg = replace(self.cfg, clock="motor_only", auxiliary=0.0)
        cfg.shapes()
        torch.manual_seed(211)
        _, reference = online.live(self.net, self.env, replace(self.cfg, clock="later_effect"))
        draws = torch.get_rng_state()
        torch.manual_seed(211)
        with patch("lab.continual.loop.effect_learning.supervise_effect", side_effect=AssertionError):
            loss, stats = online.live(self.net, self.env, cfg)
        self.assertTrue(torch.equal(draws, torch.get_rng_state()))
        torch.testing.assert_close(stats[:3], reference[:3], rtol=0, atol=0)
        self.assertEqual(float(stats[3]), 0.0)
        self.assertEqual(float(stats[4]), 1.0)
        torch.testing.assert_close(loss.detach(), -stats[0], rtol=0, atol=0)
        loss.backward()
        read = self.net.read.weight.grad
        self.assertEqual(float(read[1:7].abs().sum()), 0.0)
        self.assertGreater(float(read[0].abs().sum()), 0.0)
        self.assertGreater(float(self.net.mix.weight.grad.abs().sum()), 0.0)


class EffectVisits(TestCase):
    def test_following_a_forecast_can_waste_a_good_first_decision(self):
        from lab.continual.loop.effects import choice

        truth = np.array([[0.7, 0.6, 0.4], [0.2, 0.5, 0.9]])
        reader = np.array([[1.0, 2.0, 2.0], [1.0, 2.0, 0.0]])
        values = choice(reader, truth)
        self.assertAlmostEqual(values["gain"], (0.5 - 0.7 + 0.5 - 0.2) / 2)
        self.assertAlmostEqual(values["possible"], 0.35)
        self.assertAlmostEqual(values["possible"], values["gain"] + values["missed"])
        self.assertEqual(values["wins"], 0.5)
        self.assertEqual(values["losses"], 0.5)
        self.assertEqual(values["kept"], 0)
        self.assertEqual(values["predicted_gain"], 1.0)
        self.assertAlmostEqual(choice(reader + 21, truth)["gain"], values["gain"])
        self.assertAlmostEqual(choice(truth, truth)["missed"], 0.0)
        self.assertAlmostEqual(choice(reader * 0, truth)["over_uniform"], 0.0)
        self.assertAlmostEqual(choice(reader, truth * 0)["gain"], 0.0)
        with self.assertRaises(ValueError):
            choice(reader, truth[:1])

    def test_challenger_accounting_handles_both_ties_and_losses(self):
        from lab.continual.loop.effects import choice

        # A tie with the sent command, an expensive error, then two equal
        # forecasts of unequal alternatives while the direct action stays.
        score = np.array([[0, 4, 2], [1, -2, 1], [1, 2, 4]], float)
        estimate = np.array([[1, 1, 0], [1, 2, 0], [2, 1, 1]], float)
        result = choice(estimate, score)
        self.assertAlmostEqual(result["overlooked"], 1 / 3)
        self.assertAlmostEqual(result["declined"], 4 / 3)
        self.assertAlmostEqual(result["harm"], 1.0)
        self.assertAlmostEqual(result["accepted"], 2 / 3)
        self.assertAlmostEqual(result["accepted"] - result["harm"], result["gain"])
        self.assertAlmostEqual(result["overlooked"] + result["declined"] + result["harm"], result["missed"])
        challenger = result["challengers"]
        self.assertAlmostEqual(challenger["weighted"], 2 / 13)
        self.assertAlmostEqual(challenger["keep"], 3 / 13)
        self.assertAlmostEqual(challenger["upside"], 2 / 10)
        self.assertEqual(challenger["downside"], 0)
        self.assertAlmostEqual(challenger["single_gain"], -1 / 6)
        self.assertAlmostEqual(challenger["single_possible"], 10 / 6)
        neutral = choice(estimate * 0, score)["challengers"]
        self.assertEqual(neutral["weighted"], 0.5)
        self.assertIsNone(choice(estimate, score * 0)["challengers"]["weighted"])
        self.assertIsNone(choice(estimate, np.array([[1, 1, 2]] * 3))["challengers"]["downside"])
        self.assertIsNone(choice(estimate, np.array([[1, 1, 0]] * 3))["challengers"]["upside"])

    def test_accuracy_above_keeping_the_sent_action_measures_one_switch(self):
        from lab.continual.loop.effects import choice

        rng = np.random.default_rng(411)
        truth = rng.standard_normal((3, 5, 6, 8))
        predicted = rng.integers(-2, 3, truth.shape)
        result = choice(predicted, truth)
        test = result["challengers"]
        weight = np.mean(abs(truth[..., 1:] - truth[..., :1]))
        self.assertAlmostEqual(test["single_gain"], (test["weighted"] - test["keep"]) * weight)
        self.assertAlmostEqual(result["overlooked"] + result["declined"] + result["harm"], result["missed"])

    def test_self_intervention_does_not_change_the_physical_tape(self):
        from lab.continual.loop import effects, streaming
        from lab.tests.test_loop_ablation import weights

        net = weights()
        for d in (0, 40):
            seeds = [511, 523]
            c, f, b, q, a = effects.audit(net, "cartpole", seeds, d, length=6, checks=(0, 2, 4))
            actual, _ = streaming.rollout(net, "cartpole", seeds, d, length=6, schedule=np.full((6, len(seeds)), 2))
            np.testing.assert_allclose(c, actual[:, 0], atol=1.0e-12, rtol=0.0)
            np.testing.assert_array_equal(f, actual[:, 3])
            self.assertEqual(a.shape, (*q.shape, 4))
            if d:
                row = effects.metrics(b[None], q[None], a[None, ..., 0])
                self.assertEqual(row["ties"], 1.0)
                self.assertIsNone(row["ordering"]["accuracy"])
                self.assertEqual(row["win"], 0.5)
            self.assertGreater(float(a[..., 1:].std(2).max()), 0.0)

    def test_order_and_calibration_have_distinct_reference_populations(self):
        from lab.continual.loop.effects import metrics

        scores = np.array([[[[0.25, 0.1, 0.2]], [[0.05, 0.1, 0.2]]]])
        b = np.array([[[[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]])
        own = metrics(b, scores, scores)
        self.assertEqual(own["brier"], 0.0)
        self.assertEqual(own["body_brier"], 1.0)
        self.assertEqual(own["shuffle"], 0.5)
        self.assertEqual(own["ordering"]["accuracy"], 1.0)
        flat = metrics(b, 0 * scores, scores)
        self.assertEqual(flat["ordering"]["accuracy"], 0.5)
        wrong = metrics(b, -scores, scores)
        self.assertEqual(wrong["alternatives"]["accuracy"], 0.0)
        self.assertEqual(wrong["ordering"]["count"], 6)
        self.assertEqual(wrong["brier"], 0.0)

    def test_matched_histories_are_read_only_and_preserve_the_real_queue(self):
        from lab.continual.loop import effects
        from lab.tests.test_loop_ablation import weights

        a, b = weights(8), weights(11)
        params = {"length": 7, "checks": (0, 1, 3, 5)}
        original = effects.audit(a, "rover", [127, 188], 40, **params)
        *actual, common = effects.audit(a, "rover", [127, 188], 40, readers=(b, a), **params)
        for x, y in zip(actual, original, strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(common[1], original[3])
        self.assertFalse(np.array_equal(common[0], common[1]))

    def test_near_ties_and_gap_weighting_are_separate_from_primary_order(self):
        from lab.continual.loop.effects import metrics

        truth = np.array([[[[0.0, 0.000001, 1.0]], [[0.0, 0.000001, 1.0]]]])
        forecast = truth[..., [1, 0, 2]]
        row = metrics(np.zeros_like(truth), forecast, truth)["ordering"]
        self.assertEqual(row["small"], 2)
        self.assertEqual(row["accuracy"], 2 / 3)
        self.assertAlmostEqual(row["weighted"], 1 - 5.0e-7)
