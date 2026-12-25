"""Interventions change one available resource or observation at a time."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import (
    compute,
    confidence,
    drive,
    memory,
    policy,
    rhythm,
    streaming,
)


def weights(width=16):
    rng = np.random.default_rng([12, 99])
    return policy.Weights(
        *(
            rng.normal(0, 0.15, s).astype(np.float32)
            for s in ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
        ),
        change=40.0,
        attention=True,
    )


class Evidence(TestCase):
    @skipUnless(find_spec("torch"), "Requires the optional training environment")
    def test_coupled_data_shares_weights_and_draws_without_exposing_coefficients(self):
        import torch

        from lab.continual.loop import train

        for layout in ((8, 2), (24, 4), (38, 4)):
            paired = []
            for variety in (8, 9):
                torch.manual_seed(187)
                env = train.Mechanism(12, 10, *layout, "cpu", variety=variety, fast=1.0)
                world = env.start()
                before = env.observe(world)
                u = env.commands[0].clone().requires_grad_()
                held = env.step(world, u * 0.0, 0)[0]
                after, r = env.step(world, u, 0)
                self.assertEqual(before.shape, (12, layout[0]))
                self.assertTrue(torch.equal(before, env.observe(world)))
                self.assertTrue(torch.equal(after[0][env.delay[:, 0] > 0], held[0][env.delay[:, 0] > 0]))
                r.mean().backward()
                self.assertGreater(float(u.grad.norm()), 0.0)
                paired.append((before, after[0].detach(), env.sign_change, env.commands))
            for i in [0, 2, 3]:
                self.assertTrue(torch.equal(paired[0][i], paired[1][i]))
            self.assertFalse(torch.equal(paired[0][1], paired[1][1]))
        cfg = train.Recipe(
            width=16,
            clock="online",
            variety=8,
            batch=10,
            steps=8,
            layouts="4x2,16x4",
            depth=2,
            fast=1.0,
            replay=1,
            compare=1,
            local=2,
            auxiliary=0.065,
            attention=1,
        )
        self.assertEqual(cfg.batches(), ((4, 2, 4), (16, 4, 8)))
        from dataclasses import replace

        net = train.Loop(16, attention=True)
        for n, m, kind in cfg.batches():
            trial = replace(cfg, sensors=n, motors=m, variety=kind)
            stats = train.BatchStep(net, trial, "cpu", False, False)()
            self.assertTrue(torch.isfinite(stats).all())
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))
        for invalid in ("4x2", "17x2,8x2", "4x2,1x1"):
            with self.assertRaises(ValueError):
                replace(cfg, layouts=invalid).batches()

    def test_request_value_measures_real_time_and_charges_the_whole_followup(self):
        from lab.continual.loop import opportunities

        seeds = [530, 531, 532]
        net = weights()
        checks = (0, 4, 8)
        for delay in (0, 40):
            _, tape = streaming.rollout(net, "arm", seeds, delay, price=0.75, length=9)
            for horizon in (1, 4):
                samples = opportunities.probe(net, "arm", seeds, delay, 0.75, checks=checks, horizon=horizon)
                np.testing.assert_array_equal(samples[..., 1] + 1, tape[list(checks)].T)
                np.testing.assert_allclose(
                    samples[..., 4], samples[..., 2] - 0.015 * samples[..., 3], rtol=0, atol=1e-14
                )
                if delay:
                    np.testing.assert_array_equal(samples[..., 5], 0.0)
                if horizon == 1:
                    np.testing.assert_array_equal(samples[..., 3], 1.0)
                    np.testing.assert_array_equal(samples[..., 2], samples[..., 5])
            # The first full cycle is also recoverable from two complete
            # runs with independently scheduled calls.
            forced = [
                streaming.rollout(net, "arm", seeds, delay, price=0.75, length=1, schedule=np.full((1, len(seeds)), n))[
                    0
                ]
                for n in (1, 2)
            ]
            np.testing.assert_allclose(samples[:, 0, 5], forced[1][:, 0] - forced[0][:, 0])
        samples[..., 0] = 0.5
        np.testing.assert_allclose(opportunities.by_request(samples), [samples[..., 4].mean()] * 2)

    def test_scheduled_cost_and_feedback_ages_are_paired_per_life(self):
        net = weights()
        vals, counts = compute.compare(net, "tracker", range(6), depth=4, price=0.1, length=17)
        np.testing.assert_array_equal(vals[:3, :, 3], np.tile(counts.mean(0), (3, 1)))
        np.testing.assert_array_equal(vals[3:, :, 3], np.tile(np.arange(1, 5)[:, None], (1, 6)))
        for name in ("tracker", "polar"):
            for delay in (0, 40):
                live, schedule = streaming.compare(net, name, range(4), delay, length=21)
                self.assertEqual(live.shape, (8, 4, 8))
                for idx, method in enumerate(streaming.METHODS):
                    expected = {"once": 1, "twice": 2}.get(method, schedule.mean(0))
                    np.testing.assert_allclose(live[idx, :, 5], expected)
                self.assertGreater(np.ptp(live[:3, :, 0]), 0.001)
                self.assertEqual(float(np.abs(live[3, :, 7]).max()), 0.0)

    def test_one_invocation_matches_original_80ms_timing(self):
        net = weights()
        for delay in (0, 40):
            seeds = [30, 39]
            old = drive.group(net, "rover", seeds, delay, price=0.25)
            new, _ = streaming.rollout(net, "rover", seeds, delay, schedule=np.ones((250, 2), int))
            np.testing.assert_allclose(old, new[:, :5], atol=1e-12)

    def test_issuing_and_waiting_preserve_real_motor_history(self):
        c = rhythm.Rhythm(weights(), 2, 1, [3, 9])
        x = np.array([[0.4, 0.7], [0.3, 0.1]])
        first = c.start(x, [0, 0], requests=[True, False])
        h = c.agent.h.copy()
        motor = c.middle(x + 0.1, [0.15, -0.5])
        self.assertAlmostEqual(motor[1, 0], first[1, 0])
        np.testing.assert_array_equal(c.agent.h[1], h[1])
        np.testing.assert_array_equal(c.agent.calls, [2, 1])
        np.testing.assert_array_equal(c.agent.u, motor)
        np.testing.assert_array_equal(c.elapsed, [0.5, 1.0])
        mean, feedback = c.complete(np.array([0.25, 0.25]))
        np.testing.assert_allclose(mean, [0.2, -0.125])
        np.testing.assert_allclose(feedback, [0.25, -0.125])
        np.testing.assert_allclose(c.agent.x, np.stack((x[0] + 0.1, x[1])))

    def test_shuffled_is_a_real_permutation_even_at_one_body(self):
        schedule = np.array([[1], [4], [2], [2], [3]])
        np.testing.assert_array_equal(np.sort(compute.shuffled(schedule, [9]), axis=0), np.sort(schedule, axis=0))
        self.assertEqual(compute.even(schedule).sum(), schedule.sum())
        with self.assertRaises(ValueError):
            compute.visit(weights(), "rover", [2], "even", depth=2, length=5, schedule=schedule)
        with self.assertRaises(ValueError):
            streaming.rollout(weights(), "arm", [5], 20)

    def test_equal_goals_cannot_be_distinguished_without_memory(self):
        w = weights()
        inert = policy.Weights(np.zeros_like(w.mix), w.mix_bias, w.read, w.read_bias)
        sample = memory.cue(inert, 25, count=10, gap=2)
        np.testing.assert_array_equal(sample[:, 3:], np.zeros((10, 3)))
        nonzero = memory.cue(w, 25, count=10, gap=2)
        self.assertGreater(nonzero[:, -1].max(), 0.0)
        with self.assertRaises(ValueError):
            memory.cue(w, 23, gap=0)

    def test_calibration_uses_realized_alternatives_and_ties(self):
        data = np.array([[0.0, 0.15, 0.8, 2, 0.75, 0.2, 0.08, 0.3, 0.2, 0.4]])
        options = np.array([[[0.5, 0.1], [0.3, 0.3], [0.4, 0.4]]])
        measures = confidence.metrics(data, options)
        self.assertAlmostEqual(measures["wins"][0], 0.5)
        self.assertAlmostEqual(measures["brier"][0], (0.2**2 + 0.3**2 + 0.8**2) / 3)
        self.assertAlmostEqual(measures["miss"][0], 0.1)
        self.assertAlmostEqual(measures["picked"][0], -0.2)
        self.assertAlmostEqual(measures["gap"][0], 0.1)
        self.assertEqual(
            confidence.reliability(np.array([0.1, 0.3]), np.array([0.2, 0.7]), [0.2]),
            [(0, 1, 0.1, 0.2), (1, 1, 0.3, 0.7)],
        )

    def test_counterfactual_assessment_preserves_the_original_first_return(self):
        from lab.continual import motion_check

        net = weights()
        trace, alternative = confidence.audit(net, "rover", 7, 0, depth=2, adaptive=True, price=0.1)
        self.assertEqual(alternative.shape, (len(confidence.CHECKS), confidence.ALTERNATIVES, 2))
        body = motion_check.body("rover", 7)
        a = policy.Stream(net, 2, 2, [7])
        u = a.step(body.observation[None], [0.0], adaptive=True, depth=2, price=0.1)
        self.assertEqual(trace[0, 7], body.step(u[0], ticks=4))


@skipUnless(find_spec("torch"), "Needs the optional training environment")
class Training(TestCase):
    def test_a_real_change_in_period_changes_the_physics(self):
        import torch

        from lab.continual.loop.practice import Practice

        def run(fast):
            torch.manual_seed(29)
            env = Practice(128, 12, 4, 2, "cpu", variety=4, fast=fast)
            state = env.start()
            return env, env.step(state, torch.ones_like(env.u), 0)[0][0]

        short, x = run(1.0)
        long, y = run(0.0)
        torch.testing.assert_close(short.x, long.x)
        self.assertTrue((short.since(1) == 0.5).all())
        self.assertLess(float((x - short.x).abs().mean()), 0.7 * float((y - long.x).abs().mean()))

    def test_forks_are_private_and_retain_true_time_and_charge(self):
        import torch

        from lab.continual.loop import learning, train

        env = train.Practice(6, 7, 4, 2, "cpu", variety=2)
        net = train.Loop(8)
        world = env.start()
        initial = [x.clone() for x in world]
        h = net.start(env.observe(world), env.u)
        # With constant command and zero waiting, the only effect of
        # deliberately taking an extra pass is its first cost.
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
        recipe = train.Recipe(depth=2, clock="forked", fork=3, cost=0.125)
        price = torch.linspace(0, 1, 6)[:, None]
        delta = learning.extra_return(
            net, env, recipe, world, 0, h, net.read(h), price * 0, price, torch.rand(7, 1, 6, 1)
        )
        torch.testing.assert_close(delta, -price * 0.125)
        self.assertFalse(delta.requires_grad)
        for saved, untouched in zip(initial, world, strict=True):
            torch.testing.assert_close(saved, untouched)

    def test_live_and_counterfactual_objectives_train_one_checkpoint(self):
        import torch

        from lab.continual.loop import train

        for mode, fast in (("online", 1.0), ("paired", 1.0), ("forked", 0.0), ("learned", 0.5)):
            net = train.Loop(16, attention=True, change=40.0)
            cfg = train.Recipe(
                width=16,
                batch=10,
                steps=12,
                depth=2,
                auxiliary=0.05,
                compare=1,
                attention=1,
                replay=1,
                local=2,
                change=40.0,
                clock=mode,
                fast=fast,
                variety=4,
                bound=4.0,
            )
            step = train.BatchStep(net, cfg, "cpu", False, False)
            metrics = step()
            self.assertTrue(torch.isfinite(metrics).all())
            self.assertTrue(0 < metrics[-1] < 1)
            self.assertTrue((net.read.weight.grad.abs().sum(1) > 0).all())
            self.assertEqual(len(list(net.parameters())), 4)

    def test_paired_timing_compares_the_same_real_window_including_the_pending_command(self):
        import torch

        from lab.continual.loop import online, train

        torch.manual_seed(903)
        cfg = train.Recipe(width=16, clock="paired", steps=8, depth=2, batch=10, fast=1.0, fork=1, cost=0.03, variety=4)
        env = train.Practice(cfg.batch, cfg.steps, 4, 2, "cpu", variety=4, fast=1.0)
        net = train.Loop(16)
        world = env.start()
        price = torch.linspace(0, 1, cfg.batch)[:, None]
        x = env.observe(world)
        r = torch.zeros_like(price)
        h, out = net(net.start(x, env.u), x, x * 0, r, r, env.u, env.noise[0], env.elapsed, price)
        u = net.motor(out)
        mid, early = env.step(world, u, 0)
        rng = torch.zeros((4, cfg.batch, 2))
        observed = online.measured_value(net, env, cfg, 0, h, x, r, u, mid, early, price, rng)
        with torch.no_grad():
            obs = env.observe(mid, 1)
            feedback = env.feedback(early, 1)
            _, deeper = net(h, obs, obs - x, feedback, feedback - r, u, env.noise[0], env.elapsed * 0.5, price)
            update = env.step(mid, net.motor(deeper), 1)[1]
            skip = env.step(mid, u, 1)[1]
            torch.testing.assert_close(observed, (update - skip) * 0.5 - price * cfg.cost)
        self.assertFalse(observed.requires_grad)
        env.delay.fill_(1)
        observed = online.measured_value(net, env, cfg, 0, h, x, r, u, mid, early, price, rng)
        torch.testing.assert_close(observed, -price * cfg.cost)
