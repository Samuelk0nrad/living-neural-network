"""Interventions must measure what they say, with equally timed physical feedback."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    assess,
    config,
    future_check,
    lookahead,
    policy,
    streaming,
)
from lab.continual.loop.imagine import Futures


def weights(width=12):
    rng = np.random.default_rng(1286)
    return policy.Weights(
        *(
            rng.normal(0, 0.15, s).astype(np.float32)
            for s in ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
        ),
        change=40.0,
        attention=True,
    )


class PairedProbes(TestCase):
    def test_tied_winners_use_a_mean_and_overlaps_do_not_disagree(self):
        commands = np.tile([[-1.0], [0.5], [1.0]], (4, 1, 1))
        valid = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 0, 1]], bool)
        main = np.tile([1.0, 1.0, 0.0], (4, 1))
        other = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 2.0, 1.0]])
        different, direction = lookahead.winner_contrast(commands, valid, main, other)
        np.testing.assert_array_equal(different, [True, False, False, True])
        np.testing.assert_allclose(direction[:, 0], [-1.25, 0.0, 0.0, -2.0])
        rev = lookahead.winner_contrast(commands[:, ::-1], valid[:, ::-1], main[:, ::-1], other[:, ::-1])
        np.testing.assert_array_equal(rev[0], different)
        np.testing.assert_allclose(rev[1], direction)

    def test_forecast_reference_uses_other_fits_and_permutations_preserve_body_and_time(self):
        rng = np.random.default_rng(20261222)
        records = rng.normal(size=(3, 2, 3, 4, 10))
        records[..., 2] = rng.random(records.shape[:-1])
        options = rng.normal(size=(3, 2, 3, 4, 6, 2))
        stats = assess.metrics(records, options)
        labels = 0.5 + 0.5 * np.sign(records[..., 7, None] - options[..., 1])
        other = labels[1:].mean((0, 2, 3, 4))
        np.testing.assert_allclose(stats["body_brier"][0], ((other[:, None, None, None] - labels[0]) ** 2).mean(-1))
        shifts = np.stack(
            [((np.roll(records[..., 2], i, axis=2)[..., None] - labels) ** 2).mean((2, 4)) for i in range(3)]
        )
        np.testing.assert_allclose((stats["brier"] + stats["shuffle_cost"]).mean(2), shifts.mean(0))

    def test_matched_deep_and_wide_budgets_keep_each_lifes_total(self):
        starts = (9, 147, 285, 1120)
        calls = np.random.default_rng(24).integers(0, 4, (31, 4, 3), dtype=np.int32)
        calls[:, 0] = 0
        calls[:, 1] = 3
        for concentrate in (True, False):
            used = future_check.reallocate(calls, starts, concentrate)
            np.testing.assert_array_equal(calls.sum((0, 2)), used.sum((0, 2)))
            self.assertTrue((used >= 0).all() and (used <= 3).all())
            np.testing.assert_array_equal(
                used[:, 2:3], future_check.reallocate(calls[:, 2:3], starts[2:3], concentrate)
            )
            if concentrate:
                self.assertLessEqual(np.count_nonzero((used > 0) & (used < 3)), 2)
            else:
                self.assertTrue((np.ptp(used, axis=(0, 2)) <= 1).all())

    def test_first_informative_prediction_requires_time_for_a_different_action_to_matter(self):
        net = weights()
        args = net, "rover", [11, 12, 13, 14]
        for delay in (0, 40):
            _, _, details = future_check.visit(*args, delay, 3, 4, measure=True, prefix=True, length=9)
            span = np.ptp(details[..., 1], axis=3)
            first = 1 + int(delay > 0)
            np.testing.assert_array_equal(span[:, :, :first], 0.0)
            self.assertGreater(float(span[:, :, first].max()), 0.0)
        x = np.ones((1, 2))
        plain = Futures(net, 2, 2, [7], 3, prefix=True)
        explored = Futures(net, 2, 2, [7], 3, prefix=True, explore=True)
        np.testing.assert_array_equal(plain.receive(x, [0.0]), explored.receive(x, [0.0]))
        np.testing.assert_allclose(explored.probabilities(), 0.1 + 0.8 * plain.probabilities())

    def test_full_rate_calibration_uses_the_same_trajectory_before_the_feedback(self):
        net = weights()
        for d in (0, 40):
            checks = (0, 1, 7)
            rows, others, calls = assess.audit(net, "polar", [5, 9], d, checks=checks, full=True)
            np.testing.assert_array_equal(calls, 2)
            for i, t in enumerate(checks):
                before = (
                    streaming.rollout(net, "polar", [5, 9], d, schedule=np.full((t, 2), 2), length=t)[0][:, 0] * t
                    if t
                    else 0
                )
                total = streaming.rollout(net, "polar", [5, 9], d, schedule=np.full((t + 1, 2), 2), length=t + 1)[0][
                    :, 0
                ] * (t + 1)
                if i + 1 < len(checks) and checks[i + 1] == t + 1:
                    np.testing.assert_allclose(total - before, 0.5 * (rows[:, i, 7] + rows[:, i + 1, 0]), atol=1e-12)
            if d:
                np.testing.assert_array_equal(others[..., 1], np.repeat(rows[..., 7, None], 6, -1))


@skipUnless(find_spec("torch"), "Uses the optional training environment")
class LearningSignals(TestCase):
    def test_one_opportunity_quote_keeps_the_same_future_prices_and_never_looks_ahead(self):
        import torch

        from lab.continual.loop import online, train

        torch.manual_seed(29)
        net = train.Loop(12, change=40.0, attention=True)
        q = config.Recipe(width=12, steps=8, batch=10, depth=2, fast=1.0, variety=4, clock="changing_price", fork=4)
        q.shapes()
        env = train.Practice(q.batch, q.steps, 4, 2, "cpu", variety=4, fast=1.0)
        quotes = []
        original = online.measured_value

        def capture(*args, **kw):
            fees = []
            handle = net.register_forward_pre_hook(lambda module, packet: fees.append(packet[-1].detach().clone()))
            try:
                gain = original(*args, **kw)
            finally:
                handle.remove()
            quotes.append((kw["quotes"].detach().clone(), args[-2], fees))
            return gain

        with patch.object(online, "measured_value", capture):
            loss, _ = online.live(net, env, q)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        # Both the grant and denial use the current price for the midpoint,
        # followed by three pairs of real calls with identical later prices.
        self.assertEqual(len(quotes), 2)
        tape, first, _ = quotes[0]
        torch.testing.assert_close(first, tape[0])
        torch.testing.assert_close(quotes[1][1], 1.0 - first)
        self.assertGreater(float((first - tape[-1]).abs().mean()), 0.1)
        for observed, p, fees in quotes:
            torch.testing.assert_close(observed, tape)
            expected = torch.cat((p[None], tape[1:].repeat_interleave(2, dim=0)))
            torch.testing.assert_close(torch.stack(fees), expected.repeat(2, 1, 1))

    def test_paired_prices_remeasure_only_the_new_fee_when_the_motor_effect_is_delayed(self):
        import torch

        from lab.continual.loop import online, train

        torch.manual_seed(29)
        net = train.Loop(12, change=40.0, attention=True)
        q = config.Recipe(width=12, steps=4, batch=10, depth=2, fast=1.0, variety=4, clock="price_difference", fork=1)
        env = train.Practice(q.batch, q.steps, 4, 2, "cpu", variety=4, fast=1.0)
        env.delay.fill_(1)
        world = env.start()
        x = env.observe(world)
        r = torch.zeros_like(env.elapsed)
        p = torch.linspace(0.1, 0.9, len(x))[:, None]
        packet = (x, torch.zeros_like(x), r, r, env.u, env.noise[0], env.elapsed, p)
        before = net.start(x, env.u)
        logit = net(before, *packet)[1][..., 4].mean((1, 2))[:, None]
        alt = net(before, *packet[:-1], 1.0 - p)[1][..., 4].mean((1, 2))[:, None]
        rng = torch.rand(2, len(x), 2)
        original = -q.cost * p
        changed = -q.cost * (1.0 - p)
        observed = online.paired_prices(net, env, q, 0, world, before, packet, rng, logit, original)
        expected = 0.5 * (online.gain_loss(logit, original) + online.gain_loss(alt, changed))
        expected += 8 * online.gain_loss(alt - logit, changed - original)
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-8)

    def test_local_replay_trains_requests_without_moving_earlier_motor_commands(self):
        import torch

        from lab.continual.loop import online, train

        torch.manual_seed(197)
        net = train.Loop(12, change=40.0, attention=True)
        base = config.Recipe(
            width=12,
            steps=16,
            batch=10,
            depth=2,
            fast=1.0,
            variety=4,
            replay=1,
            compare=1,
            auxiliary=0.065,
            local=4,
            fork=4,
        )

        def run(mode, regular=True):
            torch.manual_seed(193)
            net.zero_grad()
            cfg = replace(base, clock=mode)
            env = train.Practice(cfg.batch, cfg.steps, 4, 2, "cpu", variety=4, fast=1.0)
            with patch.object(online, "gain_loss", online.gain_loss if regular else lambda z, *a, **kw: z.sum() * 0):
                loss, stats = online.live(net, env, cfg)
            loss.backward()
            return loss.detach(), stats, net.read.weight.grad.detach().clone()

        paired, scores, g = run("paired")
        _, _, ref = run("paired", False)
        self.assertGreater(float((g - ref)[0].norm()), 1e-8)
        for k in ("local_value", "weighted_value", "paired_prices", "price_difference"):
            cost, x, grad = run(k)
            torch.testing.assert_close(x, scores)
            if k == "local_value":
                torch.testing.assert_close(cost, paired)
            torch.testing.assert_close(grad[0], ref[0], rtol=0, atol=1e-8)
            self.assertGreater(float((grad - ref)[4].norm()), 0.0)

    def test_horizon_arms_share_random_draws_and_one_cell(self):
        import torch

        from lab.continual.loop import future, train

        torch.manual_seed(17)
        net = train.Loop(16, attention=True, change=40.0, time_feature=True)
        cfg = config.Recipe(
            width=16,
            clock="horizon",
            depth=3,
            fast=1.0,
            batch=6,
            steps=8,
            attention=1,
            variety=4,
            local=2,
            compare=1,
            replay=1,
            auxiliary=0.025,
            fork=3,
        )
        rows = []
        for clock, depth in (("horizon", 3), ("horizon", 4), ("coverage", 4), ("relative", 4)):
            torch.manual_seed(5)
            net.zero_grad()
            c = replace(cfg, clock=clock, depth=depth)
            c.shapes()
            env = train.Practice(c.batch, c.steps, 4, 2, "cpu", variety=4, fast=1.0)
            loss, stats = future.practice(net, env, c)
            loss.backward()
            rows.append((stats, torch.get_rng_state()))
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))
            self.assertEqual(len(list(net.parameters())), 4)
        for _, state in rows[1:]:
            self.assertTrue(torch.equal(state, rows[0][1]))
        torch.testing.assert_close(rows[-1][0][[0, 1, 2, 4]], rows[-2][0][[0, 1, 2, 4]], rtol=0, atol=0)
        self.assertGreater(rows[-1][0][3], rows[-2][0][3])
        x = torch.tensor([[3.0, 2.0, 1.0], [2.0, -3.0, -4.0]])
        self.assertEqual(float(future.relative_loss(x, x + torch.tensor([[2.0], [-1.0]]))), 0.0)
        self.assertGreater(float(future.relative_loss(x, x.roll(1, 1))), 0.0)
