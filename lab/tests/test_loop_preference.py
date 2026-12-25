"""Training changes preferences without putting an answer on a sensor wire."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("torch"), "Training requires PyTorch")
class HiddenGoals(TestCase):
    def test_change_frequency_isolates_the_count_from_age_and_body(self):
        import torch

        from lab.continual.loop.practice import Practice

        def make(kind, n=20):
            torch.manual_seed(314)
            return Practice(4096, n, 5, 3, "cpu", variety=kind, fast=1), torch.rand(12)

        single, first = make(14)
        hazard, second = make(15)
        self.assertTrue(torch.equal(first, second))
        a, b = single.utility, hazard.utility
        self.assertTrue(torch.equal(a[0], b[0]))
        active = a[0].abs().sum(1) > 0
        self.assertTrue(0.55 < active.float().mean() < 0.65)
        counts = []
        for series in (a, b):
            changed = (series[1:] != series[:-1]).any(2)
            self.assertFalse(changed[:, ~active].any())
            rate = changed[:, active].float().mean(1)
            self.assertLess(float((rate - 1 / 19).abs().max()), 0.025)
            self.assertTrue(
                torch.equal(
                    series[1:][changed.cumsum(0).eq(1) & changed],
                    a[-1].expand_as(series[1:])[changed.cumsum(0).eq(1) & changed],
                )
            )
            counts.append(changed[:, active].sum(0))
        self.assertTrue(counts[0].eq(1).all())
        self.assertTrue(counts[1].eq(0).any() and counts[1].gt(1).any())
        self.assertLess(abs(float(counts[1].float().mean()) - 1), 0.09)
        s, t = single.start(), hazard.start()
        for i in range(20):
            self.assertTrue(torch.equal(single.observe(s, i), hazard.observe(t, i)))
            s, _ = single.step(s, single.commands[i], i)
            t, _ = hazard.step(t, hazard.commands[i], i)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(s, t, strict=True)))
        self.assertTrue(torch.equal(make(14, 2)[0].utility, make(15, 2)[0].utility))
        with self.assertRaises(ValueError):
            make(14, 1)

    def test_only_reward_changes_at_matched_actions(self):
        import torch

        from lab.continual.loop.practice import Practice

        def create(code):
            torch.manual_seed(131)
            return Practice(64, 20, 5, 3, "cpu", variety=code, fast=1.0), torch.rand(8)

        draws = [create(i) for i in (4, 10, 11, 12, 13)]
        envs = [row[0] for row in draws]
        for _, rnd in draws[2:]:
            self.assertTrue(torch.equal(draws[1][1], rnd))
        self.assertTrue(torch.equal(envs[2].utility[0], envs[3].utility[0]))
        self.assertTrue(torch.equal(envs[2].utility[0], envs[2].utility[-1]))
        self.assertFalse(torch.equal(envs[2].utility[0], envs[3].utility[-1]))
        subset = envs[4].utility.abs().sum((0, 2)) > 0
        self.assertTrue(0 < subset.sum() < (envs[3].utility.abs().sum((0, 2)) > 0).sum())
        self.assertTrue(torch.equal(envs[3].utility[:, subset], envs[4].utility[:, subset]))
        worlds = [e.start() for e in envs]
        changes = []
        for t in range(20):
            command = torch.rand(64, 3) * 2 - 1
            readings = [e.observe(w, t) for e, w in zip(envs, worlds)]
            self.assertTrue(all(torch.equal(readings[0], x) for x in readings))
            worlds, score = zip(*(e.step(w, command, t) for e, w in zip(envs, worlds)))
            self.assertTrue(all(torch.equal(a, b) for w in worlds[1:] for a, b in zip(w, worlds[0])))
            self.assertTrue(torch.equal(score[0], score[1]))
            changes.append(int((score[2] != score[3]).sum()))
        self.assertEqual(changes[:5], [0] * 5)
        self.assertGreater(changes[-1], 20)

    def test_joint_update_uses_no_extra_model_inputs(self):
        import torch

        from lab.continual.loop import cell, config, online, practice

        for variant in config.UTILITY:
            cfg = config.Recipe(
                width=16,
                batch=10,
                steps=12,
                depth=2,
                clock="online",
                fast=1.0,
                local=2,
                compare=1,
                attention=1,
                change=40.0,
                bound=4.0,
                replay=1,
                auxiliary=0.065,
                variety=variant,
                layouts="5x3",
            )
            self.assertEqual(cfg.batches(), ((5, 3, variant),))
            net = cell.Loop(16, attention=True, change=40.0)
            env = practice.Practice(10, 12, 5, 3, "cpu", variety=variant, fast=1.0)
            loss, stats = online.live(net, env, cfg)
            loss.backward()
            self.assertTrue(torch.isfinite(stats).all())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertEqual(net.mix.in_features, 16 * 3 + 8)


class CounterfactualFeedback(TestCase):
    def test_controller_cannot_react_in_advance(self):
        from lab.continual.loop import policy, preference

        rng = np.random.default_rng(433)
        w = 9
        net = policy.Weights(
            *(rng.normal(0, 0.15, s).astype(np.float32) for s in ((2 * w, 3 * w + 8), (2 * w,), (8, w), (8,))),
            change=40.0,
            attention=True,
        )
        a = preference.hidden(net, 5, count=6, half=20)
        self.assertEqual(a.shape, (2, 6, 3))
        np.testing.assert_array_equal(a[0, :, 0], a[1, :, 0])
        self.assertGreater(abs(a[0, :, -1] - a[1, :, -1]).max(), 1e-8)
        np.testing.assert_array_equal(preference.hidden(net, 5, count=6, half=20), a)
        with self.assertRaises(ValueError):
            preference.hidden(net, 5, count=6, half=0)

    def test_inverted_feedback_isolated_from_absolute_recovery(self):
        from lab.continual.loop import policy, preference

        rng = np.random.default_rng(413)
        w = 9
        net = policy.Weights(
            *(rng.normal(0, 0.15, s).astype(np.float32) for s in ((2 * w, 3 * w + 8), (2 * w,), (8, w), (8,))),
            change=40.0,
            attention=True,
        )
        a = preference.reversed_feedback(net, "test", 318001, "slide")
        self.assertEqual(a.shape, (2, 3))
        self.assertEqual(a[0, 0], a[1, 0])
        self.assertNotEqual(a[0, 2], a[1, 2])
        observed = preference.guards.goals(net, "full", 318001, "slide")
        self.assertEqual(a[0, -1], observed[-1])
