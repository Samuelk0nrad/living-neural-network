"""Extending a generated life must keep the original short trajectory intact."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import practice_length as length


def example():
    return {
        "reward": np.zeros((6, 80, 8)),
        "requests": np.zeros((6, 80, 8)),
        "stabilize": np.ones((6, 80), bool),
        "drifting": np.zeros((6, 80), bool),
        "tape": "a" * 64,
    }


class Length(TestCase):
    def test_bins_weight_ticks_and_requests_by_duration(self):
        for step in (1, 2):
            a = np.arange(500 // step)[:, None, None] * np.ones((1, 80, 1))
            b = length.bins(a, step)
            for name, (first, last) in length.PERIODS.items():
                np.testing.assert_array_equal(length.average(b, name), a[first // step : last // step, :, 0].mean(0))
            with self.assertRaises(ValueError):
                length.bins(a[:-1], step)

    def test_checks_whole_counts_finite_returns_and_world_types(self):
        length.check(example())
        for field, value in (
            ("reward", np.inf),
            ("reward", -1.1),
            ("requests", 0.1251),
            ("requests", -1),
            ("drifting", True),
            ("stabilize", False),
        ):
            data = example()
            data[field].fill(value)
            with self.assertRaises(ValueError):
                length.check(data)
        with self.assertRaises(ValueError):
            length.check({**example(), "tape": "missing"})

    def test_subgroups_weight_training_fits_equally(self):
        a, b = example(), example()
        a["stabilize"][:, 1:] = False
        a["drifting"][:, 1:] = True
        a["reward"][:, 0] = 1
        b["reward"][:] = -1
        r = length.describe([a, b])
        self.assertEqual(r["all"]["worlds"], 960)
        for key in ("stationary", "stabilize"):
            self.assertEqual(r[key]["worlds"], 486)
            self.assertEqual(r[key]["reward"]["full"], 0)
        self.assertAlmostEqual(r["all"]["reward"]["late"], (1 / 80 - 1) / 2)
        report = length.results({k: r for k in length.CASES})
        self.assertIn("0.00–2.56", report)
        self.assertIn("17.92–20.00", report)


@skipUnless(find_spec("torch"), "Training environment required")
class Trajectory(TestCase):
    def test_ordinary_training_and_supplied_tape_have_identical_gradients(self):
        import torch

        from lab.continual.loop import online, practice
        from lab.continual.loop.cell import Loop

        cfg = replace(length.refit.schedule("expanded", 1240), batch=3, steps=16, width=12)
        net = Loop(12, change=40, attention=True)
        env = practice.Practice(3, 16, 4, 2, "cpu", variety=4, fast=1.0)
        torch.manual_seed(9000)
        loss, stats = online.live(net, env, cfg)
        loss.backward()
        grads = [p.grad.clone() for p in net.parameters()]
        net.zero_grad()
        torch.manual_seed(9000)
        price = torch.rand_like(env.elapsed)
        draws = torch.rand((8, 3, 2))
        value, other, reward, requests = online.trajectory(net, env, cfg, price=price, draws=draws)
        value.backward()
        self.assertTrue(torch.equal(loss, value))
        self.assertTrue(torch.equal(stats, other))
        self.assertFalse(reward.requires_grad or requests.requires_grad)
        self.assertEqual(float(reward.mean()), float(stats[0]))
        self.assertEqual(float(requests.mean()), float(stats[-1]))
        for old, p in zip(grads, net.parameters(), strict=True):
            self.assertTrue(torch.equal(old, p.grad))
        with self.assertRaises(ValueError):
            online.trajectory(net, env, cfg, price=price, draws=draws[1:])

    def test_later_randomness_cannot_change_short_lives_or_next_layout(self):
        import torch

        from lab.continual.loop.cell import Loop

        cfg = replace(length.refit.schedule("expanded", 1240), width=8, layouts="4x2,2x2")
        net = Loop(8, change=40, attention=True)
        info = {"initial_seed": 12, "tail_seed": 13, "price": 0.25, "availability": 1.0}
        with torch.inference_mode(), patch.object(length, "BATCH", 4), patch.object(length, "EDGES", (0, 64, 80)):
            a = list(length.simulate(net, cfg, info, extended=False))
            b = list(length.simulate(net, cfg, info, extended=True))
            c = list(length.simulate(net, cfg, {**info, "tail_seed": 14}, extended=True))
        self.assertEqual(len(b), 2)
        for short, first, second in zip(a, b, c, strict=True):
            for ref, x, y in zip(short[:4], first[:4], second[:4], strict=True):
                np.testing.assert_array_equal(ref, x[: len(ref)])
                np.testing.assert_array_equal(ref, y[: len(ref)])
            self.assertNotEqual(first[-1], second[-1])
