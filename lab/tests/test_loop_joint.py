"""What the existing cell can and cannot express in a hypothetical action query."""

from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import config, policy
from lab.tests.test_loop import recurrent


class Communication(TestCase):
    def setUp(self):
        self.base = recurrent(seed=6972, width=33, attention=True, change=40.0)
        rng = np.random.default_rng(701018)
        self.x = rng.uniform(-1, 1, (4, 5)).astype("f")
        self.r = rng.uniform(-1, 1, 4).astype("f")
        self.z = rng.uniform(-1, 1, (4, 3)).astype("f")
        self.trial = rng.uniform(-1, 1, (4, 3)).astype("f")

    def driver(self, mode, order=slice(None)):
        agent = policy.Stream(replace(self.base, query=mode), 5, 3, range(4))
        for i in range(3):
            u = agent.receive(self.x * (i + 1) / 3, self.r, elapsed=0.5, price=0.25, noise=self.z[:, order])
            agent.issue(u)
        return agent

    def test_only_the_shared_second_call_can_express_the_interaction(self):
        for mode in ("single", "prepare", "joint", "local"):
            agent = self.driver(mode)
            samples = []
            for a, b in product((0.7, -0.7), repeat=2):
                u = self.trial.copy()
                u[:, 0], u[:, 1] = a, b
                dx, r, _ = agent.forecast(u)
                samples.append(np.column_stack([r, dx]))
            mixed = abs(samples[0] - samples[1] - samples[2] + samples[3])
            if mode == "joint":
                self.assertGreater(mixed[:, 0].max(), 1e-6)
                self.assertGreater(mixed[:, 1:].max(), 1e-6)
            else:
                self.assertLess(mixed.max(), 4e-7)

    def test_joint_query_commutes_with_motor_order_and_never_issues_commands(self):
        order = [2, 0, 1]
        for mode in ("prepare", "joint", "local"):
            d = self.driver(mode)
            e = self.driver(mode, order)
            before = tuple(v.copy() for v in (d.h, d.out, d.u, d.calls, d.noise, d.proposal))
            original = policy.Weights.advance
            with patch.object(policy.Weights, "advance", autospec=True, side_effect=original) as wrapper:
                answer = d.forecast(self.trial)
                self.assertEqual(wrapper.call_count, 2)
            for x, y in zip(answer, e.forecast(self.trial[:, order]), strict=True):
                np.testing.assert_allclose(x, y, atol=2.0e-6)
            for x, y in zip(before, (d.h, d.out, d.u, d.calls, d.noise, d.proposal), strict=True):
                np.testing.assert_array_equal(x, y)
            always = self.driver("single")
            np.testing.assert_array_equal(always.receive(self.x, self.r), d.receive(self.x, self.r))

    @skipUnless(find_spec("torch"), "Training environment required")
    def test_forecast_clocks_match_before_and_after_export(self):
        import torch

        from lab.continual.loop import effect_learning, train
        from lab.continual.loop.cell import Loop

        net = Loop(33, attention=True, change=40.0)
        with torch.no_grad():
            for p, a in zip(net.parameters(), self.base.arrays, strict=True):
                p.copy_(torch.tensor(a))
        with TemporaryDirectory() as tmp:
            for tag, (mode, _) in config.COUPLING.items():
                filename = Path(tmp) / f"{tag}.npz"
                train.save(filename, net, config.Recipe(width=33, attention=1, change=40.0, clock=tag), 5, [])
                deployed, _ = policy.load(filename)
                self.assertEqual(deployed.query, mode)
                self.assertEqual(deployed.count, self.base.count)
                driver = self.driver(mode)
                driver.net = deployed
                dx, r, error = driver.forecast(self.trial)
                values = [driver.h, driver.x, driver.r[:, None], self.trial, driver.noise, np.full((4, 1), 0.25, "f")]
                y = effect_learning.forecast(net, *map(torch.tensor, values), mode).detach()
                np.testing.assert_allclose(dx, y[..., 1].mean(2).numpy() / 5, atol=2.0e-6)
                np.testing.assert_allclose(r, self.r + y[..., 2].mean((1, 2)).numpy() / 5, atol=2.0e-6)
                np.testing.assert_allclose(
                    error, torch.nn.functional.softplus(y[..., 3].mean((1, 2))).numpy() / 5, atol=2.0e-6
                )
