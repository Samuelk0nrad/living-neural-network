"""What the shared cell knows when a forecast is made, and which movement it describes."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import config, future_check, policy, suffix
from lab.continual.loop.imagine import Futures


def make(width=13):
    rng = np.random.default_rng(1286)
    return policy.Weights(
        *(
            rng.normal(0, 0.15, s).astype(np.float32)
            for s in ((2 * width, 3 * width + 9), (2 * width,), (8, width), (8,))
        ),
        change=40.0,
        attention=True,
        time_feature=True,
    )


class Control(TestCase):
    def test_return_prediction_is_always_from_the_issued_step(self):
        for clock in ("brief", "conditional_return"):
            net, seeds = make(), [5, 7, 9]
            for lag in (0, 40):
                p, y, _, counts = suffix.visit(net, "rover", seeds, lag, checks=(0, 3, 8), length=14, clock=clock)
                _, actual, diagnostic = future_check.visit(
                    net,
                    "rover",
                    seeds,
                    lag,
                    3,
                    4,
                    length=14,
                    measure=True,
                    prefix=True,
                    conditioned=clock in config.CONDITIONED,
                )
                np.testing.assert_array_equal(counts, actual)
                np.testing.assert_array_equal(p, diagnostic[:, :, 1, :, 0])
                np.testing.assert_array_equal(y[..., 0], diagnostic[:, :, 1, :, 1])
                self.assertEqual(np.ptp(y[..., 0], axis=2).max() == 0, lag == 40)
                self.assertGreater(np.ptp(y.mean(-1), axis=2).max(), 0.0)

    def test_no_private_outcome_or_extra_state_enters_the_forecast(self):
        from copy import deepcopy

        a = Futures(make(), 4, 2, [8, 9], 3, prefix=True, conditioned=True)
        a.receive(np.ones((2, 4)), np.ones(2))
        a.issue()
        x = a.h.copy()
        p = a.predict()
        a.issue(-a.u)
        q = a.predict()
        np.testing.assert_array_equal(a.h, x)
        self.assertGreater(abs(p[0] - q[0]).max(), 0.0)
        b = deepcopy(a)
        a.project(np.ones_like(a.active))
        b.project(np.ones_like(b.active), intervention="swap-command")
        np.testing.assert_array_equal(a.h, b.h)
        a.project(np.ones_like(a.active))
        b.project(np.ones_like(b.active), intervention="swap-command")
        self.assertGreater(abs(a.h - b.h).max(), 0.0)
        np.testing.assert_array_equal(a.calls, [5, 5])
        np.testing.assert_array_equal(a.spent, np.full((2, 3), 2))

    def test_short_tapes_do_not_silently_drop_longer_targets(self):
        c = config.Recipe(
            width=16,
            clock="brief",
            depth=4,
            fast=1.0,
            batch=4,
            steps=10,
            attention=1,
            variety=4,
            local=2,
            compare=1,
            replay=1,
            auxiliary=0.025,
            fork=3,
        )
        with self.assertRaises(ValueError):
            c.shapes()


@skipUnless(find_spec("torch"), "Training environment required")
class Training(TestCase):
    def test_conditioned_torch_and_sparse_numpy_share_forecasts_and_updates(self):
        import torch

        from lab.continual.loop import cell, future

        net = make()
        train = cell.Loop(net.width, attention=True, change=40.0, time_feature=True)
        train.load_state_dict({k: torch.tensor(w) for k, w in zip(train.state_dict(), net.arrays, strict=True)})
        a = Futures(net, 4, 2, [9, 8], 3, prefix=True, conditioned=True)
        a.receive(np.arange(8).reshape(2, 4) / 5, np.array([0.25, -0.2]), price=0.25)
        a.issue()
        for j in range(3):
            h, out, x, r, z = [torch.tensor(t) for t in (a.h, a.out, a.positions.reshape(2, -1), a.feedback, a.noise)]
            price = torch.full((2, 1), 0.25)
            command = torch.tensor(a.u) if j == 0 else None
            estimate = future.conditioned_forecast(train, h, out, x, r, z, price, 3, command)
            hh, yy, xx, rr = [
                t.detach().numpy()
                for t in future.advance(train, h, out, x, r, z, price, 3, sent=command, forecast=estimate)
            ]
            xp, rp = a.predict()
            np.testing.assert_allclose(xp.reshape(2, -1), xx, atol=2e-6)
            np.testing.assert_allclose(rp, rr, atol=2e-6)
            mask = np.array([[1, 1, 1], [1, 1, 1]], bool) if j < 2 else np.array([[0, 1, 1], [1, 0, 0]], bool)
            a.project(mask)
            selected = np.repeat(mask, 4, axis=1)
            np.testing.assert_allclose(a.h[selected], hh[selected], atol=2e-6)
            np.testing.assert_allclose(a.out[selected], yy[selected], atol=2e-6)
            np.testing.assert_array_equal(a.h[~selected], h.numpy()[~selected])

    def test_four_arms_draw_identical_worlds_and_change_only_training_on_a_fixed_tape(self):
        import torch

        from lab.continual.loop import future, train

        torch.manual_seed(138)
        net = train.Loop(16, attention=True, change=40.0, time_feature=True)
        cfg = config.Recipe(
            width=16,
            clock="brief",
            depth=4,
            fast=1.0,
            batch=6,
            steps=16,
            attention=1,
            variety=4,
            local=2,
            compare=1,
            replay=1,
            auxiliary=0.025,
            fork=3,
        )
        rows = []
        for clock in config.RETURN_SPANS:
            torch.manual_seed(1128)
            net.zero_grad()
            c = replace(cfg, clock=clock)
            c.shapes()
            env = train.Practice(c.batch, c.steps, 4, 2, "cpu", variety=4, fast=1.0)
            loss, stats = future.practice(net, env, c)
            loss.backward()
            rows.append((stats, torch.get_rng_state()))
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertEqual(sum(p.numel() for p in net.parameters()), 2 * 16 * (3 * 16 + 10) + 17 * 8)
        for _, state in rows[1:]:
            self.assertTrue(torch.equal(state, rows[0][1]))
        for i in [0, 2]:
            torch.testing.assert_close(rows[i][0][[0, 1, 2, 4]], rows[i + 1][0][[0, 1, 2, 4]], rtol=0, atol=0)
            self.assertNotEqual(float(rows[i][0][3]), float(rows[i + 1][0][3]))

    def test_common_continuation_is_exogenous_and_has_no_gradient(self):
        import torch

        from lab.continual.loop import future

        class Tape:
            commands = torch.arange(10, dtype=torch.float32).reshape(-1, 1, 1)

            def step(self, pos, action, t):
                return pos + action, pos + action

        x = torch.tensor([[1.0, 4.0]], requires_grad=True)
        result = future.matched_return(Tape(), x.split(1, 1), x, 2, 3)
        self.assertFalse(result.requires_grad)
        torch.testing.assert_close(result, torch.tensor([[(1 + 4 + 8) / 3, (4 + 7 + 11) / 3]]))
