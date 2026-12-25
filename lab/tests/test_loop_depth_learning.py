"""A sampled real action and body are fixed before crediting a request for computation."""

import itertools
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import config, opportunity


@skipUnless(find_spec("torch"), "Training environment required")
class DepthLearning(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(1259)
        self.net = Loop(12, change=40.0, attention=True)
        self.cfg = replace(opportunity.schedule("metered"), batch=8, width=12, steps=16)
        self.env = Practice(8, 16, 6, 3, "cpu", variety=4, fast=1.0)

    def test_exact_conditional_probabilities_and_subsequent_fees_only(self):
        import torch

        from lab.continual.loop.depth_learning import contribution

        dt = torch.float64
        logits = torch.randn(8, 2, dtype=dt, requires_grad=True)
        G = torch.randn(3, 8, 1, dtype=dt, requires_grad=True)
        fee = torch.rand(8, dtype=dt) * 0.01
        for reassigned in (False, True):

            def expected(theta, reassigned=reassigned):
                a, b = theta.sigmoid().unbind(-1)
                returns = G.detach().squeeze(-1)
                if reassigned:
                    returns = returns[:, [1, 0, 3, 2, 5, 4, 7, 6]]
                zero, one, two = returns
                return -((1 - a) * zero + a * (1 - b) * (one - fee) + a * b * (two - 2 * fee)).mean()

            p, q = logits.sigmoid().unbind(-1)
            probs = torch.stack((p, p * q), -1)
            correction = contribution(probs, G, exchange=reassigned)
            self.assertEqual(float(correction.detach()), 0)
            total = correction + (fee * (p + p * q)).mean()
            grad, dg = torch.autograd.grad(total, (logits, G), allow_unused=True)
            self.assertIsNone(dg)
            self.assertAlmostEqual(
                grad.sum().item(), torch.autograd.grad(expected(logits), logits)[0].sum().item(), places=12
            )
            for j in range(logits.numel()):
                step = torch.zeros_like(logits)
                step.flatten()[j] = 1e-5
                d = (expected(logits.detach() + step) - expected(logits.detach() - step)) / 2e-5
                self.assertAlmostEqual(grad.flatten()[j].item(), d.item(), places=9)

    def test_same_commands_counts_noise_tape_and_real_cost_as_previous_training(self):
        import torch

        from lab.continual.loop import online

        base = self.env.step
        runs = []
        for key in ("metered", *config.DEPTH_CREDIT):
            cfg = replace(self.cfg, clock=key)
            cfg.shapes()
            commands = []

            def trace(world, u, t, *, calls=commands):
                if torch.is_grad_enabled():
                    calls.append(u.detach())
                return base(world, u, t)

            self.net.zero_grad()
            torch.manual_seed(3303)
            with patch.object(self.env, "step", trace):
                value, stats = online.live(self.net, self.env, cfg)
                value.backward()
            gradients = self.net.read.weight.grad[4]
            self.assertTrue(torch.isfinite(gradients).all())
            self.assertEqual(len(commands), cfg.steps)
            runs.append(
                (torch.stack(commands), stats.detach(), value.detach(), torch.get_rng_state(), gradients.clone())
            )
        for a, b in itertools.pairwise(runs):
            torch.testing.assert_close(a[:-1], b[:-1], rtol=0, atol=0)
            self.assertGreater((a[-1] - b[-1]).abs().sum().item(), 1e-7)
        for key in config.DEPTH_CREDIT:
            for settings in [
                {"batch": 5},
                {"steps": 11},
                {"cost": 0},
                {"availability": 0.25},
                {"pretrain": 256},
                {"fast": 0},
            ]:
                with self.assertRaises(ValueError):
                    replace(self.cfg, clock=key, **settings).shapes()

    def test_every_continuation_matches_forcing_a_whole_ordinary_training_rollout(self):
        import torch

        # Use mixed parities, the first opportunity and the last. For the
        # latter there can be no future benefit and only the current fee.
        self.assert_replay(torch.tensor([0, 0, 1, 1, 8, 8, 15, 15]))

    def assert_replay(self, times):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.depth_learning import DepthCredit

        cfg = replace(self.cfg, clock="depth_return")
        saved = {}

        def collect(credit, net, env, price, rng):
            credit.at = times[:, None]
            saved["price"] = price
            saved["sum"], saved["trace"] = credit.outcomes(net, env, price, rng, inspect=True)
            return price.new_zeros(())

        torch.manual_seed(662)
        with patch.object(DepthCredit, "loss", collect):
            online.live(self.net, self.env, cfg)
        original = self.env.step
        extra = online.extra
        for d in range(3):
            calls = []
            frames = []

            def track(world, cmd, t, *, frames=frames):
                world, r = original(world, cmd, t)
                frames.append((cmd, r))
                return world, r

            def force(net, h, out, x, r, u, noise, price, draw, cap, *, d=d, calls=calls):
                t = len(calls)
                p = out[..., 4].mean((1, 2))[:, None].sigmoid()
                choices = (torch.ones_like(draw), p * (1 - 1e-6), torch.zeros_like(draw))
                z, c = extra(
                    net, h, out, x, r, u, noise, price, torch.where(times[:, None] == t, choices[d], draw), cap
                )
                self.assertTrue(torch.all(c[times == t] == d))
                calls.append((c, z))
                return z, c

            torch.manual_seed(662)
            with torch.no_grad(), patch.object(self.env, "step", track), patch.object(online, "extra", force):
                online.live(self.net, self.env, self.cfg)
            ref = torch.zeros_like(saved["price"], dtype=torch.float64)
            for t, rows in enumerate(saved["trace"], 1):
                take = times < t
                for a, b in zip(rows, (*frames[t], *calls[t]), strict=True):
                    torch.testing.assert_close(a[d, take], b[take], rtol=0, atol=0)
                ref[take] += (frames[t][1].double() - self.cfg.cost * saved["price"].double() * calls[t][0])[take]
            torch.testing.assert_close(saved["sum"][d], ref, rtol=0, atol=0)
            self.assertFalse(saved["sum"][d, times == cfg.steps - 1].any())


def verify_cuda():
    """Optional hardware check with one archived Metered file and four off-study layouts."""
    import torch

    from lab.continual.loop import depth_audit, interference, private_timing
    from lab.continual.loop.practice import Practice

    torch.backends.cuda.matmul.allow_tf32 = True
    probe = DepthLearning()
    probe.cfg = private_timing.schedule(1240)
    probe.net = interference.network(private_timing.path(1240)).cuda()
    positions = torch.tensor(depth_audit.POSITIONS, device="cuda").repeat(8)
    with torch.no_grad():
        for j, layout in enumerate(depth_audit.LAYOUTS):
            torch.manual_seed(1120100 + j)
            probe.env = Practice(48, 64, *layout, "cuda", variety=4, fast=1.0)
            probe.assert_replay(positions)
    print("Verified", int((63 - positions).sum() * len(depth_audit.LAYOUTS) * 3), "CUDA packets")


if __name__ == "__main__":
    verify_cuda()
