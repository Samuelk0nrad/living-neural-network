"""Private updates cannot delay the sensor or change a command already sent."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import config, effects, opportunity


@skipUnless(find_spec("torch"), "Training environment required")
class Extra(TestCase):
    def test_clock_variants_inherit_real_packet_weights_and_train_the_extra_column(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch

        from lab.continual.loop import train

        for key in ("marked", "damped"):
            cfg = replace(opportunity.schedule(key), updates=1, steps=8, layouts="4x2", batch=8, width=12)
            with TemporaryDirectory() as folder:
                root = Path(folder)
                initial = root / "initial.npz"
                train.save(initial, self.n, replace(cfg, clock="metered"), 1, [])
                original = train.BatchStep
                before = []

                def capture(net, *args, rehearsal=None, before=before, original=original):
                    self.assertIsNone(rehearsal)
                    before.append(net.mix.weight.detach().clone())
                    return original(net, *args, rehearsal=rehearsal)

                with patch.object(train, "BatchStep", capture):
                    actual, _ = train.fit(cfg, root, device="cpu", graph=False, report=1, initial=initial)
                w = before[0]
                torch.testing.assert_close(w[:, :-1], self.n.mix.weight, atol=0, rtol=0)
                torch.testing.assert_close(w[:12, -1], torch.zeros(12))
                torch.testing.assert_close(w[12:, -1], torch.full((12,), 0.0 if key == "marked" else -2.0))
                self.assertGreater(float((actual.mix.weight.detach()[:, -1] - w[:, -1]).abs().sum()), 1e-6)
                self.assertTrue(opportunity.policy.load(root / "step-1.npz")[0].time_feature)

    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(254)
        self.n = Loop(12, change=40, attention=True)
        self.env = Practice(6, 16, 4, 2, "cpu", variety=4, fast=1.0)

    def test_exact_states_and_conditional_derivative_for_linear_downstream_value(self):
        import torch

        from lab.continual.loop.online import extra

        n = self.n
        x = torch.randn(6, 4)
        price, r = torch.rand(6, 1), torch.randn(6, 1)
        u, noise = torch.rand(6, 2), torch.randn(6, 2)
        h = torch.randn_like(n.start(x, u))
        out = torch.zeros(6, 4, 2, 8, requires_grad=True)
        draw = torch.tensor([0.1, 0.4, 0.7, 0.1, 0.4, 0.7])[:, None]
        cap = torch.tensor([0, 1, 2, 2, 2, 2])[:, None]
        with torch.no_grad():
            n.read.weight[4].zero_()
            n.read.bias[4].zero_()
        z, count = extra(n, h, out, x, r, u, noise, price, draw, cap)
        torch.testing.assert_close(count.flatten(), torch.tensor([0.0, 1.0, 0.0, 2.0, 1.0, 0.0]))
        blank = torch.zeros_like(r)
        args = x, x * 0, r, blank, u, noise, blank, price
        one, q = n(h, *args)
        two, _ = n(one, *args)
        for j, k in enumerate(count):
            torch.testing.assert_close(z[j], (h, one, two)[int(k)][j], rtol=0.0, atol=0.0)
        logits = [out, n.read.bias]
        # Check both decisions' derivatives separately; the state path is held fixed.
        actual = torch.autograd.grad(z.sum() + count.sum(), logits, retain_graph=True)
        p = out[..., 4].mean((1, 2)).sigmoid() * (cap[:, 0] > 0)
        pq = p * q[..., 4].mean((1, 2)).sigmoid() * (cap[:, 0] > 1)
        expected = p * (1 + (one - h).flatten(1).sum(1)) + pq * (1 + (two - one).flatten(1).sum(1))
        ref = torch.autograd.grad(expected.sum(), logits)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_clocks_draws_and_parameters(self):
        import torch

        from lab.continual.loop import online

        n = self.n
        runs = {}
        for key in ("motor_only", *config.SPARE):
            torch.manual_seed(343)
            n.zero_grad()
            cfg = opportunity.schedule(key) if key in config.SPARE else effects.schedule(key)
            cfg.shapes()
            cfg = replace(cfg, steps=16, width=12, batch=6)
            loss, stats = online.live(n, self.env, cfg)
            loss.backward()
            runs[key] = (stats, torch.get_rng_state(), n.read.weight.grad.detach().clone())
            if key in config.SPARE:
                self.assertGreater(float(n.read.weight.grad[4].abs().sum()), 1e-8)
                with self.assertRaises(ValueError):
                    replace(cfg, availability=0.8).shapes()
            torch.testing.assert_close(runs[key][1], runs["motor_only"][1])
        for a, b in (("available", "metered"), ("interrupted", "limited")):
            torch.testing.assert_close(runs[a][0], runs[b][0])
            self.assertGreater(float((runs[a][2][4] - runs[b][2][4]).abs().sum()), 1e-6)

        # When the hardware denies all optional calls, the original training path is unchanged.
        def none(net, h, out, x, r, *args):
            return h, torch.zeros_like(r)

        with patch.object(online, "extra", none):
            torch.manual_seed(343)
            n.zero_grad()
            loss, stats = online.live(n, self.env, cfg)
            loss.backward()
        torch.testing.assert_close(stats[:4], runs["motor_only"][0][:4], rtol=0, atol=0)
        torch.testing.assert_close(n.read.weight.grad, runs["motor_only"][2], rtol=0, atol=0)


class Measurements(TestCase):
    def test_flag_is_redundant_on_the_two_steady_clock_values(self):
        """One affine map can absorb the timing flag after the initial observation."""
        import numpy as np

        from lab.tests.test_loop_allocation import net

        w = net(16)
        rng = np.random.default_rng(76304)
        flag = rng.uniform(-2, 2, 2 * w.width).astype(np.float32)
        marked = replace(w, time_feature=True, mix=np.column_stack([w.mix, flag]))
        mix = w.mix.copy()
        mix[:, 3 * w.width + 6] -= 2 * flag
        folded = replace(w, mix=mix, mix_bias=w.mix_bias + flag)
        inputs = [
            rng.normal(size=s).astype(np.float32)
            for s in ((6, 4, 2, w.width), (6, 4), (6, 4), (6,), (6,), (6, 2), (6, 2))
        ]
        for dt in (0.0, 0.5):
            for a, b in zip(marked.advance(*inputs, dt, 0.25), folded.advance(*inputs, dt, 0.25), strict=True):
                np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)
        # Startup has e=1. The clock flag is zero, whereas 1−2e is −1.
        inputs[0].fill(0)
        self.assertGreater(
            float(abs(marked.advance(*inputs, 1.0, 0.25)[0] - folded.advance(*inputs, 1.0, 0.25)[0]).max()), 0.01
        )

    def test_removing_clock_column_changes_only_private_updates(self):
        import numpy as np

        from lab.tests.test_loop_allocation import net

        w = net(16)
        with self.assertRaises(ValueError):
            opportunity.without_flag(w)
        rng = np.random.default_rng(42)
        a = replace(w, time_feature=True, mix=np.column_stack([w.mix, np.ones(2 * w.width, np.float32)]))
        b = opportunity.without_flag(a)
        self.assertEqual(a.count - w.count, 2 * w.width)
        np.testing.assert_array_equal(a.mix[:, -1], 1)
        np.testing.assert_array_equal(b.mix[:, -1], 0)
        data = [
            rng.normal(size=s).astype(np.float32)
            for s in ((6, 4, 2, w.width), (6, 4), (6, 4), (6,), (6,), (6, 2), (6, 2))
        ]
        for dt in (0.5, 1.0, 0.125):
            for x, y in zip(a.advance(*data, dt, 0.25), b.advance(*data, dt, 0.25), strict=True):
                np.testing.assert_array_equal(x, y)
        self.assertGreater(float(abs(a.advance(*data, 0.0, 0.25)[0] - b.advance(*data, 0.0, 0.25)[0]).max()), 0.01)

    def test_receipt_rejects_changes_to_assignment_and_calls(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np

        from lab.tests.test_loop_allocation import net

        class Jobs:
            map = staticmethod(map)

        w = net(91)
        with (
            TemporaryDirectory() as t,
            patch.object(opportunity, "ROOT", Path(t)),
            patch.object(opportunity, "STARTS", tuple(range(871000, 871006))),
            patch.object(opportunity.between, "CYCLES", 5),
            patch.object(opportunity.archive, "BODIES", ("cartpole",)),
            patch.object(opportunity, "model", return_value=w),
            patch.object(opportunity.archive, "digest", return_value="test"),
        ):
            for k in ("motor_only", "metered"):
                opportunity.collect(Jobs(), k, resume=False, replay=False)
                opportunity.collect(Jobs(), k, resume=False, replay=True)
                rows = opportunity.read(k)
                bad = rows["counts"].copy()
                bad[0, 0, 0, 0, 0] = 7
                with self.assertRaises(ValueError):
                    opportunity.check(k, {**rows, "counts": bad})
                with self.assertRaises(ValueError):
                    opportunity.check(k, {**rows, "source": "mismatched"})
            bad = rows["counts"].copy()
            j = opportunity.MAIN.index("age")
            original = bad[0, 0, j]
            bad[0, 0, j] = np.roll(original, 1, axis=0)
            with self.assertRaisesRegex(ValueError, "assignment"):
                opportunity.check("metered", {**rows, "counts": bad})
