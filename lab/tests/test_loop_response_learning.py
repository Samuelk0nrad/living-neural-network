"""Matched physical worlds and anonymous feedback, unchanged optimization and inference."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import response_learning as study


class ResponseCheck(TestCase):
    def test_full_schedule_and_references(self):
        for j, i in enumerate(study.cohort.FITS):
            self.assertEqual(study.init(i), 201260 + j)
            self.assertEqual(study.starts(i)[0], 870000 + j * 8)
            baseline = study.utility.schedule("mixed", study.init(i))
            for k, t in study.MESSAGES.items():
                cfg = study.schedule(k, i)
                self.assertEqual(cfg, replace(baseline, variety=t))
                cfg.shapes()
                for bad in ({"steps": 8}, {"clock": "fixed"}, {"pretrain": 2}):
                    with self.assertRaises(ValueError):
                        replace(cfg, **bad).shapes()

    def test_archive_checks_prefix_and_motor_calls(self):
        with patch.object(study.archive, "digest", return_value="fixture"):
            args = "mixed", 1240
            rows = study.identity(*args)
            x = np.zeros((len(study.archive.BODIES), 2, 8, len(study.streaming.FIELDS)))
            x[..., 5] = 2
            r = np.zeros((8, 4, 2, 3))
            rows.update(native=x, goals=r)
            study.check(*args, rows)
            for a, index in ((r, (0, 0, 1, 0)), (x, (0, 0, 0, 5))):
                saved = a[index]
                a[index] = 0.1
                with self.assertRaises(ValueError):
                    study.check(*args, rows)
                a[index] = saved
            with self.assertRaises(ValueError):
                study.check("sparse", 1240, rows)

    def test_measures_post_switch_feedback_on_matching_starts(self):
        v = np.zeros((12, 11, 2, 8, 8))
        r = np.zeros((12, 8, 4, 2, 3))
        v[:, :7, ..., 0] = 0.4
        v[:, 7:, ..., 0] = -0.3
        r[..., 0, 2] = 0.44
        r[..., 1, 2] = -0.3
        s = study.summarize(v, r)
        for k, expected in (("after", 0.44), ("use", 0.74), ("main", 0.4), ("transfer", -0.3)):
            np.testing.assert_allclose(s[k], expected)


@skipUnless(find_spec("torch"), "Training environment required")
class FeedbackExamples(TestCase):
    @staticmethod
    def draw(variant):
        import torch

        from lab.continual.loop.practice import Practice

        torch.manual_seed(7234)
        return Practice(64, 80, 5, 3, "cpu", variety=variant, fast=1.0)

    def test_same_physics_and_random_stream_across_messages(self):
        import torch

        baseline = self.draw(13)
        expected = torch.get_rng_state()
        for code in study.MESSAGES.values():
            changed = self.draw(code)
            torch.testing.assert_close(torch.get_rng_state(), expected)
            for name in ("utility", "noise", "commands", "x", "goal", "occlusion", "switched"):
                torch.testing.assert_close(getattr(changed, name), getattr(baseline, name), atol=0, rtol=0)
            for t in (0, 7, 30, 51, 78):
                u = baseline.commands[t]
                a, ra = baseline.step(baseline.start(), u, t)
                b, rb = changed.step(changed.start(), u, t)
                torch.testing.assert_close(ra, rb, atol=0, rtol=0)
                torch.testing.assert_close(baseline.observe(a, t + 1), changed.observe(b, t + 1), atol=0, rtol=0)
                self.assertFalse(torch.equal(baseline.feedback(ra, t + 1), changed.feedback(rb, t + 1)))

    def test_monotonicity_mask_and_factorization(self):
        import torch

        affine, sparse, varied = (self.draw(k) for k in (16, 17, 18))
        self.assertTrue(torch.equal(affine.origin, varied.origin))
        self.assertTrue(torch.equal(sparse.sparse, varied.sparse))
        for e in (affine, sparse, varied):
            last = -torch.ones_like(e.origin)
            for value in (-1.0, -0.3, 0.0, 0.3, 1.0):
                out = e.feedback(torch.full_like(e.origin, value), 3)
                self.assertTrue((abs(out) <= 1.00001).all())
                self.assertTrue((out >= last).all())
                self.assertTrue((out[e.hidden(3)] == 0).all())
                last = out
        x = torch.linspace(-1.0, 1.0, 64)[:, None]
        torch.testing.assert_close(affine.feedback(sparse.feedback(x, 3), 3), varied.feedback(x, 3))
        self.assertTrue(bool((varied.sparse & (varied.origin != 0)).any()))

    def test_unused_draws_and_gradient_of_every_treatment(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.cell import Loop

        for key, code in study.MESSAGES.items():
            w = self.draw(code)
            cfg = replace(study.schedule(key, 1241), width=10, steps=16)
            net = Loop(10, attention=True, change=40.0)

            with patch.object(online, "supervise", wraps=online.supervise) as query:
                loss, stats = online.live(net, w, cfg)
            seen = [call.args[3] for call in query.call_args_list]
            self.assertEqual(seen, [0, 8])
            self.assertTrue(set(seen).isdisjoint(range(1, 10, 2)))
            self.assertTrue(torch.isfinite(stats).all())
            loss.backward()
            for v in net.parameters():
                self.assertTrue(torch.isfinite(v.grad).all())
                self.assertGreater(float(v.grad.abs().max()), 0)
