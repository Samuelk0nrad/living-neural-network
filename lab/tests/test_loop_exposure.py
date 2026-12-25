"""Equal-step continuations and the separation between forward state and backward credit."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import capacity, exposure, refit


class Exposure(TestCase):
    def test_equal_budgets_fresh_draws_and_shared_parents(self):
        for i in exposure.FITS:
            original = capacity.schedule("expanded", i, "online")
            brief, cut, full = [exposure.schedule(k, i) for k in exposure.TRAIN]
            self.assertEqual(cut, replace(full, clock="chunk64"))
            self.assertEqual(brief, replace(full, batch=80, steps=64))
            self.assertEqual(
                full, replace(original, stream=1210000 + i, updates=1536, lr=0.000175, batch=20, steps=256)
            )
            for cfg in (brief, cut, full):
                self.assertEqual(cfg.batch * cfg.steps * cfg.updates, 7864320)
                self.assertEqual(cfg.steps * cfg.batch // (2 * cfg.local), 640)
                self.assertEqual(cfg.batches(), original.batches())
                self.assertNotEqual(cfg.stream, original.stream)
            self.assertEqual(exposure.study.initial(i), capacity.path("expanded", i, "online"))
            self.assertNotEqual(exposure.study.initial(i), refit.study.initial(i))
            self.assertFalse(set(exposure.study.starts(i)) & set(refit.study.starts(i)))
            for k in ("longer", "expanded"):
                self.assertEqual(exposure.study.path(k, i), refit.study.path(k, i))
                self.assertNotEqual(exposure.study.trial(k, i), refit.study.trial(k, i))
                with self.assertRaises(ValueError):
                    exposure.study.fit(k, i, resume=True)
        for k in (64, 96):
            with self.assertRaises(ValueError):
                replace(exposure.schedule("cut", 1240), steps=k).shapes()
        with self.assertRaises(ValueError):
            exposure.schedule("continuous", 1248)

    def test_paired_contrasts(self):
        scores = {k: np.arange(8) * 0.001 * j for j, k in enumerate(exposure.CASES)}
        data = {k: {"requested": {"blocks": v}} for k, v in scores.items()}
        tests = exposure.comparisons(data)
        self.assertEqual(tuple(tests), ("age", "together", "gradient", "parent", "smaller"))
        np.testing.assert_allclose(tests["gradient"]["blocks"], scores["continuous"] - scores["cut"])
        np.testing.assert_allclose(
            np.add(tests["age"]["blocks"], tests["gradient"]["blocks"]), tests["together"]["blocks"]
        )


@skipUnless(find_spec("torch"), "Training environment required")
class Gradient(TestCase):
    def test_recording_clipping_preserves_weights_and_records_per_update_scale_across_resume(self):
        import torch

        from lab.continual.loop import train

        cfg = replace(exposure.schedule("brief", 1240), width=8, batch=4, layouts="4x2", steps=16, updates=4)
        with TemporaryDirectory() as d:
            root = Path(d)
            a, base = train.fit(cfg, root / "normal", device="cpu", graph=False, report=1)
            args = {"device": "cpu", "graph": False, "report": 2, "resume": True, "record_clipping": True}
            train.fit(cfg, root / "measured", stop=2, **args)
            with self.assertRaisesRegex(ValueError, "reporting changed"):
                train.fit(cfg, root / "measured", **{**args, "record_clipping": False})
            b, rows = train.fit(cfg, root / "measured", **args)
            for x, y in zip(a.parameters(), b.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
            scale = np.minimum(1, 0.5 / (np.array(base)[:, -1] + 1e-6)).reshape(2, 2)
            np.testing.assert_array_equal(np.array(rows)[:, 7], (scale < 1).mean(1))
            np.testing.assert_allclose(np.array(rows)[:, 8], scale.mean(1), atol=1e-7)

    def test_cut_forwards_all_values_but_no_derivatives_across_step_64(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        def run(case):
            torch.manual_seed(73890120)
            cfg = replace(exposure.schedule(case, 1240), width=12, batch=4, layouts="4x2", steps=128, auxiliary=0.0)
            net = Loop(12, change=40, attention=True)
            env = Practice(4, 128, 4, 2, "cpu", variety=4, fast=1.0)
            step = env.step
            events = []
            states = []

            def trace(world, u, t):
                w, r = step(world, u, t)
                events.append((w[0], u, r))
                return w, r

            def record(_net, _inputs, outputs):
                states.append(outputs[0])

            hook = net.register_forward_hook(record)
            with patch.object(env, "step", trace):
                loss, stats, reward, requests = online.trajectory(net, env, cfg)
            hook.remove()
            self.assertEqual(len(events), 128)
            self.assertEqual(len(states), 128)
            later = sum(event[2].sum() for event in events[64:72])
            before = (*events[63], states[62])
            deriv = torch.autograd.grad(later, before, allow_unused=True, retain_graph=True)
            loss.backward()
            grads = torch.cat([p.grad.flatten() for p in net.parameters()])
            return (
                (stats, reward, requests, torch.stack(states).detach(), torch.stack([x[1] for x in events]).detach()),
                deriv,
                grads,
            )

        cut, stopped, local = run("cut")
        full, flow, all_steps = run("continuous")
        for a, b in zip(cut, full, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(all(v is None for v in stopped))
        self.assertTrue(all(v is not None and torch.isfinite(v).all() and v.abs().sum() > 0 for v in flow))
        self.assertFalse(torch.equal(local, all_steps))
        self.assertTrue(torch.isfinite(local).all() and torch.isfinite(all_steps).all())
