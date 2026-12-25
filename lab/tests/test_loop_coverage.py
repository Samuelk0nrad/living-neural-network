"""Protocol tests for varying mechanical experience within one shared controller."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import coverage as c
from lab.continual.loop import duration


class Registration(TestCase):
    def test_followup_changes_only_the_registered_fields(self):
        for i in c.FITS:
            lag = c.schedule("lag", i)
            for k in c.FOLLOWUP:
                self.assertEqual(
                    c.schedule(k, i),
                    replace(
                        lag,
                        updates=4096 if k in c.LONG else 1024,
                        lr=0.0007 if k in ("twin", "swing") else 0.0004,
                    ),
                )
                self.assertEqual(c.setting(k)["preserve"], 0.1 if k in ("preserve", "varied") else 0.0)
                self.assertNotEqual(c.path(k, i).parent, c.path("lag", i).parent)
        streams = [(c.schedule("extended", i).stream * 100000 + j) % 2**32 for i in c.FITS for j in (0, 4095)]
        self.assertTrue(all(b - a >= 4095 for a, b in zip(sorted(streams), sorted(streams)[1:])))

    def test_equal_budgets_and_layouts(self):
        streams = []
        for i in c.FITS:
            old = duration.schedule(c.PARENT, i)
            self.assertEqual(c.path("parent", i), duration.path(c.PARENT, i))
            for k in c.TRAIN:
                cfg = c.schedule(k, i)
                self.assertEqual(cfg.batch * cfg.steps * cfg.updates, 5242880)
                self.assertEqual(cfg.clock, "online")
                self.assertEqual(cfg.width, 128)
                self.assertEqual((cfg.auxiliary, cfg.availability, cfg.variety), (old.auxiliary, 0.8, 12))
                sizes = cfg.batches()
                self.assertEqual(len(sizes), 16)
                self.assertEqual({q for j, q in enumerate(sizes) if j % 8 < 4}, {(8, 2, 12)})
                soft = tuple(q for j, q in enumerate(sizes) if j % 8 >= 4)
                self.assertEqual(soft, old.batches() if k != "focus" else ((8, 2, 12),) * 8)
            streams.extend((cfg.stream * 100000 + j) % 2**32 for j in range(cfg.updates))
        self.assertEqual(len(streams), len(set(streams)))
        with self.assertRaises(ValueError):
            c.path("fresh", 1111)


@skipUnless(find_spec("torch"), "Torch training only")
class RigPractice(TestCase):
    def test_varied_families_switch_only_on_a_new_life(self):
        from lab.continual.loop.mechanisms import Swing, Twin
        from lab.continual.loop.rigs import Rig, Windows

        cfg = replace(c.schedule("varied", 1240), sensors=8, motors=2, batch=2, stream=84312)
        with self.assertRaises(ValueError):
            Windows(None, cfg, c.setting("varied"))
        study = Windows(None, cfg, c.setting("varied"), parent=object())
        for j, kind in enumerate((Rig, Twin, Rig, Swing, Rig)):
            group = [study.draw(8 * j + w)[0] for w in range(4)]
            self.assertTrue(all(type(v) is kind and v is group[0] for v in group))

    def test_retention_uses_the_original_parent_through_a_real_restart(self):
        from lab.continual.loop import train

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = replace(c.schedule("varied", 1240), stream=11931, batch=2, steps=8, updates=32)
            opts = {
                "device": "cpu",
                "graph": False,
                "initial": c.path("parent", 1240),
                "coverage": c.setting("varied"),
                "report": 8,
                "resume": True,
                "record_clipping": True,
            }
            train.fit(cfg, root / "whole", **opts)
            train.fit(cfg, root / "split", stop=16, **opts)
            train.fit(cfg, root / "split", **opts)
            self.assertEqual((root / "whole/step-32.npz").read_bytes(), (root / "split/step-32.npz").read_bytes())
            with np.load(root / "whole/step-32.npz", allow_pickle=False) as file:
                self.assertEqual(set(file), {"mix.weight", "mix.bias", "read.weight", "read.bias", "meta"})

    def test_queued_input_gradient_and_tilt(self):
        import torch

        from lab.continual.loop.rigs import Rig

        env = Rig(5, 16, lag=True)
        env.window()
        env.lag[:, 0] = torch.arange(5)
        env.flip.fill_(1)
        env.balance.zero_()
        env.turn.fill_(40)
        u = torch.tensor([[0.5, -0.5]] * 5, requires_grad=True)
        state = list(env.start())
        for a in state[:4]:
            a.zero_()
        after, _ = env.step(tuple(state), u, 0)
        self.assertGreater(float(after[0][0, 0].detach()), 0)
        self.assertEqual(after[0][-1, 0].item(), 0)
        g = torch.autograd.grad(after[3].sum(), u, retain_graph=True)[0]
        self.assertEqual(g[-1].abs().sum().item(), 0)
        self.assertTrue(torch.all(g[:-1, 0] > g[1:, 0]))
        later, _ = env.step(after, torch.zeros_like(u), 1)
        self.assertGreater(torch.autograd.grad(later[3].sum(), u)[0][-1, 0].item(), 0)

    def test_downtime_and_counterfactual_are_pure(self):
        import torch

        from lab.continual.loop.rigs import Rig

        env = Rig(3, 16, lag=False)
        env.window()
        env.rest.fill_(2)
        state = env.start()
        state[2].fill_(2)
        crash, r = env.step(state, env.u, 0)
        self.assertTrue(torch.all(r == -1))
        self.assertTrue(torch.all(crash[4] == 2))
        env.step(state, env.commands[0], 0)
        again, _ = env.step(state, env.u, 0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(crash, again, strict=True)))
        old = crash
        for t in (1, 2):
            new, r = env.step(old, env.commands[t], t)
            self.assertTrue(torch.all(r == -1))
            self.assertTrue(torch.all(new[4] == 2 - t))
            self.assertTrue(torch.equal(new[-1], env.commands[t]))
            self.assertTrue(torch.equal(new[2], crash[2]) if t == 1 else all(torch.all(a == 0) for a in new[:4]))
            old = new

    def test_matched_noise_wiring_and_ordinary_experience(self):
        import torch

        from lab.continual.loop.rigs import Windows

        cases = c.TRAIN[1:]
        streams = [
            Windows(None, replace(c.schedule(k, 1240), sensors=8, motors=2, batch=10, stream=89101), c.setting(k))
            for k in cases
        ]
        for j in range(4):
            rows = [s.draw(j)[0] for s in streams]
            for key, ref in vars(rows[0]).items():
                if key != "lag" and torch.is_tensor(ref):
                    self.assertTrue(all(torch.equal(ref, getattr(r, key)) for r in rows), key)
            self.assertTrue(torch.equal(rows[-1].lag, rows[-2].lag))
            self.assertTrue(torch.any(rows[-1].lag > 0))
        for j in range(4, 8):
            rows = [s.draw(j)[0] for s in streams[:-1]]
            for key, ref in vars(rows[0]).items():
                if torch.is_tensor(ref):
                    self.assertTrue(all(torch.equal(ref, getattr(r, key)) for r in rows), key)

    def test_only_h_is_cleared(self):
        import torch

        from lab.continual.loop import online, rigs

        data = [torch.full((3, 1), float(j + 1), requires_grad=True) for j in range(13)]
        entry = online.Boundary(tuple(data[:7]), *data[7:])
        self.assertIsNone(rigs.boundary(entry, "fresh"))
        kept = rigs.boundary(entry, "continuous")
        clear = rigs.boundary(entry, "clear")
        for a, b in zip((*kept.world, *kept[2:]), (*clear.world, *clear[2:]), strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertFalse(a.requires_grad or b.requires_grad)
        self.assertTrue(torch.equal(entry.h, kept.h))
        self.assertTrue(torch.all(clear.h == 0))
        self.assertFalse(kept.h.requires_grad)

    def test_resume_on_an_ordinary_boundary_is_exact(self):
        from lab.continual.loop import train

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = replace(c.schedule("lag", 1240), stream=81371, batch=2, steps=8, updates=16)
            opts = {
                "device": "cpu",
                "graph": False,
                "initial": c.path("parent", 1240),
                "coverage": c.setting("lag"),
                "report": 8,
                "resume": True,
                "record_clipping": True,
            }
            train.fit(cfg, root / "single", **opts)
            train.fit(cfg, root / "split", stop=8, **opts)
            train.fit(cfg, root / "split", **opts)
            self.assertEqual((root / "single/step-16.npz").read_bytes(), (root / "split/step-16.npz").read_bytes())
            with self.assertRaises(ValueError):
                train.fit(cfg, root / "bad", stop=6, **opts)
            with self.assertRaises(ValueError):
                c.model("lag", 1240, file=root / "single/step-16.npz")
            with np.load(root / "single/step-16.npz", allow_pickle=False) as file:
                self.assertEqual(set(file), {"mix.weight", "mix.bias", "read.weight", "read.bias", "meta"})


class Benchmarks(TestCase):
    def test_paired_contrasts_keep_delay_and_crash_free_visits_separate(self):
        from lab.continual.loop import archive
        from lab.continual.loop import coverage_eval as evaluation
        from lab.continual.loop import coverage_results as study

        n = len(c.FITS)
        data = {k: np.zeros((n, *shape)) for k, shape in evaluation.shapes().items()}
        a = data["values"]
        b = archive.BODIES.index("raw_drone")
        i = evaluation.CASES.index
        a[:, i("fresh"), b, 1, :, 0] = 0.5
        a[:, i("fresh"), b, 0, ::2, 3] = 2
        a[:, i("lag"), b, 1, :, 0] = 0.25
        a[:, i("lag"), b, 1, :, 3] = 1
        data["zero"][:, b, :, :, 0] = -0.25
        r = study.summarize(data)
        self.assertEqual(r["panels"]["raw_drone"]["lag"]["clear"], [96, 0])
        self.assertEqual(r["panels"]["raw_drone"]["fresh"]["events"], [96, 0])
        self.assertEqual(r["panels"]["raw_drone"]["lag"]["versus_zero"], [0.25, 0.5])
        self.assertEqual(r["panels"]["raw_drone"]["fresh"]["clear"], [48, 96])
        self.assertEqual(r["means"]["lag"]["other"], 0)
        self.assertEqual(r["tests"]["family"]["gain"], 0.25)
        self.assertEqual(r["tests"]["duration"]["gain"], 0.5)
        self.assertEqual(r["tests"]["latency"]["gain"], 0.25)
        self.assertTrue(all(r["tests"][k]["passed"] for k in ("family", "duration", "latency")))
        self.assertFalse(r["tests"]["retention"]["passed"])
        self.assertNotIn("expert", r["panels"]["rover"])
        self.assertNotIn("clear", r["panels"]["arm"]["zero"])
        self.assertNotIn("zero", r["panels"]["tray"])
        self.assertIn("48 / 96", study.results(r))
        with self.assertRaises(ValueError):
            study.summarize(data | {"values": a[:1]})
