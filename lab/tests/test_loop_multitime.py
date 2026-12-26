"""Private timing requests reuse the shared cell without changing the live clock."""

import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("torch"):
    import torch

    from lab.continual.loop import (
        local_compare,
        local_diagnostics,
        local_study,
        pulse,
        screen_archive,
    )
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.factor_training import Factored

    CPU = "cpu"
    SHAPE = pulse.Shape("base", 6, 2)

DURATIONS = (1, 2, 4, 8)


@unittest.skipUnless(find_spec("torch"), "Torch training only")
class TestHeld(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(930039)
        self.batch = 4
        self.steps = 8
        self.env = pulse.generate(SHAPE, self.batch, self.steps + max(DURATIONS) - 1, CPU)
        self.lessons = [
            pulse.Lesson("relative", refresh=0.1, twin=0.5, effect=1, relative=1),
            pulse.Lesson("joint", refresh=0.1, twin=0.5, effect=1, relative=1, couple=True, compress=8),
            pulse.Lesson("detached", refresh=0.1, read_only=True, exchange=True, effect=1),
        ]
        self.models = [Loop(12, attention=True, change=40) for _ in self.lessons]

    def run_once(self, module, method, net, *, code=None, lessons=None, **kw):
        spec = pulse.LessonBatch(lessons or self.lessons, self.batch, CPU)
        torch.random.default_generator.manual_seed(930078)

        def inject(module, args):
            if code is not None and len(args[0]) == 2 * net.groups * self.batch:
                self.assertTrue((args[7] == 0).all())
                return *args[:7], torch.full_like(args[7], code), args[8]

        with net.register_forward_pre_hook(inject):
            loss, stats = getattr(module, method)(net, self.env, spec, steps=self.steps, **kw)
        grad = torch.autograd.grad(loss, tuple(net.parameters()))
        self.assertTrue(all(torch.isfinite(v).all() for v in (loss, stats, *grad)))
        return loss.detach(), stats, *grad

    @staticmethod
    def close(a, b, *, exact=False):
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=0 if exact else 2e-6, rtol=0 if exact else 2e-5)

    def test_one_tick(self):
        net = pulse.Packed(self.models)
        for method in ("pretrain", "control"):
            ref = self.run_once(pulse, method, net)
            self.close(ref, self.run_once(pulse, method, net, held_ticks=(1,)), exact=True)

    def test_losses_and_gradients(self):
        """Reference reruns the original tape, one duration and one group per pass."""
        for method, opt in (("pretrain", "horizon"), ("control", "refresh_horizon")):
            got = self.run_once(pulse, method, pulse.Packed(self.models), held_ticks=DURATIONS)
            self.close(got, self.run_once(pulse, method, Factored(self.models), held_ticks=DURATIONS))
            rows = []
            for model, lesson in zip(self.models, self.lessons, strict=True):
                net = pulse.Packed([model])
                ref = [
                    self.run_once(pulse, method, net, lessons=[lesson], code=-0.25 * math.log2(k), **{opt: k})
                    for k in DURATIONS
                ]
                rows.append([torch.stack(parts).mean(0) for parts in zip(*ref, strict=True)])
            collected = [torch.stack([row[0] for row in rows]).sum()]
            collected.extend(torch.cat(parts) for parts in list(zip(*rows, strict=True))[1:])
            self.close(got, collected)
            if method == "control":
                direct = self.run_once(pulse, method, pulse.Packed(self.models))
                self.assertTrue(torch.equal(direct[1], got[1]))

    def test_private_time_gradients(self):
        # Shared recurrent weights are read for a derivative, never stepped or saved.
        net = pulse.Packed(self.models[:2])
        spec = pulse.LessonBatch(self.lessons[:2], self.batch, CPU)
        x, r = self.env.observe(self.env.start()), torch.zeros_like(self.env.elapsed)
        u = self.env.commands[0]
        inputs = tuple(z.repeat(2, 1) for z in (x, r, self.env.noise[0], r + 0.25))
        state = net.start(inputs[0], u.repeat(2, 1))
        args = net, spec, state, inputs, self.env, self.env.start(), 0, u, -u
        for ticks in ((1,), DURATIONS):
            metrics = pulse._held_terms(*args, ticks, repeats=2)
            (grad,) = torch.autograd.grad(metrics[:, 0].sum(), net.mix_weight)
            col = grad[:, :, 3 * net.width + 6]
            self.assertTrue(torch.isfinite(col).all())
            self.assertTrue(((col.norm(dim=1) > 0) == (ticks != (1,))).all())

    def test_invalid(self):
        net = pulse.Packed(self.models)
        for ticks in ((True,), (1, 1), (2, 1), (1, 9), (0,), (-2,), (1.0,), [1, 2]):
            for method in ("pretrain", "control"):
                with self.assertRaises(ValueError):
                    self.run_once(pulse, method, net, held_ticks=ticks)
        with self.assertRaises(ValueError):
            self.run_once(pulse, "control", net, held_ticks=(1, 2), refresh_horizon=2)
        with self.assertRaises(ValueError):
            self.run_once(pulse, "pretrain", net, held_ticks=(1, 2), horizon=2)
        marked = pulse.Packed([Loop(12, time_feature=True) for _ in self.lessons])
        with self.assertRaises(ValueError):
            self.run_once(pulse, "pretrain", marked, held_ticks=(1, 2))

    def test_timing_survives_training_and_offline_archive(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root / "duration"
        cfg = local_study.Study(
            seed=930101,
            lessons=tuple(self.lessons[:1]),
            shapes=(SHAPE,),
            width=8,
            batch=4,
            steps=4,
            pre=1,
            goals=1,
            tape_extra=7,
            held_ticks=DURATIONS,
        )
        local_study.run(cfg, folder)
        report = local_compare.measure(folder, seed=930102, batch=4, steps=4, history=3, raw=True)
        for t in DURATIONS:
            h = report["control"][f"pulse{t}"]["protocol"]
            self.assertEqual((h["horizon"], h.get("query_ticks", 1)), (t, t))
        rec = local_diagnostics.measure(folder, "displacement", seed=930103, batch=4, batches=1, horizon=8)
        self.assertEqual(rec["results"]["arm"]["protocol"]["query_ticks"], 8)
        path = root / "report.json"
        path.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n")
        packed = root / "report.json.gz"
        screen_archive.write(folder, path, packed, seed=930102, batch=4, steps=4, history=3)
        self.assertEqual(screen_archive.load(packed)["report"], report)
