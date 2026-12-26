"""Synthetic training-world checks. Use verify.py for a pristine 38-wire reference."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import local_study, pulse, screen_archive
    from lab.continual.loop.cold_lesson import ColdLesson

SEED = 5011400


@unittest.skipUnless(TORCH, "Training checks require torch")
class ColdTwelve(unittest.TestCase):
    reference = ColdLesson if TORCH else None

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(SEED)

    def test_paired_world_and_packets(self):
        for i, family in enumerate(("cold", "cold_clutter")):
            for batch in (1, 17):
                with self.subTest(family=family, batch=batch):
                    torch.random.default_generator.manual_seed(SEED + 2 * i + (batch > 1))
                    before = torch.get_rng_state()
                    full = self.reference(batch, 64, 38, 4, "cpu", clutter=bool(i))
                    after = torch.get_rng_state()
                    mask = full.order < 12

                    def survivors(x, mask=mask, batch=batch):
                        return x[mask].reshape(batch, 12)

                    for width in (38, 12):
                        torch.set_rng_state(before)
                        env = pulse.generate(pulse.Shape(family, width, 4), batch, 64, "cpu")
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))
                        self.assertEqual(env.sensors, width)
                        select = survivors if width == 12 else lambda x: x
                        for key, tensor in vars(full).items():
                            if not isinstance(tensor, torch.Tensor):
                                continue
                            if width == 12 and key in ("rays", "phase", "frequency"):
                                continue
                            expected = select(tensor) if key in ("order", "sign", "gain") else tensor
                            self.assertTrue(torch.equal(getattr(env, key), expected), key)
                        # Force block and wall impacts, downtime and relaunch, then free flight.
                        p = full.blocks[:, 0] if i else full.region + 0.1
                        a, b = (p, *full.start()[1:]), (p, *env.start()[1:])
                        for t, u in enumerate(full.commands):
                            wait = 0.2 * full.elapsed if t % 3 == 0 else None
                            a, r = full.step(a, u, t, wait=wait)
                            b, s = env.step(b, u, t, wait=wait)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip((*a, r), (*b, s), strict=True)))
                            self.assertTrue(
                                torch.equal(select(full.observe(a, t + 1)), env.observe(b, t + 1, clean=True))
                            )
                            if t == 0:
                                self.assertTrue((r == -1).all() and (b[4] > 0).all())
                            if t == 25:
                                self.assertTrue(env.packet_active(b).all())
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_gradients_and_subset_replication_without_ranges(self):
        for i in (0, 1):

            def response(cls, width, i=i):
                torch.random.default_generator.manual_seed(SEED + 4 + i)
                env = cls(9, 6, width, 4, "cpu", clutter=bool(i))
                env = pulse.replicate(env, 2, lives=slice(1, None, 2))
                commands = env.commands.requires_grad_()
                state = env.start()
                for t, u in enumerate(commands):
                    state, reward = env.step(state, u, t)
                wires = env.observe(state)
                x = wires[env.order < 12].reshape(8, 12) if width == 38 else wires
                self.assertEqual(x.shape, (8, 12))
                self.assertTrue(torch.equal(*x.chunk(2)))
                (gradient,) = torch.autograd.grad(x.sum() + reward.sum(), commands)
                self.assertTrue(torch.isfinite(gradient).all() and gradient.any())
                return gradient

            expected = response(self.reference, 38)
            with patch.object(ColdLesson, "_ranges", side_effect=AssertionError("unexpected ray computation")):
                self.assertTrue(torch.equal(expected, response(ColdLesson, 12)))

    def test_paired_training_events(self):
        torch.random.default_generator.manual_seed(SEED + 7)
        shape = local_study.FAMILIES["cold_clutter12"]
        for event in ("sensor-swap", "sensor-reverse", "motor-strength"):
            cfg = local_study.Study(SEED + 7, shapes=(shape,), event=event, batch=8, steps=8)
            env = local_study.training_world(cfg, shape, cfg.steps, "cpu")
            state = env.start()
            x = env.observe(state)
            self.assertEqual(x.shape, (8, 12))
            self.assertTrue(torch.equal(*x.chunk(2)))
            for t, u in enumerate(env.commands):
                state, _ = env.step(state, u, t)
            self.assertFalse(torch.equal(*env.observe(state, cfg.steps).chunk(2)))

    def test_shapes_and_training_archive(self):
        shapes = []
        for family in ("cold", "cold_clutter"):
            self.assertEqual(local_study.FAMILIES[family], pulse.Shape(family, 38, 4))
            shape = local_study.FAMILIES[family + "12"]
            self.assertEqual(shape, pulse.Shape(family, 12, 4))
            shapes.append(shape)
            for s, m in ((11, 4), (13, 4), (37, 4), (39, 4), (12, 5), (38, 3)):
                with self.assertRaises(ValueError):
                    pulse.Shape(family, s, m)
                with self.assertRaises(ValueError):
                    ColdLesson(1, 4, s, m, "cpu")
        with self.assertRaises(ValueError):
            ColdLesson(1, 4, 12, 4, "cpu", fast=0.5)
        cfg = local_study.Study(
            SEED + 6,
            shapes=tuple(shapes),
            goal_shapes=tuple(reversed(shapes)),
            lessons=(pulse.LESSONS[1], pulse.Lesson("probe", refresh=0.1, packet=0.1)),
            batch=4,
            steps=6,
            width=8,
            pre=2,
            goals=2,
            attention=2,
            factored=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "study"
            with patch.object(ColdLesson, "_ranges", side_effect=AssertionError("unexpected ray computation")):
                net = local_study.run(cfg, run, report=2)
            loaded, saved = local_study.load(run, "control")
            self.assertEqual(saved, cfg)
            torch.testing.assert_close(net.state_dict(), loaded.state_dict(), atol=0, rtol=0)
            manifest = json.loads((run / "manifest.json").read_text())
            screen_archive._endpoints(run, manifest, *screen_archive._study(manifest))
            for stage in ("shapes", "goal_shapes"):
                shape = manifest["study"][stage][0]
                for shape["sensors"], shape["motors"] in ((38, 4), (13, 4), (12, 5), (37, 4)):
                    if shape["sensors"] == 38:
                        screen_archive._study(manifest)
                    else:
                        with self.assertRaisesRegex(ValueError, "cold launch shape"):
                            screen_archive._study(manifest)
                shape.update(sensors=12, motors=4)
