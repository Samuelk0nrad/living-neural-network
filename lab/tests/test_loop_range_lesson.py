"""Practice with anonymous distances uses the same packets and updates."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional training runtime")
class RangePractice(unittest.TestCase):
    def setUp(self):
        from lab.continual.loop import local_study, pulse

        self.study, self.pulse = local_study, pulse
        torch.manual_seed(281)

    def test_wiring_does_not_change_physics(self):
        make = self.pulse.generate
        shape = self.pulse.Shape
        with self.assertRaises(ValueError):
            shape("ranges", 13, 4)
        torch.manual_seed(46)
        plain = make(shape("rotor", 38, 4), 64, 3, "cpu")
        torch.manual_seed(46)
        sensed = make(shape("ranges", 38, 4), 64, 3, "cpu")
        first, second = plain.start(), sensed.start()
        self.assertTrue(torch.equal(plain.order, sensed.order))
        for t in range(3):
            first, a = plain.step(first, plain.commands[t], t)
            second, b = sensed.step(second, sensed.commands[t], t)
            for x, y in zip((*first, a), (*second, b), strict=True):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
        raw = (sensed.observe(second) / (sensed.sign * sensed.gain)).gather(1, sensed.order.argsort(1))
        self.assertTrue(bool((raw[:, 12:] >= 0).all() and (raw[:, 12:] < 1.00001).all()))
        core = sensed.order < 12
        self.assertTrue(torch.equal(plain.sign[core], sensed.sign[core]))

    def test_paired_perturbation_and_replication(self):
        for shape in ("rotor", "poles", "ranges", "room"):
            spec = self.study.FAMILIES[shape]
            for event in ("motor-steady", "sensor-steady"):
                cfg = self.study.Study(seed=933, event=event, steps=8, batch=6)
                world = self.pulse.replicate(self.study.training_world(cfg, spec, 8, "cpu"), 2)
                state = world.start()
                for step in range(8):
                    state, _ = world.step(state, world.commands[step], step)
                    value = world.observe(state, step + 1)
                    self.assertTrue(torch.equal(value[:3].repeat(4, 1), value))

    def test_factored_training_returns_dense_serving_weights(self):
        cfg = self.study.Study(
            seed=444,
            width=8,
            batch=4,
            steps=4,
            pre=1,
            goals=1,
            shapes=(self.study.FAMILIES["room"],),
            factored=True,
            event="motor-swap",
            lessons=self.study.QUICK,
        )
        with self.assertRaises(TypeError):
            replace(cfg, factored=1)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "packed"
            fitted = self.study.run(cfg, path, report=1)
            loaded, copy = self.study.load(path, "control")
            self.assertEqual(copy, cfg)
            self.assertIs(type(loaded), self.pulse.Packed)
            for a, b in zip(fitted.parameters(), loaded.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
