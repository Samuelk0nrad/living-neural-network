"""Small deterministic tests of the real controller without any simulator."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from lab.api import Port
from lab.brains.echo import Echo, Motion, Noise
from lab.brains.steady import Steady


def motion(nz=2, nu=1, **kw):
    model = Motion(.02, **Echo(**kw).motion_options)
    model.connect(np.ones(nz, bool), np.ones(nu, bool))
    return model


class CheckEcho(unittest.TestCase):
    def test_alignment(self):
        # The first row sees z[0] and u[-1]. Only u[0:stride] belongs
        # in the command average used to predict z[stride].
        model = motion()
        with patch.object(model.fwd, "update", wraps=model.fwd.update) as fit:
            for t in range(6):
                model.update(np.array([t, 10.]), np.array([t - 1.]), .01 * t)
            self.assertEqual(fit.call_count, 1)
            f, y, cols, outs = fit.call_args.args
            assert_array_equal(f[:4], [1., 0., 10., 2.])
            assert_array_equal(f[4:10], [0., 10.] * 3)
            self.assertEqual(f[10], -1.)
            self.assertAlmostEqual(f[11], -.2)
            assert_array_equal(y, [5., 0.])
            assert_array_equal(cols, np.arange(len(f)))
            assert_array_equal(outs, [0, 1])

    def test_plan_copies(self):
        rng = np.random.default_rng(42)
        for interp in (False, True):
            model = motion(interpolate=interp)
            for _ in range(30):
                model.update(rng.normal(size=2), rng.normal(size=1), rng.normal())
            saved = [x.copy() for x in model.history[-1]]
            plans = rng.uniform(-1, 1, (4, 25, 1))
            many = np.array([z for _, z in model.imagine(plans)])
            for j in range(len(plans)):
                alone = np.array([z[0] for _, z in model.imagine(plans[j:j+1])])
                assert_allclose(alone, many[:, j], atol=1e-12)
            for before, after in zip(saved, model.history[-1]):
                assert_array_equal(before, after)
            self.assertFalse(np.allclose(many[:, 0], many[:, 1]))

    def test_unplug_and_grow(self):
        model = motion()
        rng = np.random.default_rng(2)
        for _ in range(100):
            model.update(rng.normal(size=2), rng.normal(size=1), rng.normal())
        names = model.layout.order.copy()
        prior = model.fwd.W.copy()
        model.connect(np.array([False, True, True]), np.array([False, True]))
        self.assertEqual(names, model.layout.order[:len(names)])
        self.assertFalse(model.history)
        assert_array_equal(model.fwd.W[:2, :len(names)], prior)
        for _ in range(50):
            model.update(rng.normal(size=3), rng.normal(size=2), rng.normal())
        # No inactive input column or inactive output row has been overwritten.
        assert_array_equal(model.fwd.W[0, :len(names)], prior[0])
        frozen = [i for i, name in enumerate(names) if ("u", 0) in name or ("z", 0) in name]
        assert_array_equal(model.fwd.W[:2, frozen], prior[:, frozen])
        self.assertGreater(np.linalg.eigvalsh(model.fwd.P).min(), 0.)
        different = np.zeros((2, 25, 2))
        different[1, :, 0] = 1.
        for _, z in model.imagine(different):
            assert_array_equal(z[0], z[1])
            self.assertEqual(z[0, 0], model.history[-1][0][0])
        model.connect(np.ones(3, bool), np.ones(2, bool))
        self.assertEqual(names, model.layout.order[:len(names)])
        self.assertEqual(len(model.cols), len(model.layout))

    def test_detector(self):
        detector, rng = Noise(), np.random.default_rng(0)
        mask, ports = np.ones(4, bool), [slice(0, 2), slice(2, 4)]
        for _ in range(500):
            detector.add(rng.normal(size=4) * .05, mask, ports)
        self.assertTrue(detector.noisy)
        for t in range(100):
            detector.add(np.array([0., 0., *rng.normal(size=2)]), mask, ports)
        assert_array_equal(detector.live, [False, False, True, True])
        for t in range(500):
            detector.add(np.full(4, np.sin(.01 * t)), mask, ports)
        self.assertFalse(detector.noisy)
        assert_array_equal(detector.live, mask)

    def test_one_noisy_device(self):
        detector, rng = Noise(), np.random.default_rng(1)
        mask, ports = np.ones(10, bool), [slice(0, 9), slice(9, 10)]
        for i in range(600):
            detector.add(np.r_[rng.normal(size=9), np.sin(i * .02)], mask, ports)
            self.assertFalse(detector.noisy)

    def test_two_memories(self):
        model = motion(nz=1, short=20., stride=1, skip=0, cross=False)
        rng = np.random.default_rng(0)
        recent = []
        z = np.zeros(1)
        for t in range(3000):
            u = rng.normal(size=1)
            response = .3 if t < 1800 else -.3
            z = .8 * z + u * response + .02 * rng.normal(size=1)
            model.update(z, u, 0.)
            recent.append(model.prefer_short)
        self.assertLess(np.mean(recent[1200:1800]), .1)
        self.assertGreater(np.mean(recent[2400:3000]), .5)

    def test_idle_without_devices(self):
        brain = Echo()
        self.assertEqual(brain.step({}, 0., .02), {})
        self.assertEqual(brain.prediction, {})
        brain.attach(Port("incoming", "sensor", 1))
        self.assertEqual(brain.step({"incoming": np.array([.5])}, .1, .02), {})
        brain.detach("incoming")
        self.assertEqual(brain.step({}, .1, .02), {})

    def test_no_starvation_on_constant_feedback(self):
        model = motion()
        for i in range(800):
            model.update(np.array([i % 3, 0.]), np.ones(1), 0.)
        self.assertGreater(model.skipped, 0)
        self.assertGreater(model.warm, 100)

    def test_parent_unchanged(self):
        a, b = Steady(tumble=True), Echo(tumble=True)
        for core in (a, b):
            core.attach(Port("g", "sensor", 2))
            core.attach(Port("x", "actuator", 1))
        for t in range(345):
            args = ({"g": np.sin([.032 * t, .047 * t])}, np.cos(.04 * t), .02)
            assert_array_equal(a.step(*args)["x"], b.step(*args)["x"])
            assert_array_equal(a.prediction["g"], b.prediction["g"])
        self.assertFalse(b.engaged)
        self.assertIsNone(b.motion)

    def test_real_replug(self):
        b, rng = Echo(gate=False), np.random.default_rng(0)
        a = Port("a", "actuator", 1)
        b.attach(a)
        b.attach(Port("x", "sensor", 2))
        for t in range(120):
            b.step({"x": rng.normal(size=2)}, .001 * t, .02)
        self.assertGreater(b.act, 0)
        old_w = b.motion.fwd.W.copy()
        b.detach("a")
        self.assertEqual(b.step({"x": np.ones(2)}, .5, .02), {})
        b.attach(Port("new", "actuator", 2))
        b.attach(a)
        output = b.step({"x": np.ones(2)}, .5, .02)
        self.assertEqual(set(output), {"a", "new"})
        self.assertEqual(b.motion.warm, 0)
        self.assertEqual(len(b.motion.history), 1)
        assert_array_equal(old_w, b.motion.fwd.W[:, :old_w.shape[1]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
