"""Small deterministic tests. From the repository root, PYTHONPATH=. uv run python research/branches/1.2.1-experiments/test_eyes.py."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import convert
import measure_offsets
from lab.api import Brain, Port
from lab.brains.eyes import Eye, Eyes, SqueezeNet, _conv, _maxpool, _shrink
from lab.brains.senses import Senses


class Recorder(Brain):
    """A plain inner brain that logs its ports and always asks the motors to stop."""

    def __init__(self):
        super().__init__()
        self.ports, self.last = {}, {}

    def attach(self, port):
        assert port.name not in self.ports
        self.ports[port.name] = port

    def detach(self, name):
        del self.ports[name]

    def step(self, senses, valence, dt):
        expected = {p.name: p.size for p in self.ports.values() if p.kind == "sensor"}
        assert expected == {name: x.size for name, x in senses.items()}
        self.last = senses
        return {p.name: np.zeros(p.size) for p in self.ports.values() if p.kind == "actuator"}


def pattern(tick):
    """Only cell 1 of four predicts the feeling."""
    valence = np.sin(0.7 * tick)
    image = np.full((32, 64, 3), 0.1, dtype=np.float32)
    image[:16, 32:, 0] = 0.5 + 0.4 * valence
    return image.ravel(), valence


class VisionTests(unittest.TestCase):
    def test_strict_checkpoint_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pth"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "unexpected SqueezeNet"):
                convert.load(path)

    def test_patch_layout_and_partial_pool(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 11, 2))
        w = rng.normal(size=(3, 3, 2, 4))
        b = rng.normal(size=4)
        out = _conv(x, w.reshape(-1, 4), b, stride=2, pad=1)
        padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        self.assertEqual(out.shape, (4, 6, 4))
        for i, j in np.ndindex(*out.shape[:2]):
            region = padded[2 * i : 2 * i + 3, 2 * j : 2 * j + 3]
            direct = (region[..., None] * w).sum((0, 1, 2)) + b
            np.testing.assert_allclose(out[i, j], direct, rtol=1e-12, atol=1e-12)
        pooled = _maxpool(x)
        self.assertEqual(pooled.shape, (4, 5, 2))
        for i, j in np.ndindex(*pooled.shape[:2]):
            region = x[2 * i : 2 * i + 3, 2 * j : 2 * j + 3]
            np.testing.assert_array_equal(pooled[i, j], region.max((0, 1)))

    def test_rectangles_and_small_maps(self):
        x = np.zeros((7, 11, 1), dtype=np.float32)
        x[-1, -1] = 1
        shrunk = _shrink(x, (3, 5))
        self.assertEqual(shrunk.shape, (3, 5, 1))
        self.assertAlmostEqual(float(shrunk[-1, -1, 0]), 1 / 9)
        for shape, depth, expected in [
            ((128, 128, 3), "fire3", (31, 31, 128)),
            ((32, 32, 3), "fire5", (3, 3, 256)),
            ((65, 40, 3), "conv1+fire2+fire3", (16, 9, 320)),
            ((100, 96, 3), "pixels", (25, 24, 3)),
        ]:
            with self.subTest(shape=shape, depth=depth):
                eye = Eye(shape, np.random.default_rng(1), depth=depth)
                self.assertEqual((eye.mh, eye.mw, eye.mc), expected)
                self.assertTrue(all(i.stop > i.start and j.stop > j.start for i, j in eye.cell_of))
                self.assertEqual(eye.size, 7)

    def test_random_net_matches_scale_but_changes_features(self):
        seed = 12
        probe = np.random.default_rng(seed).uniform(0, 1, (128, 128, 3)).astype(np.float32)
        pre = SqueezeNet(depth="fire3").forward(probe, every=True)
        rnd = SqueezeNet("random", np.random.default_rng(seed), depth="fire3").forward(probe, every=True)
        self.assertEqual(pre.keys(), rnd.keys())
        for name in pre:
            self.assertEqual(pre[name].shape, rnd[name].shape)
            self.assertFalse(np.array_equal(pre[name], rnd[name]))
            np.testing.assert_allclose(np.mean(pre[name] ** 2), np.mean(rnd[name] ** 2), rtol=1e-5)
        with self.assertRaises(ValueError):
            SqueezeNet("radnom")

    def test_paired_exploration_and_detach(self):
        layers = [Eyes(seed=1, inner=Recorder(), weights=w) for w in ("pretrained", "random")]
        cam = Port("a", "sensor", 32 * 64 * 3, "image", (32, 64, 3))
        for layer in layers:
            layer.attach(cam)
            layer.attach(Port("b", "actuator", 2))
        for tick in range(80):
            x, v = pattern(tick)
            left, right = [layer.step({"a": x}, v, 0.02)["b"] for layer in layers]
            np.testing.assert_array_equal(left, right)
            self.assertTrue(np.any(left))
            self.assertTrue(np.all(np.abs(left) <= 1))
        for layer in layers:
            before = layer.eyes["a"]
            layer.detach("a")
            np.testing.assert_array_equal(layer.step({}, 0.2, 0.02)["b"], np.zeros(2))
            layer.attach(cam)
            self.assertIs(layer.eyes["a"], before)
            np.testing.assert_array_equal(layer.step({"a": np.zeros(cam.size)}, 0.2, 0.02)["b"], np.zeros(2))
            self.assertEqual(before.n, 80)

    def test_small_pictures_sound_and_vectors_match_parent(self):
        rng = np.random.default_rng(42)
        layers = [cls(seed=1, inner=Recorder()) for cls in (Senses, Eyes)]
        ports = [
            Port("vec", "sensor", 2),
            Port("small", "sensor", 9 * 9 * 2, "image", (9, 9, 2)),
            Port("narrow", "sensor", 31 * 32 * 3, "image", (31, 32, 3)),
            Port("mic", "sensor", 16, "audio", (2, 8)),
        ]
        for layer in layers:
            for port in ports:
                layer.attach(port)
        self.assertFalse(layers[1].eyes)
        for _ in range(10):
            senses = {p.name: rng.random(p.size) for p in ports}
            for layer in layers:
                layer.step(senses, 0.1, 0.02)
            parent, child = [layer.inner.last for layer in layers]
            self.assertEqual(parent.keys(), child.keys())
            for name in parent:
                np.testing.assert_array_equal(parent[name], child[name])

    def test_running_sums_match_batch_fit(self):
        rng = np.random.default_rng(42)
        eye = Eye((4, 4, 3), rng, depth="pixels", cells=2, block=8, keep=1, learn=1000)
        maps = rng.normal(size=(64, 4, 4, 3)).astype(np.float32)
        v = rng.normal(size=len(maps))
        for m, target in zip(maps, v):
            eye._learn(m, target)
        halves = ((np.arange(1, 65) // eye.block) % 2).astype(bool)
        for k, (a, b) in enumerate(eye.cell_of):
            x = np.stack([m[a, b].mean((0, 1)) for m in maps]).astype(float)
            for h in (0, 1):
                train = halves == h
                mean = x[train].mean(0)
                sd = x[train].std(0) + 1e-6
                z = (x[train] - mean) / sd
                gram = z.T @ z + train.sum() * eye.ridge * np.eye(x.shape[1])
                w = np.linalg.solve(gram, z.T @ (v[train] - v[train].mean())) / sd
                c = v[train].mean() - w @ mean
                got_w, got_c = eye._fit(h, k)
                np.testing.assert_allclose(got_w, w, atol=1e-12)
                self.assertAlmostEqual(got_c, c, places=12)
                err = v[~train] - (x[~train] @ w + c)
                score = 1 - np.mean(err**2) / np.var(v[~train])
                self.assertAlmostEqual(eye._tested(1 - h, k, got_w, got_c), score, places=12)

    def test_predictive_cell_freezes_and_reconnects(self):
        for rank in (False, True):
            with self.subTest(rank=rank):
                layer = Eyes(seed=1, inner=Recorder(), depth="pixels", cells=2, learn=500, rank=rank)
                cam = Port("a", "sensor", 32 * 64 * 3, "image", (32, 64, 3))
                layer.attach(cam)
                eye = layer.eyes["a"]
                for tick in range(501):
                    x, v = pattern(tick)
                    layer.step({"a": x}, v, 0.02)
                self.assertTrue(eye.ready)
                self.assertEqual(eye.chosen, 1)
                self.assertEqual(eye.n, 500)
                self.assertIsNone(eye.samples)
                self.assertIsNone(eye.sxx)
                template = eye.template.copy()
                scale = (eye.m, eye.sd)
                self.assertEqual(set(layer.inner.ports), {"a/0/what", "a/0/where"})
                # Reverse the valence relationship for a full training window.
                # An accepted template and its scale remain fixed for this port.
                for tick in range(500):
                    x, v = pattern(tick)
                    layer.step({"a": x}, -v, 0.02)
                np.testing.assert_array_equal(eye.template, template)
                self.assertEqual((eye.m, eye.sd), scale)
                self.assertEqual(eye.n, 500)
                layer.detach("a")
                self.assertFalse(layer.inner.ports)
                layer.attach(cam)
                layer.step({"a": np.zeros(cam.size)}, 0.9, 0.02)
                self.assertEqual(set(layer.inner.last), {"a/0/what", "a/0/where"})
                for reading in layer.inner.last.values():
                    self.assertTrue(np.all(reading == 0))
                np.testing.assert_array_equal(eye.template, template)
                self.assertEqual(eye.n, 500)

    def test_no_evidence_no_template_or_endless_drift(self):
        for rank in (False, True):
            layer = Eyes(seed=2, inner=Recorder(), depth="pixels", cells=2, learn=8, rank=rank)
            layer.attach(Port("b", "actuator", 1))
            layer.attach(Port("a", "sensor", 32 * 64 * 3, "image", (32, 64, 3)))
            # Use short blocks to exercise the same time and sample limits cheaply.
            eye = Eye((32, 64, 3), layer.rng, depth="pixels", cells=2, block=4, keep=1, learn=8, rank=rank)
            layer.eyes["a"] = eye
            for tick in range(250):
                x, _ = pattern(tick)
                u = layer.step({"a": x}, 0.5, 0.02)["b"]
            self.assertFalse(eye.ready)
            self.assertEqual(eye.n, 250)
            self.assertEqual(len(eye.samples) if rank else eye.samples, 240 if rank else None)
            np.testing.assert_array_equal(u, np.zeros(1))

    def test_probe_closes_training_even_if_an_eye_never_opens(self):
        original = Eye.see
        visits = []

        def watch(eye, *args):
            visits.append(eye.n)
            return original(eye, *args)

        with patch.object(measure_offsets, "TICKS", 20), patch.object(Eye, "see", watch):
            rows, opened, picture = measure_offsets.collect(0, twin=False)
        self.assertIsNone(picture)
        self.assertEqual(len(visits), len(measure_offsets.CONFIGS) * 10)
        self.assertEqual(max(visits), 9)
        for name, result in opened.items():
            self.assertIsNone(result["tick"])
            np.testing.assert_array_equal(rows[name], np.zeros((2, 7)))
        self.assertTrue(np.all(rows["formula"].sum(1) > 0))

    def test_probe_uses_only_training_appearances_and_time_window(self):
        rng = np.random.default_rng(42)
        trials = {seed: {key: rng.normal(size=(100, 2)) for key in ("pos", "target", "other", "x")}
                  for seed in measure_offsets.SEEDS}
        before = measure_offsets.decode(trials, 0, cross=True)
        # A cross-seed decoder should ignore seed 0's earlier fit window and
        # every other seed's later test window. Poison all three.
        for seed, row in trials.items():
            unused = slice(None, 50) if seed == 0 else slice(50, None)
            for x in row.values():
                x[unused] = np.nan
        after = measure_offsets.decode(trials, 0, cross=True)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
