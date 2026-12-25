"""An imposed schedule starts after the training-length prefix."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import later_readings as later
from lab.continual.loop import practice_length as length
from lab.tests.test_loop_practice_length import example


class After(TestCase):
    def setUp(self):
        self.ordinary = {k: example() for k in later.CASES}
        for v in self.ordinary.values():
            v["requests"][..., 0] = 0.5
        a = self.ordinary["longer"]
        self.data = {f: np.stack([a[f]] * 4) for f in length.FIELDS}
        self.data["requests"][::2, ..., 1:] = 1
        self.data["idle"] = a["reward"].copy()

    def test_prefix_and_every_post_prefix_bin_matter(self):
        later.check(self.data, self.ordinary)
        for field, index in (("reward", 0), ("requests", 0), ("requests", 7), ("idle", 5)):
            with self.subTest(field=field, index=index):
                bad = {k: v.copy() for k, v in self.data.items()}
                bad[field][..., index] = 1.01 if field == "idle" else 0.25 if not index else 1.0
                with self.assertRaises(ValueError):
                    later.check(bad, self.ordinary)

    def test_only_the_late_interval_is_counted(self):
        self.data["reward"][0, ..., 1:4] = 0.9
        self.data["reward"][0, ..., 4:] = -0.1
        later.check(self.data, self.ordinary)
        outcome = later.summarize([self.ordinary] * 8, [self.data] * 8)
        self.assertAlmostEqual(outcome["longer"]["always"]["all"]["late"], -0.1)
        self.assertEqual(outcome["longer"]["once"]["all"]["late"], 0)
        self.assertIn("0/8", later.results(outcome))

    @skipUnless(find_spec("torch"), "Training environment required")
    def test_intervention_is_external_to_the_network_and_preserves_every_prefix_value(self):
        import torch

        from lab.continual.loop.cell import Loop

        net = Loop(8, attention=True, change=40)
        cfg = replace(later.refit.schedule("expanded", 1240), width=8, batch=4, layouts="4x2")
        info = {"initial_seed": 129, "tail_seed": 218, "price": 0.25, "availability": 1.0}
        with torch.inference_mode(), patch.object(length, "BATCH", 4), patch.object(length, "EDGES", (0, 64, 80)):
            baseline = next(length.simulate(net, cfg, info, extended=True))
            for mode in later.AFTER:
                result = next(length.simulate(net, cfg, info, extended=True, after=mode))
                np.testing.assert_array_equal(result[0][:64], baseline[0][:64])
                np.testing.assert_array_equal(result[1][:32], baseline[1][:32])
                self.assertEqual(result[-1], baseline[-1])
                self.assertTrue((result[1][32:] == (mode == "always")).all())
            with self.assertRaises(ValueError):
                next(length.simulate(net, cfg, info, extended=False, after="always"))
