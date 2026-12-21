"""Check layer rates and isolated update effects using read-only CPU arrays."""

import unittest

import numpy as np

from lab.continual.attention import motion, scale, streams, width, width_probe


class WidthTests(unittest.TestCase):
    def test_exact_factors_for_all_scale_models_and_rules(self):
        for case, (regime, mode) in scale.CASES.items():
            net = scale.model(340, case)
            for w in net.weights:
                w.flags.writeable = False
            width_now, projection, _ = scale.dimensions(case)
            base = 48 if mode == "original" else 41
            for power in (0, 0.5, 1.0):
                with self.subTest(case=case, power=power):
                    actual = width.multipliers(net, power)
                    expected = [1.0] * len(net.weights)
                    expected[2] = expected[7] = (base / width_now) ** power
                    if projection:
                        expected[12] = (16 / projection) ** power
                    self.assertEqual(actual, tuple(expected))
                    self.assertTrue(all(type(x) is float for x in actual))
                    self.assertEqual(actual[-7:], (1.0,) * 7)
                    if not power or regime in ("small", "fresh", "replay"):
                        self.assertEqual(actual, (1.0,) * len(net.weights))

    def test_reject_unknown_rates_orders_and_shapes(self):
        net = scale.model(340, "small-original")
        for power in (True, np.bool_(False), None, "1", np.nan, -1, 0.25, 2):
            with self.assertRaises(ValueError):
                width.multipliers(net, power)
        for other in (None, motion.model(340, "long-signed-32")):
            with self.assertRaises(ValueError):
                width.multipliers(other, 1)
        net.weights[4], net.weights[7] = net.weights[7], net.weights[4]
        with self.assertRaises(ValueError):
            width.multipliers(net, 0)
        net = scale.model(340, "small-attention")
        projection = net.dynamics.projections
        projection[1], projection[2] = projection[2], projection[1]
        with self.assertRaises(ValueError):
            width.multipliers(net, 1)
        net = scale.model(340, "small-signed")
        net.weights[12] = net.dynamics.weights[12] = net.dynamics.projections[-1] = net.weights[12].T
        with self.assertRaises(ValueError):
            width.multipliers(net, 1)
        net = scale.model(340, "small-original")
        net.weights[2][0, 0] = np.nan
        with self.assertRaises(ValueError):
            width.multipliers(net, 1)

    def test_read_only_probe_measures_only_the_proposed_linear_changes(self):
        batch = streams.pack(streams.labelled(340, 2, 8), 8, rows=[0, 10, 15, 42])
        for mode in scale.MODES:
            net = scale.model(340, "medium-" + mode)
            originals = [x.copy() for x in net.weights]
            for x in net.weights:
                x.flags.writeable = False
            reference = width_probe.measure(net, batch)
            self.assertTrue(all(np.isfinite(x) and x >= 0 for x in reference.values()))
            self.assertGreater(reference["readout"], 0)
            self.assertGreater(reference["context"], 0)
            self.assertGreater(reference["command_difference"], 0)
            for exponent in (0.5, 1):
                changed = width_probe.measure(net, batch, exponent)
                ratio = ((48 if mode == "original" else 41) / net.width) ** exponent
                for field in ("readout", "context", "command_difference", "relative_readout"):
                    self.assertAlmostEqual(changed[field], ratio * reference[field], places=13)
                for field in ("initial", "context_below_epsilon"):
                    self.assertEqual(changed[field], reference[field])
            for a, b in zip(originals, net.weights, strict=True):
                np.testing.assert_array_equal(a, b)
