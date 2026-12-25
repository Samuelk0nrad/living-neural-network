"""Check real and predicted teaching directions without training or using published visits."""

import json
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import actor_credit as a


class Reporting(TestCase):
    def test_only_unique_four_event_sources(self):
        names = [a.consequence.SERIES[g].path(k, 1240) for g, ms in a.METHODS.items() if g != "teaching" for k in ms]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(a.METHODS["scaled"], ("long_together",))
        self.assertEqual(a.METHODS["first"], ("outcome", "effect", "sensitive", "both", "exchanged", "amplified"))
        seeds = np.stack([a.seeds(i) for i in a.cohort.FITS])
        self.assertEqual(len(np.unique(seeds)), seeds.size)
        with self.assertRaises(ValueError):
            a.location("other", 1240)

    def test_distinct_geometry_and_paired_layout_means(self):
        schema = {"methods": ["test"]}
        gram = np.broadcast_to(np.eye(3), (1, 4, 2, 3, 3)).copy()
        gram[:, :, 0, 0, 1] = gram[:, :, 0, 1, 0] = 0.5
        gram[:, :, 1, 0, 1] = gram[:, :, 1, 1, 0] = -0.25
        gram[:, :, 1, 1, 1] = 4.0
        gram[0, -1, :, 2, :] = 0
        gram[0, -1, :, :, 2] = 0
        gram[0, -1, 0, 1, :] = 0
        gram[0, -1, 0, :, 1] = 0
        rows = []
        for i in range(12):
            change = np.zeros((1, 4, 2, 3, 2))
            change[0, :, 1, 1, 1] = np.arange(4) * 1.0e-6
            change[0, :, 1, 2, 1] = i * 1.0e-6
            data = {**schema, "base": np.zeros((1, 4, 2)), "gram": gram, "changes": change}
            a.check(data, schema)
            rows.append(data)
        result = a.summarize(rows, ["test"])
        q = result["test"]
        self.assertEqual(q["forecast"]["command"]["cosine"], 0.5)
        self.assertEqual(q["forecast"]["parameters"]["cosine"], -0.125)
        self.assertEqual(q["reassigned"]["parameters"]["undefined"], 12)
        self.assertEqual(q["forecast"]["parameters"]["relative_length"], 2)
        np.testing.assert_allclose(q["forecast_minus_reassigned"]["blocks"], (1.5 - np.arange(12)) * 1e-6)
        self.assertIn("millionths", a.results({"example": result}))
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            a.summarize(rows[:-1], ["test"])
        with self.assertRaises(ValueError):
            a.check({**data, "gram": -gram}, schema)
        with self.assertRaises(ValueError):
            a.check({**data, "base": data["base"] + 2}, schema)


@skipUnless(find_spec("torch"), "Training environment required")
class Physics(TestCase):
    def test_local_teacher_matches_numeric_derivatives(self):
        import torch
        from torch.nn.utils import parameters_to_vector, vector_to_parameters

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.effect_learning import forecast

        old = torch.get_default_dtype()
        cfg = replace(a.CFG, batch=9, steps=16)
        with torch.random.fork_rng(devices=[]):
            try:
                torch.set_default_dtype(torch.float64)
                torch.random.default_generator.manual_seed(187)
                net = Loop(12, change=40, attention=True)
                center = parameters_to_vector(net.parameters()).detach().clone()
                sample = a.sample(net, (4, 2), 897001, cfg)
                fresh = a.sample(net, (4, 2), 897002, cfg)
                for mode in ("single", "joint"):
                    motor, grad = a.gradients(net, mode, sample)
                    torch.testing.assert_close(motor[2].view(2, 9, 2), motor[1].view(2, 9, 2).roll(1, dims=1))
                    gram, base, delta = a.experiment(net, mode, (sample, fresh), radius=1.0e-5)
                    pred = gram[1, 0] / np.linalg.norm(grad.numpy(), axis=1)
                    actual = (delta[0, :, 1] - delta[0, :, 0]) / 2.0e-5
                    np.testing.assert_allclose(pred, actual, atol=2.0e-10, rtol=1.0e-6)
                    # Compare the forecast derivative to a finite change of the
                    # actor alone. The evaluator is frozen in both branches.
                    values = []
                    for sign in (-1, 1):
                        copy = deepcopy(net)
                        vector_to_parameters(center + sign * 1.0e-5 * grad[1] / grad[1].norm(), copy.parameters())
                        outputs = []
                        with torch.no_grad():
                            for _, _, before, packet, h, _ in sample[1]:
                                u = copy.motor(copy(before, *packet)[1])
                                x, _, r, _, _, noise, _, price = packet
                                y = forecast(net, h, x, r, u, noise, price, mode)
                                outputs.append(y[..., 2].mean() / 5)
                        values.append(torch.stack(outputs).mean())
                    self.assertAlmostEqual(float((values[1] - values[0]) / 2.0e-5), float(grad[1].norm()), places=9)
                    torch.testing.assert_close(center, parameters_to_vector(net.parameters()), rtol=0, atol=0)
                    self.assertAlmostEqual(base[1], float(fresh[2].mean()))
            finally:
                torch.set_default_dtype(old)
