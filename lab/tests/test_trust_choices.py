"""Common-choice controls must preserve the matched groups and target alignment."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from lab.continual.trust import choices, fit, generate, scoring, spec


class Choices(unittest.TestCase):
    def test_shuffle_visits_every_comparable_start_once(self):
        shape = choices.SHAPE
        x = np.arange(np.prod(shape)).reshape(shape)
        for k in range(shape[2]):
            np.testing.assert_array_equal(choices.cycle(x.ravel(), k).reshape(shape), np.roll(x, k, axis=2))
        p = np.zeros(x.size, dtype=int)
        q = np.zeros_like(p)
        q.reshape(shape)[:, :, :3] = 1
        acted = np.zeros_like(p)
        acted.reshape(shape)[:, :, 2] = 1
        np.testing.assert_allclose(choices.assignment(p, q, acted), 1 / 3)
        np.testing.assert_array_equal(choices.assignment(p, p, p), 0)

    def test_offline_outcome_has_no_effect_on_chosen_command(self):
        n = int(np.prod(choices.SHAPE))
        h = np.zeros((n, spec.PAST, len(spec.FIELDS)))
        menu = np.zeros((n, spec.WIDTH, len(spec.COLUMNS)))
        count = np.tile(19 + 2 * (np.asarray(choices.audit.CHECKS) % 2), n // len(choices.audit.CHECKS))
        menu[:, :, 0] = np.arange(spec.WIDTH) < count[:, None]
        menu[:, 0, 1:3] = 0.1
        menu[:, 1, 3:] = 0.5
        data = {
            "history": h,
            "menu": menu,
            "rewards": np.zeros((n, spec.WIDTH)),
            "live": np.ones(n, dtype=int),
            "cross": np.zeros(n, dtype=int),
        }
        methods = {k: scoring.Rule(k, {}) for k in ("original", "prior", "recent")}
        a = choices.projections(data, methods)
        data["rewards"][:, 0] = 1
        b = choices.projections(data, methods)
        for k in a:
            np.testing.assert_array_equal(a[k]["index"], b[k]["index"])
        np.testing.assert_array_equal(a["original"]["cost"], 0)
        np.testing.assert_array_equal(b["original"]["cost"], 1)
        data["live"][0] = 3
        with self.assertRaisesRegex(ValueError, "driver mismatch"):
            choices.projections(data, methods)

    def test_validation_constant_can_extrapolate_without_viewing_test_menus(self):
        m = np.zeros((1, spec.WIDTH, len(spec.COLUMNS)))
        m[:, :2, 0] = 1
        m[:, 0, 1:3] = 3
        m[:, 0, 3:] = 1
        y = np.zeros((1, spec.WIDTH))
        y[0, 1] = 2
        w, costs = fit.constant(m, y)
        self.assertEqual(len(costs), 101)
        self.assertEqual(float(w["weight"]), 0)
        w, costs = fit.constant(m, y, extended=True)
        self.assertEqual(len(costs), 301)
        self.assertEqual(float(w["weight"]), 1.51)

    def test_data_fingerprints_include_field_dtype_and_shape(self):
        a = np.array([3, 5])
        self.assertNotEqual(generate.digest({"x": a}), generate.digest({"a": a}))
        self.assertNotEqual(generate.digest({"x": a}), generate.digest({"x": a[:, None]}))
        self.assertNotEqual(generate.digest({"x": a}), generate.digest({"x": a.view(float)}))
        self.assertEqual(generate.digest({"a": a, "b": a}), generate.digest({"b": a, "a": a}))

    def test_loading_disallows_different_source_model_or_changed_weights(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(spec, "CACHE", Path(temp)):
            path = scoring.path(1000, "fixed")
            path.parent.mkdir()
            fit.save(1000, "fixed", {"weight": np.array(0.75)}, {"init": 1000, "base": "first", "case": "fixed"})
            self.assertEqual(float(scoring.load(1000, "fixed", "first")[0].weights["weight"]), 0.75)
            with self.assertRaisesRegex(ValueError, "do not match"):
                scoring.load(1000, "fixed", "second")
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "do not match"):
                scoring.load(1000, "fixed", "first")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_replanning_never_changes_the_original_history(self):
        import torch

        from lab.continual.adaptation import deployment, model
        from lab.continual.attention import scale
        from lab.continual.trust import horizon

        torch.set_num_threads(1)
        net = deployment.configure(scale.model(12, model.BASE), "original")
        with torch.inference_mode():
            original = generate.menus(net, 211, "mini", 0, 0, "cpu")
            extra = generate.menus(net, 211, "mini", 0, 0, "cpu", continuation=horizon.continuation)
            for before, after in zip(original, extra, strict=True):
                for key in before:
                    np.testing.assert_array_equal(before[key], after[key])
                ids = after["indices"]
                agree = ids[:, 0] == ids[:, 1]
                for k in ("return2", "return10"):
                    self.assertTrue(np.all(np.abs(after[k]) <= 1))
                    np.testing.assert_array_equal(after[k][agree, 0], after[k][agree, 1])
