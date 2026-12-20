import unittest

import numpy as np

from lab.continual.core import Temporal
from lab.continual.meta_fit import _batched_grad, meta_gradients


class MetaFitTests(unittest.TestCase):
    def toy_split(self):
        rng = np.random.default_rng(4)
        model = Temporal(4)
        past = rng.normal(size=(8, 8, 4))
        actions = rng.uniform(-1, 1, (8, 2))
        delta = rng.normal(scale=0.02, size=(8, 2))
        return model, (past[:4], actions[:4], delta[:4]), (past[4:], actions[4:], delta[4:])

    def test_meta_step_updates_all_weights_and_query_gradient_is_finite(self):
        model, support, query = self.toy_split()
        before = [weight.copy() for weight in model.weights]
        gradients, support_grad, adapted = meta_gradients(model.weights, support, query)
        self.assertEqual(len(gradients), 4)
        for grad, support_gradient, weight in zip(gradients, support_grad, before):
            self.assertEqual(grad.shape, weight.shape)
            self.assertTrue(np.isfinite(grad).all())
            self.assertEqual(support_gradient.shape, weight.shape)
            self.assertTrue(np.isfinite(support_gradient).all())
        self.assertTrue(all(np.any(a != w) for a, w in zip(adapted, before)))

    def test_support_update_changes_query_gradient_and_sham_is_unadapted(self):
        model, support, query = self.toy_split()
        adapted, _, changed = meta_gradients(model.weights, support, query, inner_rate=0.01)
        sham, _, unchanged = meta_gradients(model.weights, support, query, inner_rate=0.01, sham=True)
        self.assertTrue(any(not np.allclose(a, b) for a, b in zip(adapted, sham)))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(unchanged, model.weights)))
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(changed, model.weights)))

    def test_batched_gradient_matches_single_task_gradient(self):
        model, support, _ = self.toy_split()
        model.weights[3][:] = np.linspace(-0.2, 0.3, 6)
        expected = model.loss_and_gradients(*support)[1]
        actual = _batched_grad(model.weights, *(part[None] for part in support))
        for left, right in zip(expected, actual):
            self.assertTrue(np.allclose(left, right[0], atol=1e-10))
        adapted = [np.stack((weight, weight + 0.01)) for weight in model.weights]
        task_data = tuple(np.stack((part, part * 0.8)) for part in support)
        batched = _batched_grad(adapted, *task_data)
        for task in range(2):
            adapted_model = Temporal(4)
            adapted_model.weights = [part[task].copy() for part in adapted]
            expected_task = adapted_model.loss_and_gradients(*[part[task] for part in task_data])[1]
            for left, right in zip(expected_task, batched):
                self.assertTrue(np.allclose(left, right[task], atol=1e-10))

    def test_inner_update_cannot_read_query_targets(self):
        model, support, query = self.toy_split()
        original = [weight.copy() for weight in model.weights]
        _, _, adapted = meta_gradients(model.weights, support, query)
        changed_query = (query[0], query[1], query[2] + 1000)
        _, _, adapted_again = meta_gradients(model.weights, support, changed_query)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(adapted, adapted_again)))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(original, model.weights)))


if __name__ == "__main__":
    unittest.main()
