import unittest

import numpy as np

from lab.continual.core import Temporal
from lab.continual.retention import RETENTION_METHODS, Retention


def data(n=40, history=2, motors=2, sensors=2, seed=4):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(n, history, motors + sensors)),
        rng.normal(size=(n, motors)),
        rng.normal(size=(n, sensors)),
    )


class RetentionTests(unittest.TestCase):
    def test_methods_have_bounded_rehearsal_and_once_only_importance(self):
        source = data(300)
        rehearsal = Retention(Temporal(1, history=2, width=8), "rehearsal", 2, source=source)
        self.assertEqual(len(RETENTION_METHODS), 2)
        self.assertEqual(sum(map(len, rehearsal.source.values())), 256)
        model = Temporal(1, history=2, width=8)
        importance = Retention(model, "importance", 2, source=source)
        self.assertEqual(importance.source, {})
        self.assertTrue(all(np.isfinite(value).all() for value in importance.importance))
        self.assertEqual(importance.rows, [])

    def test_rehearsal_observe_keeps_fixed_source_and_updates_once(self):
        source = data(20)
        model = Temporal(3, history=2, width=8)
        retention = Retention(model, "rehearsal", 9, source=source)
        saved = [r[0].copy() for rows in retention.source.values() for r in rows]
        observed = data(40, seed=8)
        for i in range(35):
            retention.observe(*(column[i % len(column)] for column in observed))
        self.assertEqual(retention.seen, 35)
        self.assertEqual(retention.optimizer.steps, 35)
        self.assertEqual(len(retention.rows), 32)
        actual = [r for rows in retention.source.values() for r in rows]
        self.assertTrue(all(np.array_equal(a, r[0]) for a, r in zip(saved, actual)))

    def test_importance_updates_and_rejects_bad_source(self):
        model = Temporal(4, history=2, width=8)
        retention = Retention(model, "importance", 1, source=data(12))
        before = [w.copy() for w in model.weights]
        past, action, change = data(1, seed=10)
        retention.observe(past[0], action[0], change[0])
        self.assertEqual(retention.optimizer.steps, 1)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, model.weights)))
        with self.assertRaises(ValueError):
            Retention(model, "rehearsal", 2, source=(np.zeros((2, 4)), np.zeros((1, 2)), np.zeros((2, 2))))


if __name__ == "__main__":
    unittest.main()
