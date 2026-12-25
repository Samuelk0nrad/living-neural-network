"""Following a command for longer must preserve its original outcomes and all real visits."""

from unittest import TestCase

import numpy as np

from lab.continual.loop import effects
from lab.continual.loop import lasting as study
from lab.tests.test_loop_ablation import weights


class Lasting(TestCase):
    def test_deep_branch_is_an_extension_of_the_same_physical_outcome(self):
        net = weights()
        for delay in (0, 40):
            args = net, "cartpole", [301, 345], delay
            settings = {"length": 20, "checks": (0, 4)}
            *base, early = effects.audit(*args, **settings)
            *again, late = effects.audit(*args, **settings, events=32)
            for x, y in zip(base, again, strict=True):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(late[..., :4], early)
            self.assertEqual(late.shape, (2, 2, 7, 32))
            if delay:
                self.assertFalse((late[..., 0] != late[..., :1, 0]).any())
            self.assertTrue(np.any(late[..., 4:] != late[..., :1, 4:]))

    def test_reject_incomplete_last_branch_or_modified_sensor_test(self):
        for opts in ({"events": 31}, {"events": 34}, {"events": 0}, {"events": 32, "sensor_test": True}):
            with self.assertRaises(ValueError):
                effects.audit(weights(), "arm", [42], 0, length=20, checks=(0, 4), **opts)

    def test_disagreeing_early_or_delayed_trace_is_detected(self):
        shape = len(study.archive.BODIES), 2, study.cohort.LIVES
        n = len(study.streaming.MAIN)
        rows = {k: np.zeros(shape) for k in ("control", "failures")}
        rows["forecast"] = np.zeros((*shape, len(study.confidence.CHECKS), 7))
        rows["trace"] = np.zeros((*rows["forecast"].shape, 32))
        # The baseline archive has an additional axis for controllers.
        models = len(study.SERIES.cases)
        original = {k: np.zeros((models, n, *a.shape[1:])) for k, a in rows.items()}
        original["trace"] = original["trace"][..., :4]
        original["transfer"] = np.zeros((models, len(study.archive.BODIES) - n, *shape[1:], 4))
        study.check(rows, {}, original)
        rows["trace"][0, 0, 0, 1, 1, 3] += 1e-14
        with self.assertRaises(AssertionError):
            study.check(rows, {}, original)
        rows["trace"].fill(0)
        rows["trace"][-1, 1, 0, 1, 1, 0] += 1e-14
        with self.assertRaisesRegex(ValueError, "motor"):
            study.check(rows, {}, original)
