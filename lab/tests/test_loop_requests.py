"""An extra reading and an extra forward pass are separate interventions."""

from dataclasses import replace
from itertools import permutations
from unittest import TestCase

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import opportunities, request_value, streaming
from lab.continual.loop.rhythm import Rhythm
from lab.tests.test_loop_allocation import net


def restart(weights, seeds, delay, at, decision):
    """Independently replay from birth. Change one event, then run normally."""
    worlds = [motion_check.body("cartpole", seed) for seed in seeds]
    driver = Rhythm(weights, len(worlds[0].observation), worlds[0].motors, seeds)
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(seeds))
    scores, usage = [], []
    for t in range(at + opportunities.HORIZON):
        actual = np.stack([w.observation for w in worlds])
        first = driver.start(actual, feedback)
        early = streaming.move(worlds, pending if delay else first, 2)
        if t == at:
            driver.requested.fill(decision != "deny")
        private = t == at and decision == "private"
        second = driver.middle(
            np.stack([w.observation for w in worlds]), early, evidence="repeat" if private else "fresh"
        )
        late = streaming.move(worlds, first if delay else second, 2)
        pending = second
        score, feedback = driver.complete(late)
        if t >= at:
            scores.append(score)
            usage.append(driver.requested.copy())
    return np.stack((np.sum(scores, 0), np.sum(usage, 0), scores[0]), -1)


class RequestedCalls(TestCase):
    def test_only_one_changed_grant_and_following_calls_are_fresh(self):
        points = (0, 3, 7)
        seeds = [12, 19, 27]
        weights = net(867)
        # Later calls usually occur, so repeating the stale packet on later
        # grants as well would change the physical results.
        bias = weights.read_bias.copy()
        bias[4] = 6.0
        weights = replace(weights, read_bias=bias)
        for delay in (0, 40):
            values = opportunities.probe(weights, "cartpole", seeds, delay, 0.25, checks=points, compare_private=True)
            normal = opportunities.probe(weights, "cartpole", seeds, delay, 0.25, checks=points)
            np.testing.assert_array_equal(values[..., :6], normal)
            _, calls = streaming.rollout(weights, "cartpole", seeds, delay, length=max(points) + 1)
            request_value.check(values, calls.T[:, points] - 1)
            for k, t in enumerate(points):
                denied = restart(weights, seeds, delay, t, "deny")
                for name, columns in (("fresh", [2, 3, 5]), ("private", [7, 8, 10])):
                    diff = restart(weights, seeds, delay, t, name) - denied
                    np.testing.assert_allclose(values[:, k, :][:, columns], diff, rtol=0, atol=1e-12)
                if delay:
                    np.testing.assert_array_equal(values[:, k, :][:, [5, 10]], 0)
            for col in (0, 1, 3, 4, 6, 9):
                invalid = values.copy()
                invalid[0, 0, col] += 5
                with self.assertRaises(ValueError):
                    request_value.check(invalid, calls.T[:, points] - 1)

    def test_expectation_matches_all_permutations_at_same_age(self):
        p = np.array([[0.25, 0.4], [0.75, 0.1], [0.5, 0.9]])
        gain = np.array([[0.2, -1], [0.3, 0.1], [-1, 0.3]])
        r = request_value.distinguish(p, gain)
        exact = np.mean([((p - p[list(indices)]) * gain).mean() for indices in permutations(range(len(p)))])
        self.assertAlmostEqual(r["time_matched"], exact)
        self.assertAlmostEqual(r["over_none"], (p * gain).mean())
        self.assertAlmostEqual(r["over_none"] - r["over_all"], gain.mean())
        # A purely life-specific offset cannot create the two-way association.
        self.assertAlmostEqual(
            r["within_life"], request_value.distinguish(p, gain + np.arange(3)[:, None])["within_life"]
        )
        self.assertAlmostEqual(r["time_matched"], request_value.distinguish(p, gain + np.arange(2))["time_matched"])

    def test_order_and_covariance_distinguish_ties_age_and_life(self):
        gain = np.array([[1.0, 2.0], [3.0, 5.0], [0.0, 7.0]])
        age = np.broadcast_to(np.array([0.375, 0.5]), gain.shape)
        same = request_value.distinguish(age, gain)
        self.assertEqual(same["order"], 0.5)
        self.assertEqual(same["time_matched"], 0.0)
        self.assertIsNone(request_value.distinguish(gain / 10, age)["order"])
        self.assertEqual(request_value.distinguish(gain / 10, gain)["order"], 1.0)
        self.assertEqual(request_value.distinguish(gain / 10, -gain)["order"], 0.0)
        self.assertAlmostEqual(
            request_value.distinguish(np.array([[0.1, 0.1], [0.2, 0.2], [0.4, 0.4]]), gain)["within_life"], 0.0
        )
        with self.assertRaises(ValueError):
            request_value.distinguish(gain, gain)
