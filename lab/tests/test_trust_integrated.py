"""Reconstruct the four-tick reward from the ordinary simulator's physical state."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import worlds
from lab.continual.trust import generate, integrated, scenes


def _tick_scores(world, commands):
    """Spy on the unmodified endpoint simulator before sensor blips or reward noise."""
    body = world.body
    step = body._tick
    readings = []

    def record(request):
        step(request)
        raw = body._goal - body._x[0]
        physical = np.take_along_axis(raw, body._channels, axis=1) * body._sign[:, :2]
        readings.append(physical)

    since = world.time - world.event
    with patch.object(body, "_tick", record):
        observed, _, endpoint = world.step(commands)
    if len(readings) != 4:
        raise AssertionError("Expected four physical ticks")
    target = world.goal.copy()
    target[(world.kind == "reversal") & (since >= 0)] *= -1
    drift = world.kind == "drift"
    target[drift] *= (1 - 2 * np.clip((since[drift] + 1) / 12, 0, 1))[:, None]

    def value(goal):
        return 2 / (1 + ((np.array(readings) - goal) ** 2).sum(axis=-1) / 0.36) - 1

    physical = value(target)
    np.testing.assert_array_equal(physical[-1], endpoint)
    actual = physical.mean(axis=0)
    report = actual.copy()
    false = (world.kind == "outlier") & (since == 0)
    report[false] = value(-world.goal).mean(axis=0)[false]
    noisy = (world.kind == "noise") & (since >= 0) & (since < 12)
    report[noisy] = (report[noisy] + world.noise[noisy, since[noisy]]).clip(-1, 1)
    return observed, report, actual


def _matched(seed, layout, family):
    options = {"stress": family == worlds.HOLDOUT}
    return [cls(np.random.default_rng(seed), 16, layout, family, **options) for cls in (scenes.Scene, integrated.Scene)]


class Integrated(unittest.TestCase):
    def test_tick_values_and_physics_through_every_intervention(self):
        rng = np.random.default_rng(21654)
        seen_delays = set()
        for layout, family in (*enumerate(worlds.FAMILIES), (1, worlds.HOLDOUT)):
            endpoint, averaged = _matched(123 + layout, layout, family)
            self.assertEqual(set(averaged.kind), set(scenes.NAMES))
            seen_delays.update(averaged.body._delay.ravel())
            for t in range(int(averaged.event.max()) + 14):
                command = scenes.proposals(rng, 16, averaged.body.motors, t)[:, 1]
                expected = _tick_scores(endpoint, command)
                observation, reported, actual = averaged.step(command)
                for got, want in zip((observation, reported, actual), expected, strict=True):
                    np.testing.assert_array_equal(got, want)
                # The time spent in the old motor queue and the exogenous
                # changes to gain and gravity must be identical.
                for key in ("_pending", "_drive", "_gain", "_gravity", "_x", "_v"):
                    np.testing.assert_array_equal(getattr(averaged.body, key), getattr(endpoint.body, key))
                if family == "rotors":
                    np.testing.assert_array_equal(averaged.body._gravity_rate, endpoint.body._gravity_rate)
                pairs = np.isin(averaged.kind[::2], ["outlier", "sensor-blip"]) & (t <= averaged.event[::2])
                for x in (observation, reported):
                    np.testing.assert_array_equal(x[::2][pairs], x[1::2][pairs])
                false = (averaged.kind == "outlier") & (averaged.event == t)
                self.assertTrue(np.all(actual[false] != reported[false]))
        self.assertEqual(seen_delays, {0, 1, 2, 3})

    def test_counterfactual_copies_share_the_queue_without_mutating_the_source(self):
        rng = np.random.default_rng(7324)
        endpoint, averaged = _matched(8648, 2, "contact")
        motors = endpoint.body.motors
        for t in range(11):
            command = scenes.proposals(rng, 16, motors, t)[:, 1]
            endpoint.step(command)
            averaged.step(command)
        self.assertTrue(np.any((averaged.kind == "outlier") & (averaged.event == 11)))
        options = scenes.proposals(rng, 16, motors, 11)
        rewards, obs, report, truth = generate.branch(averaged, options)
        self.assertEqual(averaged.time, 11)
        self.assertIsInstance(averaged.fork(np.array([1, 1])), integrated.Scene)
        np.testing.assert_array_equal(averaged.body._pending, endpoint.body._pending)
        for index in (0, 1, 11, 20):
            other = endpoint.fork(np.arange(16))
            x, r, first = _tick_scores(other, options[:, index])
            _, _, second = _tick_scores(other, options[:, index])
            np.testing.assert_array_equal(obs[:, index], x)
            np.testing.assert_array_equal(report[:, index], r)
            np.testing.assert_array_equal(truth[:, index], first)
            np.testing.assert_array_equal(rewards[:, index], (first + second) / 2)
        # A subsequent step of the real visitor still has its original delay queue.
        for x, y in zip(averaged.step(options[:, 1]), _tick_scores(endpoint, options[:, 1]), strict=True):
            np.testing.assert_array_equal(x, y)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_generator_pairs_menus_and_records_only_completed_feedback(self):
        import torch

        from lab.continual.adaptation import deployment, model
        from lab.continual.attention import scale

        torch.set_num_threads(1)
        net = deployment.configure(scale.model(411, model.BASE), "original")
        changed, count = 0, 0
        with torch.inference_mode():
            args = (net, 425, "mini", 2, 1, "cpu")
            for a, b in zip(generate.menus(*args), generate.menus(*args, factory=integrated.Scene), strict=True):
                for field in ("episode", "layout", "family", "visitor", "kind", "event", "delay", "step"):
                    np.testing.assert_array_equal(a[field], b[field])
                # A random visitor receives different rewards yet makes the same requests.
                same = a["visitor"] == 5
                self.assertTrue(same.any())
                np.testing.assert_array_equal(a["menu"][same, :, :3], b["menu"][same, :, :3])
                np.testing.assert_array_equal(a["history"][same, :, 6:], b["history"][same, :, 6:])
                self.assertTrue(np.any(a["history"][same, :, 1] != b["history"][same, :, 1]))
                np.testing.assert_array_equal(b["history"][:, :, 0].sum(1), np.minimum(16, b["step"]))
                self.assertTrue(np.all(b["rewards"][b["menu"][:, :, 0] == 0] == 0))
                changed += int(np.any(a["rewards"][same] != b["rewards"][same]))
                count += 1
        self.assertEqual((changed, count), (len(scenes.CUTS), len(scenes.CUTS)))
