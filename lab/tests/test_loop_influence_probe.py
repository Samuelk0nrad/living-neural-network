"""Interventions on real simulator states and anonymous motor histories."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import influence_probe as probe
from lab.continual.loop import policy
from lab.continual.loop.rhythm import Rhythm
from lab.tests.test_loop_ablation import weights


class InfluenceProbe(TestCase):
    seeds = (2202900, 2202901)

    def test_signed_remap_changes_only_old_commands_and_reproduces_native_physics(self):
        for name in ("arm", "arm3"):
            worlds, mapping, tape = probe.trajectory(name, self.seeds, 8)
            m = mapping.shape[1]
            old = np.stack([probe.old_wiring(m, seed) for seed in self.seeds])
            changed = tape.suffix(2, old)
            np.testing.assert_array_equal(changed.sent[-4:], tape.sent[-4:])
            self.assertFalse(np.array_equal(changed.sent[:-4], tape.sent[:-4]))
            np.testing.assert_array_equal(tape.sent[-2:], 0)
            for key in ("x", "noise", "reward"):
                np.testing.assert_array_equal(getattr(tape, key), getattr(changed, key))
                np.testing.assert_array_equal(getattr(tape.suffix(2), key), getattr(changed, key)[-5:])
            for k, seed in enumerate(self.seeds):
                w = motion_check.body("arm", seed)
                for t, u in enumerate(changed.sent[:, k]):
                    issued = u @ old[k].T if t < 6 else u
                    reward = w.step(issued @ mapping[k], ticks=2)
                    np.testing.assert_array_equal(w.observation, tape.x[t + 1, k])
                    self.assertEqual(reward, tape.reward[t + 1, k])
                np.testing.assert_array_equal(w.observation, worlds[k].observation)

    def test_all_queries_committed_before_forks_and_foreign_outcomes_stay_private(self):
        events = []
        forecast, forks = policy.Stream.forecast, probe.forks

        def ask(reader, command):
            events.append("forecast")
            return forecast(reader, command)

        def measure(*args):
            events.append("forks")
            return -forks(*args)

        def run():
            return probe.collect("polar", [weights()], self.seeds, (0, 2, 4))

        expected = run()
        with patch.object(policy.Stream, "forecast", ask), patch.object(probe, "forks", measure):
            changed = run()
        self.assertEqual(events, ["forecast"] * (2 * 3 * 9) + ["forks"])
        np.testing.assert_array_equal(changed["prediction"], expected["prediction"])
        np.testing.assert_array_equal(changed["measured"], -expected["measured"])
        np.testing.assert_array_equal(expected["prediction"][0, -1], expected["prediction"][1, -1])
        np.testing.assert_array_equal(expected["prediction"][0, 0, 1], 0)
        json.dumps(probe.summarize(expected, ["net", "linear"]), allow_nan=False)

    def test_single_and_combined_queries_reproduce_exact_independent_world_steps(self):
        worlds, mapping, _ = probe.trajectory("arm3", self.seeds, 6)
        commands = probe.queries(3)
        self.assertEqual(len(commands), 15)
        self.assertTrue(np.all(np.abs(commands @ mapping[0]) <= 1))
        before = worlds[0].observation.copy()
        expected = []
        for u in commands:
            world = deepcopy(worlds[0])
            world.step(u @ mapping[0], ticks=2)
            expected.append(world.observation)
        observed = probe.forks(worlds, mapping, commands)
        np.testing.assert_array_equal(observed[0], np.array(expected) - expected[0])
        np.testing.assert_array_equal(worlds[0].observation, before)

    def test_local_queries_use_the_unmodified_full_rate_policy_and_clip_at_the_limits(self):
        net = weights()
        data = probe.acting("polar", net, self.seeds, length=8)
        world = motion_check.body("polar", self.seeds[0])
        driver = Rhythm(net, 4, 2, self.seeds[:1])
        feedback = np.zeros(1)
        for _ in range(4):
            first = driver.start([world.observation], feedback, requests=[True])
            early = world.step(first[0], ticks=2)
            second = driver.middle([world.observation], [early])
            _, feedback = driver.complete(np.array([world.step(second[0], ticks=2)]))
        proposal = driver.start([world.observation], feedback, requests=[True])[0]
        np.testing.assert_array_equal(data["proposal"][0], proposal)
        commands = np.clip(proposal + 0.1 * np.sign(data["commands"]), -1, 1)
        predicted, actual = [], []
        for q in commands:
            predicted.append(driver.agent.forecast(q[None])[0][0].astype(float))
            copy = deepcopy(world)
            copy.step(q, ticks=2)
            actual.append(copy.observation)
        np.testing.assert_array_equal(data["prediction"][1, 0, 0, 0], np.array(predicted) - predicted[0])
        np.testing.assert_array_equal(data["measured"][1, 0], np.array(actual) - actual[0])

    def test_linear_control_recovers_known_couplings_and_uses_no_future_movement(self):
        rng = np.random.default_rng(42)
        u = rng.uniform(-1, 1, (64, 2, 3)).astype(np.float32)
        matrix = np.array([[0.5, 0.1], [0.0, -0.5], [0.15, 0.3]])
        dx = np.zeros((65, 2, 2))
        for t, command in enumerate(u):
            dx[t + 1] = 0.6 * dx[t] + command @ matrix
        tape = probe.History(dx.cumsum(0), np.zeros((65, 2)), u, np.zeros((65, 2, 3)))
        commands = probe.queries(3)
        estimate = probe.linear(tape, commands)
        for row in estimate:
            np.testing.assert_allclose(row, commands @ matrix, atol=0.005)

    def test_direction_rank_gain_and_non_additivity_have_separate_nulls(self):
        q = probe.queries(2)
        truth = (q.astype(float) @ np.array([[2, 0.2], [1, -3]]))[None]
        exact = probe.metrics(truth, truth, q)
        self.assertEqual(exact["rank"], 1)
        self.assertEqual(exact["secondary_sign"], 1)
        self.assertLess(exact["physical_interaction"], 1e-14)
        self.assertEqual(exact["joint"]["skill"], 1)
        wrong = probe.metrics(-truth, truth, q)
        self.assertEqual(wrong["rank"], 1)
        self.assertEqual(wrong["single"]["sign"], 0)
        self.assertEqual(wrong["single"]["skill"], -3)
        zero = probe.metrics(np.zeros_like(truth), truth, q)
        self.assertEqual(zero["rank"], 0.5)
        self.assertEqual(zero["single"]["sign"], 0.5)
        self.assertIsNone(zero["single"]["cosine"])
        self.assertEqual(zero["single"]["skill"], 0)
        coupled = truth.copy()
        coupled[0, -1] += 0.25
        self.assertGreater(probe.metrics(truth, coupled, q)["physical_interaction"], 0)
        self.assertIsNone(probe.direction(truth, np.zeros_like(truth)))
        with self.assertRaises(ValueError):
            probe.scores(truth, np.full_like(truth, np.inf))

    def test_paired_sign_estimate_resamples_whole_starts_and_excludes_linear_control(self):
        data = probe.collect("tanks", [weights(), weights(10)], self.seeds, (0, 8))
        y = data["measured"]
        data["prediction"][1, 0] = -y
        data["prediction"][1, 1] = y
        data["prediction"][1, 1, 1] = 0
        data["prediction"][1, 1, 2] = -y
        estimate = probe.sign_gain(data)
        for value in estimate.values():
            self.assertAlmostEqual(value, 0.75)
        y.fill(0)
        self.assertIsNone(probe.sign_gain(data))

    def test_invalid_histories_or_bodies_cannot_enter_the_probe(self):
        for lengths in [(2, 4), (0, 1), (0, 2, 2), (0, 4, 2)]:
            with self.assertRaises(ValueError):
                probe.collect("arm", [weights()], self.seeds, lengths)
        with self.assertRaises(ValueError):
            probe.acting("polar", weights(), self.seeds, length=3)
        with self.assertRaises(ValueError):
            probe.acting("unknown", weights(), self.seeds)
        with self.assertRaises(ValueError):
            probe.collect("rover", [weights()], self.seeds * 2)
