"""A simulator fork must never train, steer or advance the observed controller."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, candidates, demo
from lab.continual.context import ContextAgent
from lab.continual.lifetime import STEPS, schedule
from lab.continual.rover import Rover
from lab.continual.wired import Wired
from lab.transfer.heldout import Trial


class CandidateTests(unittest.TestCase):
    def test_exact_fresh_branches_with_pending_actions_and_motor_reversal(self):
        proposals = np.array([[0.2, -0.5], [0.0, 0.0], [0.1, 0.9], [0.2, -0.5]])
        original = proposals.copy()
        for body in (Wired("arm", 731), Rover(731, delayed=True), Trial("delayed_arm", 731)):
            body.step(np.array([-0.4, 0.2]))
            untouched = deepcopy(body)
            for reverse in (False, True):
                with self.subTest(kind=type(body).__name__, reverse=reverse):
                    actual = candidates.evaluate_candidates(body, proposals, reverse=reverse)
                    self.assertEqual(actual.shape, (4, 2))
                    for i, proposal in enumerate(original):
                        fork = deepcopy(untouched)
                        command = -proposal if reverse else proposal
                        expected = [fork.step(command), fork.step(command)]
                        np.testing.assert_array_equal(actual[i], expected)
                    np.testing.assert_array_equal(actual[0], actual[-1])
                    np.testing.assert_array_equal(body.observation, untouched.observation)
                    np.testing.assert_array_equal(proposals, original)
            for command in original:
                self.assertEqual(body.step(command), untouched.step(command))
                np.testing.assert_array_equal(body.observation, untouched.observation)

    def test_forks_preserve_world_events_and_random_streams(self):
        body = Wired("tracker", 984)
        twin = deepcopy(body)
        proposals = schedule(999, 0, body.motors, STEPS, grid=False)[23][2]
        proposals.setflags(write=False)
        outcomes = candidates.evaluate_candidates(body, proposals)
        reverse_order = candidates.evaluate_candidates(body, proposals[::-1])
        np.testing.assert_array_equal(outcomes, reverse_order[::-1])
        for _, command, _ in schedule(888, 0, body.motors, STEPS, grid=False):
            self.assertEqual(body.step(command), twin.step(command))
            np.testing.assert_array_equal(body.observation, twin.observation)

    def test_rejects_malformed_proposals_before_advancing_a_branch(self):
        body = Wired("cartpole", 404)
        malformed = [[], [0.1, 0.2], np.zeros((0, 1)), [[1, 2]], [[np.inf]], [[np.nan]]]
        with patch.object(candidates, "deepcopy", side_effect=AssertionError):
            for proposals in malformed:
                with self.subTest(proposals=proposals), self.assertRaises(ValueError):
                    candidates.evaluate_candidates(body, proposals)

    def test_fixed_ranks_across_all_interfaces_and_seeds(self):
        for seed in range(41000, 41024):
            chosen = []
            for motors in (1, 2, 4):
                draws = schedule(seed, 0, motors, STEPS, grid=False)
                sample = candidates.sample_steps(draws)
                plans = [i for i, (explore, _, _) in enumerate(draws) if not explore]
                ranks = [plans.index(i) for i in sorted(sample)]
                self.assertEqual((ranks[0], ranks[-1]), (0, len(plans) - 1))
                self.assertEqual(len(ranks), 12)
                self.assertLessEqual(np.ptp(np.diff(ranks)), 1)
                chosen.append(sample)
            self.assertEqual(chosen[0], chosen[1])
            self.assertEqual(chosen[0], chosen[2])
        with self.assertRaises(ValueError):
            candidates.sample_steps(draws[:11])

    def test_actual_rewards_drive_summary_and_ties_count_as_best(self):
        rows = [
            {"chosen": 2, "measured": 1, "actual": [0.0, 0.5, -0.5], "predicted": [0.0, 0.0, 0.5]},
            {"chosen": 0, "measured": 2, "actual": [-1.0, -1.0, -1.0], "predicted": [-1.0, -1.0, -1.0]},
        ]
        result = candidates.summarize(rows)
        self.assertIsNone(candidates.summarize([]))
        self.assertEqual(result["chosen"], -0.75)
        self.assertEqual(result["measured"], -0.25)
        self.assertEqual(result["zero"], -0.5)
        self.assertEqual(result["random"], -0.5)
        self.assertEqual(result["best"], -0.25)
        self.assertEqual(result["regret"], 0.5)
        self.assertEqual(result["exact"], 0.5)
        self.assertEqual(result["tied"], 0.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(1.25 / 6))

    def test_rescoring_uses_only_precommand_evidence_and_never_touches_agent_state(self):
        body = Wired("arm", 27100)
        agent = ContextAgent(demo.load(centered=True), "frozen", 27100)
        before = np.append(body.observation, 0)
        agent.connect(len(before), body.motors)
        for explore, command, proposals in schedule(27100, 0, body.motors, STEPS, grid=False):
            if not explore:
                break
            reward = body.step(command)
            after = np.append(body.observation, reward)
            agent.observe(command, after - before, before=before)
            before = after
        command = agent.choose(before, proposals, horizon=2)
        adjustment = agent.model.adjust(agent.memory, agent.past)
        memory, past, seen = agent.memory.copy(), agent.past.copy(), agent.learning.seen
        row, expected = candidates.inspect_plan(body, agent, before, proposals, command, seen + 1)
        for i, proposal in enumerate(proposals):
            fork = deepcopy(body)
            outcomes, measured = [], []
            for _ in range(2):
                outcomes.append(fork.step(proposal))
                measured.append(agent.model.score(fork.observation[None], adjustment)[0])
            self.assertEqual(row["actual"][i], np.mean(outcomes))
            self.assertAlmostEqual(row["rescored"][i], np.mean(measured), places=12)
        self.assertEqual(body.step(command), expected)
        np.testing.assert_array_equal(agent.memory, memory)
        np.testing.assert_array_equal(agent.past, past)
        self.assertEqual(agent.learning.seen, seen)

    def test_observed_controller_matches_every_original_command_and_score(self):
        model = demo.load(centered=True)
        weights = [w.copy() for w in model.weights]

        def capture(body, commands):
            original = Wired.step

            def log_step(observed, command):
                if observed is body:
                    commands.append(command.copy())
                return original(observed, command)

            return patch.object(Wired, "step", log_step)

        for name in ("tracker", "raw_drone"):
            with self.subTest(name=name):
                body = Wired(name, 27100)
                expected, actual = [], []
                with capture(body, expected):
                    baseline = balanced.visit(model, body, 27100)
                watch = Wired(name, 27100)
                with patch.object(candidates, "Wired", return_value=watch), capture(watch, actual):
                    result = candidates.trial(model, name, 27100)
                self.assertEqual(len(actual), STEPS)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(body.observation, watch.observation)
                for key in ("mean", "early", "late", "crashes"):
                    self.assertEqual(baseline[key], result[key])
                self.assertEqual(result["plans"], baseline["gain"]["plans"])
                self.assertEqual(result["all"]["n"], 12)
                draws = schedule(27100, 0, watch.motors, STEPS, grid=False)
                for sample in result["samples"]:
                    i = sample["step"] - 1
                    self.assertFalse(draws[i][0])
                    self.assertEqual(len(sample["actual"]), 25)
                    self.assertEqual(sample["chosen"], np.argmax(sample["predicted"]))
                    self.assertEqual(sample["measured"], np.argmax(sample["rescored"]))
                    np.testing.assert_array_equal(actual[i], draws[i][2][sample["chosen"]])
        for before, after in zip(weights, model.weights, strict=True):
            np.testing.assert_array_equal(before, after)
