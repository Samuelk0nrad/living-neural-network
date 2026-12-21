"""The offline audit must not affect a real decision or lose a pending command."""

import json
from copy import deepcopy
from functools import partial
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import (
    balanced,
    command_interval,
    control_selection,
    latency_selection,
    selection,
    timing_check,
)
from lab.continual import rover_diagnosis as study
from lab.continual.context import ContextAgent
from lab.continual.rover import Rover
from lab.worlds.base import closeness


class RoverDiagnosisTests(TestCase):
    def setUp(self):
        self.seed = latency_selection.seeds(340)[0]

    def test_branches_retain_momentum_and_pending_action_without_mutating_the_prefix(self):
        menu = np.array([[0, 0], [1, -0.5], [-1, 0.5]])
        for ticks in (4, 5):
            for delayed in (False, True):
                body = Rover(self.seed)
                if delayed:
                    body = timing_check.Delay(body)
                body.step(np.array([0.75, 0.6]), ticks=ticks)
                before = deepcopy(body)
                positions, rewards, headings = study.branches(body, menu, ticks)
                np.testing.assert_array_equal(body.observation, before.observation)
                np.testing.assert_array_equal(study.rover(body)._speed, study.rover(before)._speed)
                if delayed:
                    np.testing.assert_array_equal(body.pending, before.pending)
                self.assertFalse(np.array_equal(positions[0, 0], before.observation))
                for i, proposal in enumerate(menu):
                    trial = deepcopy(before)
                    for j in range(20 // ticks):
                        gain = trial.step(proposal if j < 2 else menu[0], ticks=ticks)
                        self.assertEqual(gain, rewards[i, j])
                        if j < 2:
                            np.testing.assert_array_equal(trial.observation, positions[i, j])
                        if j == 1:
                            self.assertEqual(study.rover(trial)._heading, headings[i])

    def test_heading_groups_respect_reverse_drive_and_rotation_sign(self):
        body = Rover(self.seed)
        body._target[:] = [1, 0]
        body._heading = np.pi
        body._speed[:] = -0.4
        state = study.geometry(body)
        self.assertAlmostEqual(state["approach"], 0.4)
        self.assertAlmostEqual(state["alignment"], -1)
        body._heading = np.pi / 4
        body._speed[:] = [0.2, -0.2]
        self.assertGreater(study.geometry(body)["turn"], 0)
        body._speed[:] *= -1
        self.assertLess(study.geometry(body)["turn"], 0)
        x = np.array([[[0.0, 0.0], [0.3, 0.4]], [[0.4, 0], [0.0, 0.4]]])
        np.testing.assert_allclose(study.endpoint_score(x), [(1 + closeness(0.5, 0.4)) / 2, closeness(0.4, 0.4)])

    def test_record_and_audit_replay_the_controller_with_no_feedback_from_alternatives(self):
        for case, (_, ticks, variant, mode) in study.CASES.items():
            net = selection.configure(balanced.BalancedProbe(340, "motion", True, width=8), variant)
            weights = [w.copy() for w in net.weights]
            body = timing_check.Delay(Rover(self.seed))
            expected = command_interval.visit(
                net,
                deepcopy(body),
                self.seed,
                ticks,
                "budget",
                transform=partial(control_selection.transform, mode=mode),
            )
            with patch.object(study, "branches", side_effect=AssertionError):
                snapshots, rewards = study.record(net, body, self.seed, ticks, mode)
            self.assertEqual(expected["mean"], rewards.mean())
            self.assertEqual(sum(len(s[4]) for s in snapshots), 5000)
            for i in [0, 7, len(snapshots) - 1]:
                saved, past, memory, before, menu, action, _ = snapshots[i]
                agent = ContextAgent(net, "frozen", self.seed)
                agent.connect(len(before), 2)
                agent.past, agent.memory = past.copy(), memory.copy()
                expected_scores = agent.forecasts(before, menu, horizon=2)
                _, scores, _ = study.predict(net, past, memory, before, menu)
                np.testing.assert_array_equal(scores, expected_scores)
                np.testing.assert_array_equal(menu[scores.sum(axis=1).argmax()], action)
                original = deepcopy(saved)
                row = study.audit(net, net, snapshots[i], rewards[i], ticks)
                self.assertEqual(row["gap"], row["paired_gap"])
                self.assertGreaterEqual(row["predicted_gain"], 0)
                self.assertGreaterEqual(row["gap"] + row["gain"], -1e-12)
                if case == "original":
                    self.assertEqual(row["unscaled_gain"], 0.0)
                np.testing.assert_array_equal(original.observation, saved.observation)
                np.testing.assert_array_equal(original.pending, saved.pending)
                with self.assertRaises(RuntimeError):
                    study.audit(net, net, snapshots[i], rewards[i] + 1, ticks)
            for before, after in zip(weights, net.weights, strict=True):
                np.testing.assert_array_equal(before, after)

    def test_reject_other_fits_delays_or_absent_neutral_before_branching(self):
        with patch.object(study.demo, "load", side_effect=AssertionError):
            invalid = [(339, "candidate", "trials"), (346, "original", "trials"), (340, "candidate", "long")]
            for key in invalid:
                with self.assertRaises(ValueError):
                    study.measure((*key, study.ARCHIVES))
        with self.assertRaises(ValueError):
            study.branches(Rover(self.seed), np.ones((3, 2)), 4)

    def test_saved_visits_have_complete_profiles_and_real_selection_means(self):
        report = json.loads(study.OUTPUT.read_text())
        self.assertEqual(study.OUTPUT.read_bytes(), study.proposal_sampling.encode(report))
        source = json.loads(study.REFERENCE.read_text())
        for condition in study.CONDITIONS:
            for case, (_, ticks, _, _) in study.CASES.items():
                key = "original" if case == "original" else study.control_check.CHOSEN
                rows = [r for r in source["runs"] if r["case"] == key]
                result = report[condition][case]
                self.assertEqual([x["init"] for x in result["fits"]], list(selection.INITS))
                self.assertEqual(result["visits"], len(selection.INITS) * selection.LIVES)
                self.assertLessEqual(result["side_before_s"], result["first_s"])
                expected = [r["mean"] for row in rows for r in row[condition] if r["body"] == "rover"]
                profiles = result["profiles"]
                self.assertAlmostEqual(profiles["all"]["reward"], np.mean(expected))
                self.assertEqual(profiles["all"]["n"] * ticks, len(expected) * command_interval.DURATION)
                self.assertEqual(profiles["outside"]["n"] + profiles["near"]["n"], profiles["all"]["n"])
                for first, second in [("sideways", "aligned"), ("slow", "moving")]:
                    self.assertEqual(profiles[first]["n"] + profiles[second]["n"], profiles["outside"]["n"])
                for group in profiles.values():
                    self.assertLessEqual(group["below_zero_command"], group["active"])
                    self.assertLessEqual(group["active"], group["n"])
                    self.assertGreaterEqual(group["gap"], 0)
