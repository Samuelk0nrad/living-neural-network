"""What can be learned from simulator copies without changing the original visit?"""

import json
import unittest
from copy import deepcopy

import numpy as np

from lab.continual import replanning_audit as study
from lab.continual import replanning_results as results


class ReplanningTests(unittest.TestCase):
    def test_ties_prefer_live_then_first_within_tolerance(self):
        scores = np.array([0.3, 0.4, 0.4 - 5e-13, 0.4])
        self.assertEqual(study.winner(scores, 2), 2)
        self.assertEqual(study.winner(scores, 0), 1)
        self.assertEqual(study.winner(np.array([0.2, 0.2 + 2e-12]), 0), 1)

    def test_recorded_history_and_world_are_private_to_each_branch(self):
        seed = study.STARTS[0]
        body = study.world("rover", seed)
        model = study.load(study.PRIMARY)
        menus = study.menus(seed, body.motors)
        rewards, states = study.record(model, body, seed, menus)
        self.assertEqual(tuple(states), study.STEPS)
        self.assertEqual(float(rewards.mean()), study.reference()["rover", seed])
        t = study.STEPS[-1]
        saved, state, chosen = states[t]
        original, observation = deepcopy(state), saved.observation.copy()
        first, future = menus[t][chosen], menus[t + 1 : t + study.WINDOW]
        other = study.menus(seed + study.TAIL_OFFSET, body.motors)
        changed, _ = study.rollout(model, seed, saved, state, first, other[t + 1 : t + study.WINDOW])
        path, _ = study.rollout(model, seed, saved, state, first, future)
        np.testing.assert_array_equal(path, rewards[t : t + study.WINDOW])
        self.assertEqual(path[0], changed[0])
        self.assertFalse(np.array_equal(path[1:], changed[1:]))
        np.testing.assert_array_equal(saved.observation, observation)
        for actual, expected in zip(state, original, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_generated_visit_matches_stored_scores(self):
        raw = json.loads(study.SOURCE.read_text())
        record = next(r for r in raw["runs"] if r["body"] == "slide")
        self.assertEqual(study.trial("slide", record["seed"]), record)
        self.assertEqual(record["recorded"], study.reference()["slide", record["seed"]])
        with self.assertRaisesRegex(ValueError, "designated"):
            study.trial("slide", record["seed"], averaged=True)

    def test_two_controllers_and_every_state_are_required(self):
        raw = json.loads(study.SOURCE.read_text())
        scores, passed = results.summarize(raw)
        self.assertFalse(passed)
        self.assertEqual(results.report(scores, passed), results.OUTPUT.read_text())
        for model in ("341", "460"):
            rows = scores[15][model]
            self.assertEqual(rows["main"]["n"], 896)
            self.assertEqual(rows["generated"]["n"], 512)
            self.assertGreater(rows["main"]["short"], 0)
            self.assertLess(rows["generated"]["short"], 0)
            self.assertLess(rows["quad"]["crashes"], 0)
        first = raw["runs"][0]
        first["samples"][0]["checks"].pop("341")
        with self.assertRaisesRegex(ValueError, "continuation design"):
            results.rows(raw)
        first["recorded"] += 0.01
        with self.assertRaisesRegex(ValueError, "Original visit"):
            results.rows(raw)

    def test_first_actions_are_selected_before_scoring_on_independent_menus(self):
        raw = json.loads(study.AVERAGED_SOURCE.read_text())
        row = raw["runs"][0]
        name, seed = row["body"], row["seed"]
        model = study.load(study.PRIMARY)
        body = study.world(name, seed)
        draws = study.menus(seed, body.motors)
        rewards, states = study.record(model, body, seed, draws)
        extra = [study.menus(seed + n, body.motors) for n in study.EXTRA_OFFSETS]
        t = study.STEPS[0]
        other = study.menus(seed + study.TAIL_OFFSET * 5, body.motors)
        after = study.sample((model, study.load(study.SECOND)), seed, states[t], t, draws, other, rewards, extra)
        before = row["samples"][0]
        for field in ("held", "source", "choices"):
            self.assertEqual(before[field], after[field])
        self.assertNotEqual(before["checks"], after["checks"])
        self.assertEqual(len({0, study.TAIL_OFFSET, *study.EXTRA_OFFSETS}), 5)
        self.assertFalse(set(study.STARTS).intersection(study.AVERAGED_STARTS))
        source = before["source"]
        average = (np.asarray(source["15"]) + np.asarray(source["extra"]).sum(axis=0)) / 4
        self.assertEqual(before["choices"]["average"], study.winner(average, before["choices"]["live"]))
        before["choices"]["average"] = (before["choices"]["average"] + 1) % len(average)
        with self.assertRaisesRegex(ValueError, "Selected action"):
            results.validate_sample(before, t, averaged=True)

    def test_averaging_keeps_whole_visits_paired_across_bodies(self):
        raw = json.loads(study.AVERAGED_SOURCE.read_text())
        scores, passed = results.averaged_summary(raw)
        self.assertEqual(results.averaged_report(scores, passed), results.AVERAGED_OUTPUT.read_text())
        for model in ("460", "341"):
            group = scores[model]["generated"]
            independent = []
            for seed in study.AVERAGED_STARTS:
                changes = []
                for r in raw["runs"]:
                    if r["body"] in study.ring.FAMILIES and r["seed"] == seed:
                        for sample in r["samples"]:
                            actions = sample["choices"]
                            measured = sample["checks"][model]
                            changes.append(
                                measured[str(actions["average"])]["15"] - measured[str(actions["short"])]["15"]
                            )
                independent.append(float(np.mean(changes)))
            np.testing.assert_allclose(results.by_start(group["short"]), independent, atol=1e-14)
        raw["extra_offsets"][-1] = study.TAIL_OFFSET
        with self.assertRaisesRegex(ValueError, "Unexpected replanning"):
            results.averaged_summary(raw)
