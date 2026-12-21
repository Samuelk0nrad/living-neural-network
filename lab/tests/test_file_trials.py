"""Prevent training-fit averages and individual live files from being confused."""

import copy
import json
import unittest

import numpy as np

from lab.continual import file_results as results
from lab.continual import file_trials as study
from lab.continual import screen, selection
from lab.watch.experiment import MODELS, Experiment, menu


class FileTrials(unittest.TestCase):
    def test_select_only_on_common_starts_and_archive_exact_weights(self):
        data = json.loads(study.SOURCE.read_text())
        chosen, scores, _ = results.choose(data)
        self.assertEqual(chosen, 341)
        self.assertEqual(results.choice_report(data), results.CHOICE.read_text())
        self.assertEqual(MODELS["selected"].path, study.FOLDER / study.FILES[chosen][0])
        self.assertEqual(
            study.fingerprint(MODELS["selected"].path), next(r["sha256"] for r in data["runs"] if r["init"] == chosen)
        )
        self.assertTrue(set(study.DEVELOPMENT).isdisjoint(study.FRESH))
        self.assertEqual(len(study.DEVELOPMENT), 16)
        self.assertEqual(len(study.FRESH), 96)
        for name in study.motion_check.BODIES[len(screen.BODIES) :]:
            self.assertNotIn(name, scores[chosen])
        for seed, init, selected in [(61000, 341, 341), (62000, 341, None), (62000, 343, 341), (62000, 460, 380)]:
            with self.assertRaises(ValueError):
                study.measure(seed, init, None, selected)

    def test_rank_uses_minimum_gain_then_average_and_then_lower_seed(self):
        values = {i: {"main": 0.1, "delayed": -0.5} for i in (*selection.INITS, study.CURRENT)}
        self.assertEqual(results.rank(values), 340)
        values[341] = {"main": 0.18, "delayed": -0.42}
        values[342] = {"main": 0.99, "delayed": -0.50}
        self.assertEqual(results.rank(values), 341)
        values[343] = {"main": 0.18, "delayed": -0.21}
        self.assertEqual(results.rank(values), 343)
        values[344] = dict(values[343])
        self.assertEqual(results.rank(values), 343)

    def test_protocol_rejects_mismatches(self):
        raw = json.loads(study.SOURCE.read_text())
        for change in (
            lambda x: x["runs"].pop(),
            lambda x: x["runs"][0].update(sha256="0" * 64),
            lambda x: x["runs"][0]["moving"].update(seed=62000),
            lambda x: x["runs"][0]["delayed"][0].update(proposals=4999),
            lambda x: x["runs"][0]["trials"][0].update(mean=float("nan")),
            lambda x: x["runs"][0]["goals"][0].update(family="other"),
        ):
            data = copy.deepcopy(raw)
            change(data)
            with self.assertRaises(ValueError):
                results.choose(data)

    def test_removing_one_body_and_guard_scores(self):
        good = {name: {"high": 0.1} for name in (*study.motion_check.BODIES, *results.GOALS)}
        good.update(
            {key: {"low": 0.01, "omissions": dict.fromkeys(screen.BODIES, 0.01)} for key in ("main", "delayed")}
        )
        baseline = [1, 2, 3]
        self.assertTrue(results.decision(good, baseline, baseline)["promote"])
        self.assertFalse(results.decision(good, [0, 3, 2], baseline)["promote"])
        for change in (
            lambda x: x["delayed"].update(low=0),
            lambda x: x["main"]["omissions"].update(rover=-0.01),
            lambda x: x["wheel"].update(high=-0.051),
            lambda x: x["moving_benefit"].update(high=-0.051),
        ):
            data = copy.deepcopy(good)
            change(data)
            self.assertFalse(results.decision(data, baseline, baseline)["promote"])

    def test_independent_file_measurements_match_rendered_scores_and_intervals(self):
        data = json.loads(study.CONFIRMATION.read_text())
        summary = results.summarize(data, 341)
        self.assertEqual(results.report(summary), results.OUTPUT.read_text())
        dashboard = results.dashboard()
        self.assertEqual(dashboard["decision"], summary["decision"])
        draws = np.random.default_rng(617).integers(96, size=(20000, 96))
        for label, init in (("candidate", 460), ("immediate", 380)):
            for field, key in (("trials", "main"), ("delayed", "delayed")):

                def impacts(i, field=field):
                    return np.array(
                        [
                            [t["mean"] for t in r[field] if t["body"] in screen.BODIES]
                            for r in data["runs"]
                            if r["init"] == i
                        ]
                    )

                differences = impacts(341) - impacts(init)
                stats = dashboard["comparisons"][label][key]
                self.assertEqual(differences.shape, (96, 7))
                self.assertAlmostEqual(stats["gain"], differences.mean())
                self.assertEqual(stats["wins"], (differences > 0).sum())
                self.assertAlmostEqual(stats["low"], np.quantile(differences.mean(axis=1)[draws].mean(axis=1), 0.025))
                for j, name in enumerate(screen.BODIES):
                    self.assertAlmostEqual(stats["omissions"][name], np.delete(differences, j, axis=1).mean())

    def test_live_models_actually_reproduce_published_visits(self):
        raw = json.loads(study.CONFIRMATION.read_text())
        start = study.FRESH[0]
        for body, label, init, delay in (("rover", "candidate", 460, 0), ("wheel", "immediate", 380, 40)):
            self.assertIn(label, menu()["models"]["selected"]["frozen"])
            experiment = Experiment(model="selected", reference=label, body=body, seed=start, delay=delay)
            for _ in range(250):
                actual = experiment.step()
            for field, i in (("model", 341), ("reference", init)):
                row = next(r for r in raw["runs"] if (r["seed"], r["init"]) == (start, i))
                expected = next(t for t in row["delayed" if delay else "trials"] if t["body"] == body)
                for k in ("mean", "late", "early", "crashes"):
                    self.assertAlmostEqual(actual[field][k], expected[k], places=14)
