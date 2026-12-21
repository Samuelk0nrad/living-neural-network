"""Use synthetic paths, untrained predictors and constructed choices only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.attention import command_audit, scale
from lab.continual.attention import twin_audit as study
from lab.continual.attention import twin_audit_results as results
from lab.continual.context import ContextAgent
from lab.continual.goals import _score


class TwinAuditTests(unittest.TestCase):
    def test_matched_histories_menus_and_measured_rewards(self):
        groups = ((0, 0, 0), (3, 1, 0), (3, 1, 40))
        with patch.object(study, "GROUPS", groups):
            paths = list(study.visits(18))
        self.assertEqual(len(paths), 24)
        self.assertEqual(paths[0].histories.shape, (2, 32))
        self.assertEqual(paths[8].histories.shape, (3, 32))
        for i in range(8):
            ordinary, delayed = paths[8 + i], paths[16 + i]
            np.testing.assert_array_equal(ordinary.readings[0], delayed.readings[0])
            np.testing.assert_array_equal(ordinary.actions, delayed.actions)
            np.testing.assert_array_equal(ordinary.menu, delayed.menu)
            self.assertFalse(np.array_equal(ordinary.outcomes, delayed.outcomes))
        path, _, _, outcomes, goals, order = next(command_audit.states(18, 3, 1, "uniform", 40))
        example = paths[16]
        np.testing.assert_array_equal(example.readings, path[:, order])
        np.testing.assert_array_equal(example.outcomes, outcomes[..., order])
        target = goals["independent"]
        for j, goal in enumerate((target, -target)):
            np.testing.assert_array_equal(example.histories[j], _score(path[1:], goal))
            np.testing.assert_array_equal(example.values[j], _score(outcomes, goal).mean(1))
        matches = []
        for a in range(6):
            for b in range(6):
                if np.array_equal(example.histories[2], _score(path[1:, [a, b]], target)):
                    matches.append((a, b))
                    np.testing.assert_array_equal(example.values[2], _score(outcomes[..., [a, b]], target).mean(1))
        self.assertEqual(len(matches), 1)
        a, b = matches[0]
        self.assertTrue(a != b and {a, b} != {0, 1})

    def test_causal_predictions_match_live_choices_and_exclude_future_readings(self):
        with patch.object(study, "GROUPS", ((2, 2, 40),)):
            visit = next(study.visits(23))
        for mode in scale.MODES:
            net = scale.model(7, "small-" + mode)
            net.window, net.held, net.reward_window, net.penalty = 16, 2, 18, 0.001
            actual = study.choose(net, visit)
            changed = visit._replace(outcomes=visit.outcomes * 0, values=visit.values * 0)
            offline = study.choose(net, changed)
            for i, history in enumerate(visit.histories):
                agent = ContextAgent(net, "frozen", 0)
                agent.connect(5, 3)
                before = np.append(visit.readings[0], 0)
                for action, x, reward in zip(visit.actions, visit.readings[1:], history, strict=True):
                    after = np.append(x, reward)
                    agent.observe(action, after - before, before=before)
                    before = after
                selected = agent.forecasts(before, visit.menu, horizon=2).mean(1).argmax()
                self.assertEqual(actual[i][0], selected)
                self.assertEqual(offline[i][0], selected)
                fit = net.adjust(agent.memory, agent.past)
                expected = net.score(visit.outcomes.reshape(-1, 4), fit).reshape(-1, 2).mean(1)
                self.assertEqual(actual[i][1], expected.argmax())

    def test_exchange_scoring_and_overlapping_best_sets(self):
        values = np.array([[1, 0, 0.5], [0, 0.5, 1]])
        decisions = np.array([[[0, 1], [2, 1]], [[2, 2], [0, 0]]])
        result = results.metrics(values, decisions)
        np.testing.assert_array_equal(result["matched"], [0, 0.75])
        np.testing.assert_array_equal(result["exchanged"], [0.75, 0])
        np.testing.assert_array_equal(result["endpoint"], [0.75, 0.75])
        np.testing.assert_array_equal(result["endpoint_original"], [1, 0.5])
        np.testing.assert_array_equal(result["endpoint_alternate"], [0.5, 1])
        np.testing.assert_array_equal(result["endpoint_exchanged"], [0.75, 0])
        self.assertTrue(result["disjoint"])
        values[0, 2] = 1
        self.assertFalse(results.metrics(values, decisions)["disjoint"])

    def test_cache_uses_the_same_checkpoint_and_panel(self):
        visit = next(study.visits(17))
        fit = {"sha256": "a" * 64, "data": "b" * 64}
        with (
            TemporaryDirectory() as output,
            patch.object(study, "panel", return_value=([visit], "c" * 64)),
            patch.object(study.physics_study, "read_fit", return_value=fit),
            patch.object(scale, "load") as load,
            patch.object(study, "choose", return_value=[[0, 0], [1, 2]]),
        ):
            folder = Path(output)
            args = (*study.KEYS[0], folder, folder, folder, False, "c" * 64)
            first = study.measure(*args)
            self.assertEqual(first, study.measure(*args))
            load.assert_called_once()
            fit["sha256"] = "d" * 64
            with self.assertRaises(ValueError):
                study.measure(*args)

    def test_archive_shape_integrity_matching_and_report(self):
        values = []
        for layout, _, _ in study.GROUPS:
            for i in range(8):
                width = 19 + 2 * (i % 2)
                values.append([[1] + [0] * (width - 1)] * (2 if layout < 2 else 3))
        choices = [[[0, 0] for _ in menu] for menu in values]
        training = [{"case": k, "init": i, "sha256": f"{j:064x}"} for j, (k, i) in enumerate(study.KEYS)]
        runs = [{**fit, "panel": "f" * 64, "choices": choices} for fit in training]
        raw = json.loads(json.dumps({**study.settings(), "panel": "f" * 64, "runs": runs, "values": values}))
        self.assertEqual(len(runs), 90)
        summary = results.summarize(raw, training)
        self.assertEqual([row["count"] for row in summary.values()], [256, 128, 128])
        self.assertIn("Source on four and six sensors", results.report(raw, training))
        # A lower source loss on exactly one architecture should affect just
        # the source summary. One contrast beats both, the other two tie.
        source = summary["Source on four and six sensors"]["fits"]["matched"]
        source[study.CASES.index("base-small-attention")] = 0.2
        source[study.CASES.index("source-labels-small-attention")] = 0.1
        self.assertIn("| 1/3 | 1/3 |", results.overview(summary))
        # A gain on the alternate objective must not count as a gain on position.
        fits = summary["Source on four and six sensors"]["fits"]
        fits["alternate"][study.CASES.index("base-small-attention")] = 0.3
        fits["original"][study.CASES.index("source-labels-small-signed")] = 0.15
        split = results.source_breakdown(raw, summary)
        self.assertIn("Predicted | Original | 0.00000 | 0.05000 | 0.00000 | 0/18 | 0/18", split)
        self.assertIn("Predicted | Alternate | 0.10000 | 0.00000 | 0.00000 | 6/18 | 6/18", split)
        with self.assertRaises(ValueError):
            results.validate(raw, training + training[:1])
        raw["runs"][0]["choices"][0][0][0] = 19
        with self.assertRaises(ValueError):
            results.validate(raw, training)
        raw["runs"][0]["choices"][0][0][0] = 0
        raw["runs"][-1]["sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            results.validate(raw, training)
