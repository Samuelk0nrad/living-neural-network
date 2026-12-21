"""Audit the fixed-file screen without using any confirmation starts."""

import json
import unittest
from copy import deepcopy
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import file_trials
from lab.continual.attention import checkpoint_choice as choice
from lab.continual.attention import checkpoints as study


class CheckpointTests(unittest.TestCase):
    def test_exact_conditions_and_measurement_order(self):
        self.assertEqual(study.SEEDS, tuple(range(88000, 88016)))
        self.assertEqual(tuple(study.FILES), (*range(340, 346), *range(460, 472), *range(480, 492), *range(520, 532)))
        self.assertEqual(study.BODIES, ("polar", "arm", "raw_drone", "cartpole", "tracker", "quad", "rover"))
        self.assertEqual(study.FAILURES, ("raw_drone", "cartpole", "quad"))
        self.assertEqual(study.RULES, ("fixed8", "adaptive"))
        self.assertEqual(study.TIMINGS, ("trials", "delayed"))
        seen = []

        def trial(net, body, name, seed, timing, ticks, *, transform):
            self.assertEqual(body, (name, seed))
            self.assertEqual((net.history, net.penalty, ticks), (8, 0.001, 4))
            seen.append((net.reward_window, timing, name, seed))
            vectors = np.array([[0, 0], [0.5, -0.25], [-0.5, 0.25]])
            np.testing.assert_array_equal(transform(vectors), vectors / 2)
            count = study.FAILURES.index(name) + 1 if name in study.FAILURES else 0
            return {"mean": len(seen) / 100, "crashes": count, "decisions": 250, "proposals": 5000}

        path = file_trials.FOLDER / "ends-4-341.npz"
        digest = file_trials.fingerprint(path)
        with (
            patch.object(study, "source", return_value=path),
            patch.object(study.screen, "body", side_effect=lambda *args: args),
            patch.object(study.latency_check, "rollout", trial),
        ):
            row = study.measure(341, 88000, digest)
            for args in ((342, 87999, digest), (350, 88000, digest), (341, 88000, "0" * 64)):
                with self.assertRaises(ValueError):
                    study.measure(*args)
        self.assertEqual(seen, list(product((8, 18), study.TIMINGS, study.BODIES, (88000,))))
        for i, j in product(range(2), range(2)):
            scores, failures = row["pair"][i][j]
            self.assertEqual(scores, [(14 * i + 7 * j + k + 1) / 100 for k in range(7)])
            self.assertEqual(failures, [1, 2, 3])

    def test_all_tiebreaks_and_strict_nomination(self):
        def row(a, b, failures=(1, 1, 1)):
            return {"mean": np.array([a, b]), "failures": np.array([failures, (0, 0, 0)])}

        rows = {choice.REFERENCE: row(0, 0), choice.DEFAULT: row(-0.2, -0.2), (342, "fixed8"): row(0, 0.9)}
        self.assertIsNone(choice.nominee(rows))
        rows.update(
            {
                (344, "adaptive"): row(0.2, 0.3),
                (345, "fixed8"): row(0.2, 0.3),
                (344, "fixed8"): row(0.2, 0.3),
                (340, "fixed8"): row(0.2, 0.2),
                (341, "fixed8"): row(0.2, 0.7, (1, 1, 9)),
                (343, "fixed8"): row(0.2, 0.9, (2, 2, 1)),
                (342, "adaptive"): row(0.19, 1),
            }
        )
        self.assertEqual(choice.nominee(rows), (344, "fixed8"))
        self.assertEqual(
            choice.rank(rows)[:7],
            [
                (344, "fixed8"),
                (344, "adaptive"),
                (345, "fixed8"),
                (340, "fixed8"),
                (341, "fixed8"),
                (343, "fixed8"),
                (342, "adaptive"),
            ],
        )


class SavedSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())

    def test_all_raw_visits_match_the_report_and_ranking(self):
        self.assertEqual(choice.report(self.raw), choice.OUTPUT.read_text())
        self.assertEqual(len(self.raw["runs"]), 672)
        self.assertEqual(len({r["sha256"] for r in self.raw["runs"]}), 42)
        summary = choice.summarize(self.raw)
        independent = {}
        visits = 0
        for init in study.FILES:
            matched = [r for r in self.raw["runs"] if r["init"] == init]
            self.assertEqual([r["seed"] for r in matched], list(range(88000, 88016)))
            for i, rule in enumerate(("fixed8", "adaptive")):
                key = init, rule
                rewards = np.array([[r["pair"][i][j][0] for r in matched] for j in range(2)])
                totals = np.array([[r["pair"][i][j][1] for r in matched] for j in range(2)]).sum(1)
                self.assertEqual(rewards.shape, (2, 16, 7))
                visits += rewards.size
                independent[key] = rewards.mean(axis=(1, 2)), totals
                np.testing.assert_allclose(summary[key]["mean"], independent[key][0], atol=1e-14, rtol=0)
                np.testing.assert_allclose(summary[key]["bodies"], rewards.mean(1), atol=1e-14, rtol=0)
                np.testing.assert_array_equal(summary[key]["failures"], totals)
        self.assertEqual((len(summary), visits), (84, 18816))

        def priority(key):
            scores, counts = independent[key]
            minimum = min(scores - independent[341, "adaptive"][0])
            higher = sum(counts[0] > independent[460, "fixed8"][1][0])
            return minimum, -higher, sum(scores), -key[0], key[1] == "fixed8"

        order = sorted(independent, key=priority, reverse=True)
        self.assertEqual(choice.rank(summary), order)
        self.assertEqual(choice.choose(self.raw), order[0] if priority(order[0])[0] > 0 else None)

    def test_reject_wrong_visits_and_wrong_file_identities(self):
        for fault in ("missing", "seed", "budget", "digest", "all_digests", "pair", "reward", "counts", "extra"):
            with self.subTest(fault=fault):
                raw = deepcopy(self.raw)
                first = raw["runs"][0]
                if fault == "missing":
                    raw["runs"].pop()
                elif fault == "seed":
                    first["seed"] += 1
                elif fault == "budget":
                    raw["proposals"] += 1
                elif fault == "digest":
                    first["sha256"] = "0" * 64
                elif fault == "all_digests":
                    for run in raw["runs"]:
                        if run["init"] == 484:
                            run["sha256"] = "0" * 64
                elif fault == "pair":
                    first["pair"].pop()
                elif fault == "reward":
                    first["pair"][0][1][0][0] = float("nan")
                elif fault == "counts":
                    first["pair"][1][1][1][2] = 0.5
                elif fault == "extra":
                    first["pair"][0][0][0].append(0)
                with self.assertRaises(ValueError):
                    choice.choose(raw)
