"""Validate the CPU benchmark without requiring any fitted weights or cached results."""

import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual.trust import timing as t


class Timing(unittest.TestCase):
    def test_schedule_matches_all_controllers_and_rotates_bodies(self):
        rows = list(t.schedule())
        self.assertEqual(rows, list(t.schedule()))
        self.assertCountEqual(((i, c) for i, _, _, c in rows), product(t.spec.FITS, t.choices.ALL))
        groups = {}
        for init, name, seed, case in rows:
            groups.setdefault((init, name, seed), []).append(case)
        self.assertEqual(len(groups), 12)
        self.assertEqual(Counter(k[1] for k in groups), dict.fromkeys(t.LAYOUTS, 3))
        self.assertEqual(len({tuple(block) for block in groups.values()}), len(groups))
        for cases in groups.values():
            self.assertCountEqual(cases, t.choices.ALL)

    def test_decision_total_excludes_physics_and_uses_unrounded_deadline(self):
        samples = np.array([[10, 79_999_980, 100_000_000, 10], [10, 79_999_981, 1, 10]])
        actual = t.controller(samples)
        np.testing.assert_array_equal(actual, [80_000_000, 80_000_001])
        self.assertEqual(t.metrics(actual), ["80.000"] * 4 + ["1"])
        self.assertEqual(t.metrics(samples.sum(1))[-1], "2")

    def test_real_visit_uses_factory_observes_each_command_and_times_all_phases(self):
        calls = []
        test = self

        class Net:
            def make_agent(self, seed):
                test.assertEqual(seed, 44008)
                return self

            def connect(self, sensors, motors):
                test.assertEqual((sensors, motors), (3, 2))

            def choose(self, before, options, *, horizon, reward):
                test.assertEqual((horizon, reward), (2, True))
                test.assertEqual(len(options), 19 + 2 * (len(calls) % 2))
                self.pending = before.copy(), options[1].copy()
                return options[1].copy()

            def observe(self, action, change, *, before):
                old, selected = self.pending
                np.testing.assert_array_equal(before, old)
                np.testing.assert_array_equal(selected, action)
                calls.append(change.copy())
                self.pending = None

        # Five instants per decision. The simulated body still executes each chosen command.
        clock = iter(k + delta for k in range(0, 2500, 10) for delta in (0, 1, 3, 6, 10))
        with patch.object(t.latency, "perf_counter_ns", side_effect=clock):
            row = t.measure(Net(), "rover", 44008)
        self.assertEqual(row["samples_ns"], [[1, 2, 3, 4]] * 250)
        expected = t.proposal_sampling.menus(44008, 2, t.MODE)
        self.assertEqual(t.fingerprint(expected), row["menus"])
        self.assertEqual(len(calls), 250)
        self.assertTrue(np.isfinite(calls).all())
        self.assertTrue(np.any(calls))

    @classmethod
    def setUpClass(cls):
        menus = {}
        rows = []
        for init, name, seed, case in t.schedule():
            if seed not in menus:
                menus[seed] = t.fingerprint(t.proposal_sampling.menus(seed, t.LAYOUTS[name][1], t.MODE))
            rows.append(
                {
                    "init": init,
                    "name": name,
                    "seed": seed,
                    "case": case,
                    "load1": 1.0,
                    "sha256": "a" * 64,
                    "menus": menus[seed],
                    "cpu_ns": 2000,
                    "wall_ns": 3000,
                    "samples_ns": [[1, 2, 3, 4]] * 250,
                }
            )
        cls.data = {
            **t.settings(),
            "label": "busy",
            "affinity": [0],
            "logical_cpus": 4,
            "cpu": "test",
            "python": "test",
            "numpy": "test",
            "blas": {"name": "b", "version": "1"},
            "start": "2026-01-01T10:00:00+00:00",
            "end": "2026-01-01T10:01:00+00:00",
            "runs": rows,
        }

    def test_rejects_bad_visit_metadata_or_missing_phases(self):
        for key, value in (("deadline_ns", 90_000_000), ("affinity", [2, 3]), ("runs", self.data["runs"][:-1])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                t.validate({**self.data, key: value})
        for key, value in (
            ("case", "other"),
            ("menus", "f" * 64),
            ("sha256", "bad"),
            ("load1", np.inf),
            ("wall_ns", 1),
            ("samples_ns", [[1, 2, 3, 4]] * 249),
            ("samples_ns", [[1, -2, 3, 4]] * 250),
            ("samples_ns", [[1.0, 2, 3, 4]] * 250),
        ):
            rows = self.data["runs"].copy()
            rows[0] = {**rows[0], key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                t.validate({**self.data, "runs": rows})

    def test_report_counts_warmup_and_verifies_weights_across_runs(self):
        repeat = {**self.data, "label": "repeat"}
        text = t.report([self.data, repeat])
        self.assertEqual(text.count("0 of 52,800 warm"), 2)
        self.assertEqual(text.count("| All controller cycles | 66,000 |"), 2)
        with self.assertRaisesRegex(ValueError, "weights differ"):
            t.report([self.data], expected={})
        rows = self.data["runs"].copy()
        rows[0] = {**rows[0], "sha256": "b" * 64}
        with self.assertRaisesRegex(ValueError, "weights differ"):
            t.report([self.data, {**repeat, "runs": rows}])

    def test_report_retains_first_miss_even_when_warm_cycles_are_fast(self):
        rows = self.data["runs"].copy()
        samples = [[80_000_000, 2, 3, 4], *rows[0]["samples_ns"][1:]]
        rows[0] = {**rows[0], "samples_ns": samples, "wall_ns": 90_000_000}
        text = t.report([{**self.data, "runs": rows}])
        self.assertIn("1 of 66,000 controller decisions", text)
        self.assertIn("0 of 52,800 warm decisions", text)
        self.assertIn("### Decisions over 80 ms", text)

    def test_training_check_combines_the_correct_post_training_and_base_files(self):
        base = [{"init": i, "role": c, "sha256": f"{i}-{c}"} for i, c in product(t.spec.FITS, t.spec.SOURCES)]
        rule = {"init": 1001, "case": "sequence-value", "base": "1001-original", "sha256": "new-weights"}
        with patch.object(t.model_latency, "read", return_value={"base": base, "post": [rule]}):
            weights = t.training_weights()
            self.assertEqual(weights[1001, "recent"], "1001-original")
            self.assertEqual(weights[1001, "prior"], "1001-original")
            self.assertEqual(weights[1001, "fit-cross"], "1001-fit-cross")
            self.assertEqual(
                weights[1001, "sequence-value"], t.scoring.key("1001-original", "sequence-value", "new-weights")
            )
            rule["base"] = "1000-original"
            with self.assertRaisesRegex(ValueError, "post-training weights"):
                t.training_weights()
