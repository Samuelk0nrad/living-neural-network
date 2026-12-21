"""Verify timing jobs, checkpoint eligibility and saved per-cycle measurements."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.attention import latency
from lab.continual.attention import model_latency as study
from lab.continual.attention import model_latency_results as results


class LatencyScheduleTests(unittest.TestCase):
    def test_all_trained_files_and_paired_feedback_rules(self):
        jobs = list(study.schedule())
        self.assertEqual(len(jobs), 54)
        self.assertEqual(jobs, list(study.schedule()))
        self.assertEqual(set(jobs), {(k, case) for k, cases in study.CASES.items() for case in cases})
        paths = {study.source(*job)[2] for job in jobs}
        self.assertEqual(len(paths), 36)
        self.assertTrue(all(path.name.endswith("-341.npz") for path in paths))
        for case in study.scale.CASES:
            indices = [jobs.index(("scale", case + "/" + rule)) for rule in ("fixed8", "adaptive")]
            self.assertEqual(abs(indices[1] - indices[0]), 1)

    def test_collection_checks_every_model_before_timing(self):
        jobs = list(study.schedule())
        fake = {"us": {"controller": {"p99": 100, "max": 125, "misses": 0}}}
        with (
            TemporaryDirectory() as directory,
            patch.object(study, "machine", return_value={"cpu": "test"}),
            patch.object(study, "load") as load,
            patch.object(latency, "measure") as measure,
            patch("builtins.print"),
        ):
            folder = Path(directory)
            load.side_effect = [(None, {})] * 53 + [ValueError("Missing checkpoint")]
            with self.assertRaisesRegex(ValueError, "Missing checkpoint"):
                study.collect(folder)
            measure.assert_not_called()
            load.side_effect = lambda name, case: (case, {"study": name, "case": case})
            measure.side_effect = lambda *a, **kw: {k: fake.copy() for k in latency.LAYOUTS}
            data = study.collect(folder)
            self.assertEqual(study.read(folder / study.SOURCE.name), data)
            self.assertEqual([(r["study"], r["case"]) for r in data["runs"]], jobs)
            self.assertEqual(len(measure.call_args_list), 54)
            for (_, case), call in zip(jobs, measure.call_args_list, strict=True):
                self.assertEqual(call.args, (case, 44004))
                self.assertEqual(call.kwargs, {"samples": 1000, "warmup": 50, "prefill": 128})

    def test_metadata_rejects_mismatched_training_budget(self):
        case = "original"
        for key in ("horizon", "motion"):
            row = {"case": case, "init": 341, "parameters": 4058, "updates": 8192, "sha256": "1" * 64}
            meta = study.identity(key, case, row)
            self.assertEqual((meta["reward_window"], meta["history"]), (8, 8))
            for change in ({"init": 340}, {"case": "wide"}, {"parameters": 4059}, {"updates": 8191}):
                with self.assertRaises(ValueError):
                    study.identity(key, case, row | change)


class LatencySummaryTests(unittest.TestCase):
    def setUp(self):
        samples = np.tile([1_000_000, 2_000_000, 75_000_000, 2_000_000], (1000, 1))
        # A rare overrun is invisible at p99. Exactly 80 ms still meets the deadline.
        samples[0, 1] = 77_000_000
        samples[1, 1] = 77_000_001
        self.row = {
            "sensors": 2,
            "motors": 2,
            "prefill": 128,
            "warmup": 50,
            "samples_ns": samples.tolist(),
            "cold_ns": [8_000_000, 71_000_000, 75_000_000, 2_000_000],
        }

    def test_deadlines_include_menu_observation_and_cold_start_but_exclude_physics(self):
        row = results.layout("rover", self.row)
        self.assertEqual((row["cold_us"], row["cold_loop_us"]), (81000, 156000))
        stats = row["us"]
        self.assertEqual(stats["controller"]["p99"], 5000)
        self.assertEqual(stats["controller"]["max"], 80000.001)
        self.assertEqual(stats["controller"]["misses"], 1)
        self.assertEqual(stats["loop"]["misses"], 2)
        self.assertEqual(stats["menu19"]["misses"], 0)
        self.assertEqual(stats["menu21"]["misses"], 1)
        self.assertEqual(stats["refill"]["n"], 4)

    def test_reject_incomplete_or_invalid_observations(self):
        for change in (
            {"prefill": 32},
            {"warmup": 0},
            {"motors": 4},
            {"cold_ns": [-1, 0, 0, 0]},
            {"cold_ns": [0.2, 0, 0, 0]},
            {"samples_ns": self.row["samples_ns"][:-2]},
        ):
            with self.assertRaises(ValueError):
                results.layout("rover", self.row | change)

    def test_binding_of_cpu_configuration_records_and_public_fits(self):
        layouts = {k: self.row | {"sensors": s, "motors": m} for k, (s, m) in latency.LAYOUTS.items()}
        key = ("motion", "original")
        trained = {"study": key[0], "case": key[1], "sha256": "1" * 64}
        start = "2026-12-21T00:00:00+00:00"
        run = {**trained, "start": start, "load1": 10, "layouts": layouts}
        data = {**study.settings(), "affinity": [6], "start": start, "end": start, "runs": [run]}
        with (
            patch.object(study, "schedule", return_value=[key]),
            patch.object(results, "identities", return_value={key: trained}),
        ):
            runs = results.summarize(data)["runs"]
            self.assertEqual(len(runs), 1)
            self.assertEqual((runs[0]["start"], runs[0]["load1"]), (start, 10))
            for change in (
                {"affinity": [6, 7]},
                {"threads": {"MKL_NUM_THREADS": "1"}},
                {"runs": []},
                {"runs": [run | {"sha256": "2" * 64}]},
                {"runs": [run | {"start": "2026-12-21T01:00:00+00:00"}]},
                {"runs": [run | {"layouts": {"rover": self.row}}]},
            ):
                with self.assertRaises(ValueError):
                    results.summarize(data | change)

    def test_report_preserves_rare_misses_including_first_choices(self):
        layout = results.layout("rover", self.row)
        runs = [
            {
                "study": group,
                "case": case,
                "parameters": 1000,
                "load1": 1.0,
                "layouts": dict.fromkeys(latency.LAYOUTS, layout),
            }
            for group, case in study.schedule()
        ]
        summary = {
            "start": "2026-12-21T00:00:00+00:00",
            "end": "2026-12-21T01:00:00+00:00",
            "affinity": [6],
            "cpu": "test",
            "python": "test",
            "blas": {"name": "test", "version": "test"},
            "numpy": "test",
            "runs": runs,
        }
        text = results.report(summary, published=False)
        self.assertIn("216 of 216,000 warm decisions exceeded 80 ms", text)
        self.assertIn("Among 216 first decisions, 216 exceeded 80 ms", text)
        self.assertIn("432 warm loops exceeded 80 ms", text)
        self.assertIn("highest per-layout p99 was 5.000 ms", text)
        self.assertIn("Which controllers missed the deadline?", text)
        self.assertNotIn("Other research jobs", text)
