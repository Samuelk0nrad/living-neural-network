"""Test the fixed GPU comparison on fabricated visits and the archived CPU measurements."""

import json
import unittest
from copy import deepcopy
from itertools import product
from unittest.mock import Mock, patch

import numpy as np

from lab.continual.attention import gpu_file_confirm as study
from lab.continual.attention import gpu_file_results as results
from lab.continual.attention import latency, model_latency

STARTS = tuple(range(700, 796))
FILES = {
    "gpu": {"init": 341, "case": "small-signed/adaptive", "parameters": 4073, "sha256": "a" * 64},
    "adaptive": {"init": 341, "case": "adaptive", "parameters": 4058, "sha256": "b" * 64},
    "candidate": {"init": 460, "case": "fixed8", "parameters": 4058, "sha256": "c" * 64},
}


def trials():
    raw = json.loads(json.dumps(study.settings(FILES)))
    runs = raw["runs"] = []
    for seed, alias in product(STARTS, study.MODELS):
        gpu = alias == "gpu"
        first = 0.125 + (seed % 4) / 16 if gpu else 0
        row = {
            "seed": seed,
            "model": alias,
            **FILES[alias],
            "goals": [
                {"family": f, "seed": seed, "center": -0.5 if gpu else 0, "ring": 0.5, "cross": 0.25, "reversal": 0}
                for f in study.ring.FAMILIES
            ],
            "moving": {"seed": seed, "score": 0.25, "cross": 0.125},
        }
        for condition in ("trials", "delayed"):
            delayed = condition == "delayed"
            score = first - (0.0625 if gpu and delayed else 0)
            row[condition] = [
                {
                    "body": name,
                    "seed": seed,
                    "decisions": 250,
                    "proposals": 5000,
                    "mean": (-0.5 if name == "tray" and gpu else score),
                    "early": 0.0,
                    "late": (-0.25 if name == "tanks" and gpu else 0),
                    "crashes": int(name == "quad" and gpu and delayed),
                }
                for name in study.BODIES
            ]
        runs.append(row)
    return raw


def timing():
    # Exactly 80 ms of controller time. A deliberately slow simulator makes every loop late.
    layouts = {
        name: {
            "sensors": s,
            "motors": m,
            "prefill": 128,
            "warmup": 50,
            "cold_ns": [20, 81_000_000, 10, 20],
            "samples_ns": [[20, 79_999_960, 100_000_000, 20] for _ in range(1000)],
        }
        for name, (s, m) in latency.LAYOUTS.items()
    }
    return {
        **model_latency.settings(),
        "cpu": "synthetic",
        "affinity": [0],
        "controller": FILES["gpu"],
        "start": "2026-01-01T10:00:00+00:00",
        "end": "2026-01-01T11:00:00+00:00",
        "layouts": layouts,
    }


class GpuFileConfirmationTests(unittest.TestCase):
    def test_published_timing_runs_use_the_same_checkpoint_and_distinct_samples(self):
        chosen = study.selected()["gpu"]
        self.assertEqual(chosen["case"], "large-original/adaptive")
        first, repeat = (json.loads(path.read_text()) for path in (study.TIMES, results.REPEAT))
        self.assertEqual(first["affinity"], repeat["affinity"])
        self.assertLess(first["end"], repeat["start"])
        self.assertNotEqual(first["layouts"], repeat["layouts"])
        for raw in (first, repeat):
            durations = results.timing(raw, chosen)
            self.assertEqual(durations["decisions"], 4000)
            self.assertEqual(durations["misses"], 0)

    def test_requires_published_winner_and_keeps_same_seed_models_separate(self):
        raw = {"controllers": list(FILES.values())}
        archive = Mock(read_text=lambda: json.dumps(raw))
        with (
            patch.object(study.gpu_files, "SOURCE", archive),
            patch.object(study.gpu_files_choice, "choose", return_value=None) as choose,
            patch.object(study.gpu_files_choice, "report", return_value="locked"),
            patch.object(study.gpu_files_choice, "OUTPUT", Mock()) as report,
        ):
            with self.assertRaisesRegex(ValueError, "No GPU file"):
                study.selected()
            choose.return_value = (341, "small-signed/adaptive")
            report.read_text.return_value = "wrong"
            with self.assertRaisesRegex(ValueError, "published"):
                study.selected()
            report.read_text.return_value = "locked"
            self.assertEqual(study.selected(), FILES)

    def test_routing_with_mock_models_and_fabricated_timing_samples(self):
        self.assertEqual(study.SEEDS, tuple(range(95000, 95096)))
        self.assertEqual(study.BODIES[-4:], ("tray", "crane", "tanks", "wheel"))
        fake = timing()
        for row in fake["layouts"].values():
            row["us"] = {}
        with (
            patch.object(study, "SEEDS", STARTS),
            patch.object(study, "selected", return_value=FILES),
            patch.object(study, "_worker_files", return_value=FILES),
            patch.object(study.gpu_files, "load", return_value="mock controller") as load,
            patch.object(study.file_trials, "measurements", return_value={}) as visit,
            patch.object(model_latency, "machine", return_value={"cpu": "test", "affinity": [0]}),
            patch.object(latency, "measure", return_value=fake["layouts"]) as measure,
        ):
            for key, spec in FILES.items():
                record = study.measure(STARTS[0], key, "folder")
                load.assert_called_with(spec, "folder")
                visit.assert_called_with(STARTS[0], "mock controller", 4, "radius-square", study.BODIES)
                self.assertEqual(record["sha256"], spec["sha256"])
            for seed, key in ((0, "gpu"), (STARTS[0], "other")):
                with self.assertRaises(ValueError):
                    study.measure(seed, key, "folder")
            output = study.timing("folder")
            load.assert_called_with(FILES["gpu"], "folder")
            measure.assert_called_once_with("mock controller", latency.SEED, samples=1000, warmup=50, prefill=128)
            self.assertEqual(output["controller"], FILES["gpu"])
            self.assertTrue(all("us" not in layout for layout in output["layouts"].values()))

    def test_intervals_use_whole_starts_and_seven_bodies(self):
        with patch.object(study, "SEEDS", STARTS), patch.object(study, "selected", return_value=FILES):
            summary = results.summarize(trials(), timing())
        self.assertEqual(summary["decision"]["losses"], ["tray"])
        self.assertEqual(summary["decision"]["previous"]["losses"], ["tray"])
        self.assertTrue(summary["decision"]["recommend"])
        self.assertFalse(summary["decision"]["promote"])
        draws = np.random.default_rng(7313).integers(96, size=(20_000, 96))
        ordinary = np.array([0.125 + (i % 4) / 16 for i in STARTS])
        for ref in ("adaptive", "candidate"):
            scores = summary["comparisons"][ref]
            for k, gain in (("main", ordinary), ("delayed", ordinary - 0.0625)):
                s = scores[k]
                self.assertEqual((s["n"], s["wins"], s["positive"]), (672, 672, 96))
                self.assertAlmostEqual(s["gain"], gain.mean())
                limits = np.percentile(gain[draws].mean(1), [2.5, 97.5])
                np.testing.assert_allclose([s["low"], s["high"]], limits)
                self.assertEqual(list(s["omissions"].values()), [gain.mean()] * 7)
            self.assertEqual(scores["tanks_after"]["gain"], -0.25)
            self.assertEqual(scores["delayed_tanks_after"]["gain"], -0.25)
            self.assertEqual(scores["feedback"]["new"], 0.25)
            self.assertEqual(scores["moving_benefit"]["new"], 0.125)
        data = results.dashboard(summary)
        self.assertEqual(data["starts"], 96)
        self.assertEqual(data["failures"]["gpu"]["delayed_quad"], 96)
        self.assertEqual(data["failures"]["gpu"]["quad"], 0)
        self.assertEqual(data["scores"]["gpu"]["main"], ordinary.mean())
        json.dumps(data, allow_nan=False)
        text = results.report(summary)
        for spec in FILES.values():
            self.assertIn(spec["sha256"], text)
        self.assertIn("Keep 460 as the default", text)

    def test_rejects_mismatched_hash_controller_seed_goal_body_or_budget(self):
        with patch.object(study, "SEEDS", STARTS):
            raw = trials()
            for edit in ({"runs": raw["runs"][:-1]}, {"runs": raw["runs"][::-1]}, {"resampling": 7312}):
                with self.assertRaises(ValueError):
                    results.arrays({**raw, **edit}, FILES)
            for path, replacement in (
                (("model",), "candidate"),
                (("case",), "adaptive"),
                (("sha256",), "c" * 64),
                (("seed",), 42),
                (("delayed", 1, "body"), "other"),
                (("goals", 0, "seed"), -1),
                (("moving", "cross"), np.nan),
                (("trials", 1, "proposals"), 4999),
                (("trials", 2, "crashes"), 21),
                (("trials", 0, "decisions"), 249),
            ):
                target = first = deepcopy(raw["runs"][0])
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = replacement
                with self.assertRaises(ValueError, msg=path):
                    results.arrays({**raw, "runs": [first, *raw["runs"][1:]]}, FILES)

    def test_mean_reward_default_and_deadline_have_distinct_criteria(self):
        row = {k: {"high": -0.05} for k in (*study.BODIES, *results.file_results.GOALS)}
        row.update({k: {"low": 0.001, "omissions": {"arm": 0.001}} for k in ("main", "delayed")})
        changes = {k: deepcopy(row) for k in ("adaptive", "candidate")}
        failures = {k: {"trials": [0, 1, 2]} for k in study.MODELS}
        self.assertTrue(results.decision(changes, failures, 0)["promote"])
        late = results.decision(changes, failures, 1)
        self.assertTrue(late["mean"])
        self.assertFalse(late["recommend"] or late["promote"])
        for ref in ("adaptive", "candidate"):
            for k in ("main", "delayed"):
                changed = deepcopy(changes)
                changed[ref][k]["low"] = 0
                d = results.decision(changed, failures, 0)
                self.assertFalse(d["promote"])
                self.assertEqual(d["recommend"], ref == "candidate")
            for k in (*study.BODIES, *results.file_results.GOALS):
                changed = deepcopy(changes)
                changed[ref][k]["high"] = -0.050001
                self.assertFalse(results.decision(changed, failures, 0)["promote"])
        changes["candidate"]["main"]["omissions"]["arm"] = 0
        self.assertFalse(results.decision(changes, failures, 0)["promote"])
        changes["candidate"]["main"]["omissions"]["arm"] = 0.001
        failures["gpu"]["trials"][1] += 1
        self.assertFalse(results.decision(changes, failures, 0)["promote"])

    def test_recompute_deadlines_from_integer_phase_times(self):
        data = timing()
        spec = FILES["gpu"]
        times = results.timing(data, spec)
        self.assertEqual(times["decisions"], 4000)
        self.assertEqual((times["misses"], times["loop_misses"], times["cold_misses"]), (0, 4000, 4))
        data["layouts"]["arm"]["samples_ns"][23][3] += 1
        self.assertEqual(results.timing(data, spec)["misses"], 1)
        for change in ({"prefill": 32}, {"affinity": [0, 1]}, {"controller": FILES["adaptive"]}, {"layouts": {}}):
            with self.assertRaises(ValueError):
                results.timing({**data, **change}, spec)
        data["layouts"]["arm"]["samples_ns"].pop()
        with self.assertRaises(ValueError):
            results.timing(data, spec)
