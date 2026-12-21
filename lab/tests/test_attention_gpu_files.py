"""Exercise both exact-file selection stages using synthetic outcomes and no new simulator starts."""

import json
import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lab.continual import selection
from lab.continual.attention import checkpoints, motion, scale
from lab.continual.attention import gpu_files as study
from lab.continual.attention import gpu_files_choice as choice
from lab.continual.attention import gpu_files_shortlist as shortlist
from lab.tests.test_attention_scale_choice import synthetic


def metrics(a, b, failures=(0, 0, 0), size=4058):
    return {"mean": np.array([a, b]), "failures": np.array([failures, (0, 0, 0)]), "parameters": size}


def development():
    raw, _ = synthetic()
    # Both replays must be eligible. No earlier training-recipe decision should enter.
    winners = tuple(
        zip(
            selection.INITS,
            (
                *scale.ANCHORS,
                "small-signed/adaptive",
                "medium-attention/fixed8",
                "large-signed/adaptive",
                "largest-original/fixed8",
            ),
            strict=True,
        )
    )
    for run in raw["runs"]:
        if (run["init"], run["case"]) in winners:
            for timing in checkpoints.TIMINGS:
                run[timing] = [dict(t, mean=0.95) for t in run[timing]]
    return raw, winners


class ShortlistTests(unittest.TestCase):
    def test_published_shortlist_against_all_216_raw_results(self):
        rows, chosen = shortlist.checked()
        raw = json.loads(scale.SOURCE.read_text())
        controls = json.loads(shortlist.screen.SOURCE.read_text())["runs"]
        self.assertEqual(len(chosen), 6)
        for init, candidate in chosen:
            reference = next(r for r in controls if r["case"] == "adaptive" and r["init"] == init)
            trials = [r for r in raw["runs"] if r["init"] == init]
            self.assertEqual(len(trials), 36)

            def priority(record, reference=reference):
                delta = [
                    np.mean([t["mean"] for t in record[timing]]) - np.mean([t["mean"] for t in reference[timing]])
                    for timing in ("trials", "delayed")
                ]

                def crashes(run, body):
                    return sum(t["crashes"] for t in run["trials"] if t["body"] == body)

                extra = sum(crashes(record, b) > crashes(reference, b) for b in checkpoints.FAILURES)
                return (
                    -min(delta),
                    extra,
                    -sum(delta),
                    rows[record["init"], record["case"]]["parameters"],
                    record["case"],
                )

            self.assertEqual(min(trials, key=priority)["case"], candidate)
            self.assertEqual(
                rows[init, candidate]["sha256"], next(t for t in trials if t["case"] == candidate)["sha256"]
            )

    def test_select_independently_for_each_seed_with_its_own_reference(self):
        raw, winners = development()
        rows, chosen = shortlist.summarize(raw)
        self.assertEqual(len(rows), 216 + 6)
        self.assertEqual(chosen, winners)
        for run in raw["runs"]:
            key = run["init"], run["case"]
            metric = rows[key]
            self.assertEqual(metric["sha256"], run["sha256"])
            for i, t in enumerate(checkpoints.TIMINGS):
                self.assertAlmostEqual(metric["mean"][i], sum(r["mean"] for r in run[t]) / 28)
                failures = [sum(r["crashes"] for r in run[t] if r["body"] == b) for b in checkpoints.FAILURES]
                np.testing.assert_array_equal(metric["failures"][i], failures)
        self.assertIn(rows[winners[0]]["sha256"], shortlist.report(rows, chosen))
        with self.assertRaises(ValueError):
            shortlist.summarize({**raw, "runs": raw["runs"][:-1]})

    def test_first_stage_ties_and_mandatory_choice_even_for_a_negative_gain(self):
        rows = {(340, k): metrics(-1, -1) for k in scale.COMBINATIONS}
        rows[340, "adaptive"] = metrics(0.5, 0.25, (1, 0, 0))
        order = [
            "fresh-original/adaptive",
            "fresh-original/fixed8",
            "fresh-attention/adaptive",
            "fresh-signed/fixed8",
            "small-original/fixed8",
            "small-signed/adaptive",
            "large-original/fixed8",
        ]
        for case, r in zip(
            order,
            (
                metrics(0.375, 0.5, (1, 0, 0)),
                metrics(0.375, 0.5, (1, 0, 0)),
                metrics(0.375, 0.5, size=4073),
                metrics(0.375, 0.375),
                metrics(0.375, 0.75, (2, 0, 0)),
                metrics(0.375, 0.875, (1, 1, 1)),
                metrics(0.25, 1),
            ),
            strict=True,
        ):
            rows[340, case] = r
        self.assertEqual([k for _, k in shortlist.rank(rows, 340)[: len(order)]], order)


class SharedScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, _ = development()
        cls.short = shortlist.summarize(raw)
        cls.files = study.controllers(*cls.short)

    def test_settings_controller_identity_and_budget(self):
        self.assertEqual(study.SEEDS, tuple(range(94000, 94016)))
        self.assertEqual(study.CONTROLS, ((341, "adaptive"), (460, "fixed8")))
        self.assertEqual(len(self.files), 8)
        self.assertEqual(self.files[1]["init"], self.files[-2]["init"])
        self.assertNotEqual(self.files[1]["case"], self.files[-2]["case"])
        for spec, window in zip(self.files[-2:], (18, 8), strict=True):
            model = study.load(spec)
            self.assertEqual((model.history, model.reward_window, model.penalty), (8, window, 0.001))
            with self.assertRaises(ValueError):
                study.load({**spec, "sha256": "0" * 64})
        spec = self.files[1]
        fake = SimpleNamespace(history=8, reward_window=18, penalty=0.001, weights=[np.empty(spec["parameters"])])
        with (
            patch.object(study.file_trials, "fingerprint", return_value=spec["sha256"]),
            patch.object(study.scale, "load", return_value=fake) as loader,
        ):
            self.assertIs(study.load(spec), fake)
            loader.assert_called_once_with(
                motion.checkpoint(scale.OUTPUT, "replay-original", 341), "replay-original", "adaptive"
            )
        with self.assertRaises(ValueError):
            study.measure(spec, -1, scale.OUTPUT)

    def test_controlled_second_stage_ties_and_strict_stop(self):
        # The failure tie is relative to the live default, not Adaptive 341.
        rows = {study.REFERENCE: metrics(0, 0, (0, 10, 10)), study.DEFAULT: metrics(0.9, 0.9, (2, 0, 0))}
        case = "small-original/fixed8"
        rows[340, case] = metrics(0, 0.75)
        self.assertIsNone(choice.nominee(rows))
        rows.update(
            {
                (340, case): metrics(0.25, 0.5, (1, 0, 0), 4073),
                (341, case): metrics(0.25, 0.5, (1, 0, 0)),
                (342, case): metrics(0.25, 0.875, (0, 1, 1)),
                (343, case): metrics(0.125, 1),
                (344, case): metrics(0.25, 0.375),
                (345, case): metrics(0.25, 0.5, (1, 0, 0)),
            }
        )
        self.assertEqual(choice.nominee(rows), (341, case))
        self.assertEqual([i for i, _ in choice.rank(rows)], [341, 345, 340, 344, 342, 343])

    def test_synthetic_measurements_and_rejection_of_unpaired_records(self):
        starts = tuple(range(100, 116))
        seen = []

        def trial(spec, body, name, seed, timing, ticks, *, transform):
            self.assertEqual(body, (name, seed))
            self.assertEqual(ticks, 4)
            self.assertIs(transform, checkpoints.TRANSFORM)
            seen.append((seed, spec["case"], timing, name))
            count = checkpoints.FAILURES.index(name) + 1 if name in checkpoints.FAILURES else 0
            reward = 0.75 if spec == self.files[0] else 0.125
            return {
                "body": name,
                "seed": seed,
                "mean": reward,
                "early": 0.0,
                "late": reward,
                "decisions": 250,
                "proposals": 5000,
                "crashes": count,
            }

        with (
            patch.object(study, "SEEDS", starts),
            patch.object(shortlist, "checked", return_value=self.short),
            patch.object(study, "load", side_effect=lambda spec, folder: spec),
            patch.object(study.screen, "body", side_effect=lambda *v: v),
            patch.object(study.latency_check, "rollout", trial),
        ):
            raw = json.loads(json.dumps(study.settings(self.files)))
            raw["runs"] = [study.measure(f, seed, None) for seed, f in product(starts, self.files)]
            self.assertEqual(
                seen, list(product(starts, [s["case"] for s in self.files], checkpoints.TIMINGS, checkpoints.BODIES))
            )
            rows = choice.summarize(raw)
            self.assertEqual(len(rows), 8)
            self.assertEqual(choice.choose(raw), self.short[1][0])
            self.assertIn(self.files[0]["sha256"], choice.report(raw))
            for key, row in rows.items():
                np.testing.assert_array_equal(row["failures"], [[16, 32, 48], [16, 32, 48]])
                np.testing.assert_array_equal(row["mean"], [0.75, 0.75] if key == self.short[1][0] else [0.125, 0.125])
            for bad in (
                {"runs": raw["runs"][:-1]},
                {"runs": raw["runs"][::-1]},
                {"controllers": self.files[:-1]},
                {"ticks": 5},
            ):
                with self.assertRaises(ValueError):
                    choice.summarize({**raw, **bad})
            for field, value in (("seed", -1), ("sha256", "0" * 64), ("case", "fixed8")):
                first = {**raw["runs"][0], field: value}
                with self.assertRaises(ValueError):
                    choice.summarize({**raw, "runs": [first, *raw["runs"][1:]]})
            for field, value in (
                ("body", "other"),
                ("seed", -1),
                ("crashes", 21),
                ("decisions", 249),
                ("proposals", 4999),
                ("mean", np.nan),
            ):
                first = deepcopy(raw["runs"][0])
                first["delayed"][2][field] = value
                with self.assertRaises(ValueError):
                    choice.summarize({**raw, "runs": [first, *raw["runs"][1:]]})
