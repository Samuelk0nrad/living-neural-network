"""Proofs about the paired consequence study, independent of the recorded numbers."""

from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import numpy as np

from lab.continual.loop import cohort, consequence, domain, streaming


class Design(TestCase):
    def test_extensions_share_draws_and_reuse_short_files_without_retraining(self):
        i = cohort.FITS[0]
        for driver, reader in (("do3072", "cq3072"), ("bx3072", "bx3072")):
            combined, scaled = consequence.extensions(driver, reader)
            self.assertEqual(len(combined.methods), 6 if driver != reader else 4)
            self.assertEqual(scaled.trainable, ("long_changes", "long_together"))
            for name in scaled.short:
                short = combined.schedule(name, i)
                self.assertEqual(short, scaled.schedule(name, i))
                self.assertEqual(combined.path(name, i), scaled.path(name, i))
                self.assertEqual(short.variety, 12)
                longer = scaled.schedule("long_" + name, i)
                self.assertEqual(replace(short, updates=4 * short.updates), longer)
                longer.shapes()
            for plain, hidden in (("practice", "changes"), ("steering", "together")):
                self.assertEqual(replace(combined.schedule(plain, i), variety=12), combined.schedule(hidden, i))
                combined.schedule(plain, i).shapes()
            for first in (consequence.FIRST, combined, scaled):
                self.assertFalse(set(first.starts("preference", i)) & set(first.starts("native", i)))
        with self.assertRaises(ValueError):
            consequence.extensions("cm3072", "bx3072")

    def test_goal_audit_rejects_mismatched_history(self):
        study = consequence.effects.Survey(("a",), (Path(__file__),), (1, 2), ("online",))
        meta = consequence.goal_metadata(study, (1, 2))
        x = np.zeros((1, 2, len(meta["families"]), 2, 3))
        data = {**meta, "values": x}
        consequence.verify_goals(data, study, (1, 2))
        with self.assertRaises(ValueError):
            consequence.verify_goals(data, study, (1, 3))
        x[0, 0, 0, 0, 0] = 0.1
        with self.assertRaises(ValueError):
            consequence.verify_goals(data, study, (1, 2))

    def test_shared_experience_and_nonoverlapping_visit_ids(self):
        starts = set()
        for series in consequence.SERIES.values():
            self.assertEqual(len(series.cases), len(set(series.cases)))
            for seed in cohort.FITS:
                parent = series.path("parent", seed)
                schedules = [series.schedule(c, seed) for c in series.methods]
                for cfg in schedules:
                    cfg.shapes()
                    self.assertEqual(cfg.batch, 48)
                    self.assertEqual(cfg.steps, 64)
                    self.assertEqual(cfg.seed, seed)

                    def matched(x):
                        return replace(x, clock="neutral", auxiliary=0, updates=3072, variety=4)

                    self.assertEqual(matched(cfg), matched(schedules[0]))
                    self.assertEqual(cfg.auxiliary, 0 if cfg.clock == "motor_only" else 0.065)
                study = series.survey(seed)
                self.assertEqual(study.paths[0], parent)
                self.assertEqual(study.names, series.cases)
                self.assertEqual(tuple(cfg.clock for cfg in schedules), study.clocks[1:])
                for name in (*consequence.PARTS, "own"):
                    block = series.starts(name, seed)
                    self.assertEqual(len(block), len(domain.LAYOUTS) if name == "practice" else cohort.LIVES)
                    self.assertFalse(starts.intersection(block))
                    starts.update(block)
            for a, b in series.control + series.order:
                self.assertTrue(a in series.cases and b in series.cases and a != b)
        with self.assertRaises(ValueError):
            consequence.FIRST.schedule("parent", cohort.FITS[0])
        with self.assertRaises(ValueError):
            consequence.FIRST.path("practice", 1239)
        with self.assertRaises(ValueError):
            consequence.FIRST.trial("renamed", 1240)

    def test_replay_rejects_missing_mislabeled_or_numerically_changed_arrays(self):
        raw = {"f": np.array([2.0]), "case": np.array(["case"])}
        consequence.compare(raw, raw)
        for wrong in (
            {"f": np.array([2.0])},
            {**raw, "f": np.array([2.0], dtype="f")},
            {**raw, "case": np.array(["dead"])},
            {**raw, "f": np.array([2.0 + 2e-8])},
            {**raw, "f": np.array([np.nan])},
        ):
            with self.assertRaises((ValueError, AssertionError)):
                consequence.compare(raw, wrong)


class PairedEvidence(TestCase):
    @staticmethod
    def row(value, ranking):
        return {
            "mean": value,
            "transfer": value,
            "order": ranking,
            "margins": [value - 0.1, value + 0.1],
            "memory": value / 10,
            "gain": 0.03,
            "own_gain": -0.02,
            "bodies": {"polar": value},
            "failures": {b: [1, 2] for b in streaming.MAIN},
            "practice": {"order": ranking},
            "goal": {"after": value, "benefit": value / 4},
            "lags": [{"order": ranking, "order_40": ranking}, {"order": ranking, "order_40": None}],
        }

    def test_order_and_control_can_disagree(self):
        first = consequence.FIRST
        trials = [
            {
                k: self.row(j / 100 + (0.25 if k == "effect" else 0), 0.75 if k == "outcome" else 0.5)
                for k in first.cases
            }
            for j in range(len(cohort.FITS))
        ]
        summary = consequence.summarize(first, trials)
        change = summary["tests"]["effect-outcome"]
        self.assertAlmostEqual(change["gain"], 0.25)
        self.assertTrue(change["passed"])
        self.assertEqual(change["positive"], len(cohort.FITS))
        rank = summary["ordering"]["effect-outcome"]
        self.assertFalse(rank["passed"])
        self.assertAlmostEqual(rank["gain"], -0.25)
        reported = summary["records"]["parent"]
        self.assertEqual(reported["failures"]["polar"], [12, 24])
        self.assertIsNone(reported["lags"]["40"]["order_40"])
        self.assertAlmostEqual(reported["own_gain_effect"]["gain"], -0.02)
        with self.assertRaises(ValueError):
            consequence.summarize(first, trials[:-1])
        trials[-1].pop("parent")
        with self.assertRaises(ValueError):
            consequence.summarize(first, trials)
