import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab import bench, checkpoint
from lab.brains import load
from lab.life import Record, Segment
from lab.suite import DT, LIVES, Performance, memory, partial_scores, properties, segment_means
from research.tools.compare import differences
from research.tools.open_lives import public
from research.tools.paired import paired


def trajectory(*pieces):
    segments = []
    tick = 0
    for i, piece in enumerate(pieces):
        segments.append(Segment(tick, tick + len(piece), i, "start", "arm"))
        tick += len(piece)
    return Record(np.concatenate(pieces).astype(float), np.zeros(tick, dtype=np.uint8), segments)


def evaluation(*pieces):
    r = trajectory(*pieces)
    references = {
        policy: segment_means(trajectory(*(np.full(len(piece), level) for piece in pieces)), seconds=True)
        for policy, level in (("expert", 1), ("random", -1), ("still", 0))
    }
    return Performance([r], [references])


class MemoryTests(unittest.TestCase):
    def test_remembering_and_relearning_have_different_scores(self):
        second = round(1 / DT)
        trained = np.ones(60 * second)
        unknown = np.zeros(5 * second)
        early, late = np.ones(5 * second), np.ones(25 * second)
        for first, later in [(1, 0), (0, 1), (1, 1)]:
            p = evaluation(trained, unknown, np.r_[first * early, later * late])
            self.assertEqual(memory(p, first=1, again=2, before=0), (first, later))
        p = evaluation(trained * 0.1, unknown, np.r_[early, late])
        self.assertEqual(memory(p, first=1, again=2, before=0), (0, 0))

    def test_scaled_windows_cannot_include_the_next_body(self):
        for ticks in (1, 10, 26, 50, 51, 79, 125):
            p = evaluation(np.ones(ticks) / 4, np.ones(150))
            self.assertEqual(p.stretch(0, 0, 60), 0.25)
            self.assertEqual(p.stretch(0, 5, 30), 0.25)
            self.assertEqual(p.stretch(0, 0, 60, from_end=True), 0.25)

    def test_short_final_reference_bin_is_weighted_by_actual_ticks(self):
        step = round(1 / DT)
        p = evaluation(np.ones(step + 1))
        p.references[0]["expert"][0]["seconds"] = [1, 2]
        self.assertAlmostEqual(p.stretch(0, 0, 60), (step + 1) / (step + 2))

    def test_missing_blackout_is_unmeasured(self):
        self.assertIsNone(evaluation(np.ones(20))(0, tagged=True))

    def test_partial_runs_never_publish_an_overall_score(self):
        # One observation in each group previously sufficed for an overall score.
        lives = {
            "arm": {"final": 1, "learn": 1},
            "motor_flip": {"after": 1, "kept": 1, "held": 1},
            "plug_sensor": {"gain": 1},
            "blink": {"hidden": 1},
            "hear": {"final": 1},
            "pilot": {"final": 1},
            "rough_drone": {"final": 1},
        }
        scores = properties(lives)
        self.assertNotIn("overall", scores)
        self.assertEqual(partial_scores(lives, scores)["flight"], ["course"])
        self.assertIn("rough_pilot", partial_scores(lives, scores)["rough"])
        self.assertNotIn("state", partial_scores(lives, scores))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def once(self, label="test", stamp="worlds", spec="noise", scale=0.001, seed=2):
        return checkpoint.completed_life(
            self.root, label, stamp, spec, LIVES["tracker"].scaled(scale), seed, load(spec)(seed),
        )

    def test_records_roundtrip_and_inputs_are_isolated(self):
        original, hit, _ = self.once()
        self.assertFalse(hit)
        restored, hit, _ = self.once()
        self.assertTrue(hit)
        for field in ("valence", "tags"):
            np.testing.assert_array_equal(getattr(original, field), getattr(restored, field))
        for field in ("segments", "jerk", "stats", "faults", "seconds"):
            self.assertEqual(getattr(original, field), getattr(restored, field))
        for kwargs in ({"label": "other"}, {"seed": 3}, {"scale": .002}, {"stamp": "new"}, {"spec": "tumble"}):
            self.assertFalse(self.once(**kwargs)[1])

    def test_crashed_and_damaged_records_are_never_reused(self):
        broken = trajectory([0])
        broken.error = "test exception"
        with patch.object(checkpoint, "live", return_value=broken):
            self.assertFalse(self.once()[1])
        self.assertFalse(list(self.root.rglob("*.npz")))
        self.assertFalse(self.once()[1])
        next(self.root.rglob("*.npz")).write_bytes(b"unfinished")
        self.assertFalse(self.once()[1])
        self.assertTrue(self.once()[1])

    def test_bad_arguments_are_rejected_before_starting_workers(self):
        for kwargs in ({"jobs": -1}, {"scale": 0.0}, {"scale": float("nan")}, {"scale": 1e-8}):
            with self.assertRaises(ValueError):
                bench.run("noise", ["tracker"], [3], **kwargs)
        for seeds in ([], [-1], [1, 1]):
            with self.assertRaises(ValueError):
                bench.run("noise", ["tracker"], seeds)

    def test_result_names_keep_cohorts_separate(self):
        self.assertEqual(bench.result_name("steady", None, 1.0, 0, 3), "steady")
        self.assertEqual(bench.result_name("eyes:weights='random'", None, 1.0, 3, 3), "eyes-weightsrandom-seeds-3-5")
        with self.assertRaises(ValueError):
            bench.result_name("steady", "../other", 1, 0, 3)

    def test_repeating_in_another_order_matches_individual_seeds(self):
        args = dict(spec="noise", lives=["arm", "tracker"], seeds=[5, 3], scale=.001, quiet=True, resume="test")
        with patch.object(bench, "CACHE", self.root):
            first = bench.run(jobs=2, **args)
            second = bench.run(jobs=1, **args)
        self.assertEqual(first["seeds"], [5, 3])
        self.assertEqual(first, second)
        json.dumps(first, allow_nan=False)


class ReproductionTests(unittest.TestCase):
    def test_public_baselines_keep_neither_exam_data_nor_a_mixed_reference_scale(self):
        trial = {"brain": "noise", "seeds": [0, 1, 2], "scale": 1.0,
                 "scores": {"exam": .8}, "memory_v1": {"scores": {"exam": .9}},
                 "lives": {"tracker": {"metrics": {"learn": .1, "final": .2}},
                           "exam_boat": {"metrics": {"final": .8}},
                           "private": {"metrics": {"final": .8}}}}
        data = public(trial)
        self.assertEqual(list(data["lives"]), ["tracker"])
        self.assertNotIn("exam", json.dumps(data))
        self.assertNotIn("memory_v1", data)
        self.assertNotIn("overall", data["scores"])
        for seeds in ([3, 4, 5], list(range(6))):
            with self.assertRaises(ValueError):
                public({**trial, "seeds": seeds})
        trial["lives"]["motor_flip"] = {"metrics": {"kept": .8}}
        with self.assertRaisesRegex(ValueError, "legacy"):
            public(trial)

    def test_seed_pairing_requires_the_same_reference_group(self):
        run = {"brain": "x", "seeds": [0, 1, 2], "scale": 1, "lives": {"arm": {
            "metrics": {"final": .5}, "per_seed": [{"final": .2}, {"final": .5}, {"final": .8}],
        }}}
        other = copy.deepcopy(run)
        other["lives"]["arm"]["per_seed"].reverse()
        row = paired(run, other, seeds=[2, 1])["arm"]
        self.assertAlmostEqual(row["change"], -.3)
        self.assertEqual(len(row["deltas"]), 2)
        other["seeds"][0] = 3
        with self.assertRaisesRegex(ValueError, "seeds"):
            paired(run, other, seeds=[1, 2])

    def test_seeds_diagnostics_and_curves_matter_even_when_means_match(self):
        old = {"brain": "x", "seeds": [0, 1], "scale": 1, "lives": {"motor_flip": {
            "metrics": {"after": .5, "kept": .1}, "curve": [0, 1], "faults": 0,
            "per_seed": [{"after": 0, "kept": .2}, {"after": 1, "kept": 0}],
        }}}
        new = copy.deepcopy(old)
        row = new["lives"]["motor_flip"]
        row["metrics"].update(kept=.3, held=.2)
        for seed in row["per_seed"]:
            seed.update(kept=.3, held=.2)
        self.assertEqual(differences(old, new, True), ([], ["motor_flip"]))
        row["per_seed"].reverse()
        row["curve"].reverse()
        row["faults"] = 1
        errors, _ = differences(old, new, True)
        for text in ("per_seed", "curve", "faults"):
            self.assertTrue(any(text in problem for problem in errors))
