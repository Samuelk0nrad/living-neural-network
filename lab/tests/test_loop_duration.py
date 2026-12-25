"""Preserve training blocks and causal controls when scaling experience."""

from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import duration as d


class Learning(TestCase):
    def test_followup_changes_only_the_probability_on_the_same_tape(self):
        for i in d.FITS:
            for parent in d.PARENTS:
                before = d.schedule(parent + "_mixed", i)
                after = d.schedule(parent + "_changing", i)
                self.assertEqual(before.variety, 13)
                self.assertEqual(after, replace(before, variety=12))
                self.assertEqual(d.path(parent + "_changing", i).parent.parent, d.FREQUENCY_ROOT)
            self.assertTrue(set(d.starts(i)).isdisjoint(d.starts(i, d.FOLLOWUP)))
            self.assertNotEqual(d.trial(i), d.trial(i, d.FOLLOWUP))
        self.assertEqual(d.starts(1251, d.FOLLOWUP)[-1], 1100095)
        self.assertEqual(d.FOLLOWUP.target, "long_changing")
        self.assertEqual(d.ORIGINAL.target, "long_mixed")

    def test_exact_matched_experience(self):
        for j, i in enumerate(d.FITS):
            configs = [d.schedule(k, i) for k in d.CONTINUATIONS]
            for k, c in zip(d.CONTINUATIONS, configs, strict=True):
                expected = d.utility.schedule(k.split("_")[1], d.utility.FITS[j])
                self.assertEqual(c, replace(expected, seed=i, stream=1060000 + j))
                self.assertEqual(replace(c, variety=10), configs[0])
            self.assertEqual([x.variety for x in configs], [10, 13, 10, 13])
            self.assertEqual(d.starts(i), tuple(range(1070000 + 8 * j, 1070008 + 8 * j)))
            self.assertEqual(d.rank(i), 1020 + j)
        for k, i in (("long", 1240), ("short_mixed", 1239), ("long_changed", 1251)):
            with self.assertRaises(ValueError):
                d.schedule(k, i)
        with self.assertRaises(ValueError):
            d.fit("long", 1240, resume=True)

    def test_extra_parents_keep_the_scaling_sample_closed(self):
        self.assertEqual(d.capacity.FITS, tuple(range(1240, 1248)))
        for i, stage in product(d.FITS, d.capacity.STAGES):
            cfg = d.post.schedule(i) if stage == "online" else d.capacity.pretraining.schedule(i)
            self.assertEqual(
                d.capacity.schedule("longer", i, stage),
                replace(cfg, pretrain=cfg.pretrain * 4, updates=cfg.updates * 4),
            )
            root = d.capacity.ROOT if i in d.capacity.FITS else d.ROOT
            self.assertIn(root, d.capacity.path("longer", i, stage).parents)
            if i not in d.capacity.FITS:
                with self.assertRaises(ValueError):
                    d.capacity.seeds(i)

    def test_foreign_source_or_log_is_rejected(self):
        k, i = "long_mixed", 1240
        src = {"seed": i, "step": 12288, "sha256": "aa" * 32}
        history = np.zeros((6, 7))
        history[:, 0] = np.arange(512, 3073, 512)
        info = {"recipe": asdict(d.schedule(k, i)), "step": 3072, "history": history, "source": src}
        with patch.object(d.archive, "digest", return_value=src["sha256"]), patch.object(d.policy, "load") as loader:
            net = type("Net", (), {"count": 101640})()
            loader.return_value = (net, info)
            self.assertIs(d.model(k, i), net)
            for diff in [
                {"source": dict(src, seed=1241)},
                {"source": dict(src, step=3072)},
                {"source": dict(src, sha256="bb" * 32)},
                {"step": 1536},
                {"history": history[::-1]},
                {"recipe": asdict(d.schedule("long_visible", i))},
            ]:
                with self.subTest(diff=diff), self.assertRaises(ValueError):
                    loader.return_value = net, info | diff
                    d.model(k, i)


class PairedVisits(TestCase):
    def test_two_independent_sets_of_starts_and_prespecified_contrasts(self):
        i = d.FITS[0]
        plan = d.FOLLOWUP
        with patch.object(d.archive, "digest", return_value="d" * 64):
            trial = d.metadata(i, plan) | {k: np.zeros(s) for k, s in d.shapes(plan).items()}
            d.check(i, trial, plan)
            with self.assertRaises(ValueError):
                d.check(i, trial)
        rows = {k: np.stack([trial[k]] * 12, axis=1) for k in d.shapes(plan)}
        for k, r in {"short_mixed": 0.25, "short_changing": 0.15, "long_mixed": 0.10, "long_changing": 0.60}.items():
            idx = plan.cases.index(k)
            rows["reversal"][idx, ..., 0, 2] = r
            rows["goals"][idx, ..., 3] = r
        result = d.summarize(rows, plan)
        self.assertEqual(set(result["tests"]), {"versus_short", "versus_mixed", "versus_rank", "reversal_rank"})
        self.assertAlmostEqual(result["changes"]["reversal"]["interaction"]["gain"], 0.6)
        self.assertAlmostEqual(result["tests"]["versus_mixed"]["gain"], 0.5)
        self.assertEqual(result["tests"]["reversal_rank"]["positive"], 12)
        self.assertFalse(result["tests"]["versus_rank"]["passed"])
        self.assertIn("frequency-design.md", d.results(result, plan))

    def test_controlled_start_and_feedback(self):
        i = d.FITS[0]
        with patch.object(d.archive, "digest", return_value="d" * 64):
            data = d.metadata(i) | {k: np.zeros(s) for k, s in d.shapes().items()}
            d.check(i, data)
            for k, index, x in [
                ("sources", 3, "a" * 64),
                ("starts", 2, 123),
                ("lag", (0, 1, 1, 0, 1), 0.2),
                ("switch", (1, 2, 0, 3), 0.2),
                ("values", (0, 0, 0, 2, 3), 0.25),
                ("values", (0, 0, 0, 1, 4), 2),
                ("reversal", (0, 3, 2, 1, 0), 0.5),
                ("reversal", (1, 1, 0, 0, 2), 0.2),
                ("moving", (1, 1, 0), np.nan),
            ]:
                bad = np.array(data[k], copy=True)
                bad[index] = x
                with self.subTest(key=k), self.assertRaises(ValueError):
                    d.check(i, data | {k: bad})

    def test_interaction_uses_paired_differences(self):
        data = {k: np.zeros((n, len(d.FITS), *tail)) for k, (n, *tail) in d.shapes().items()}
        delta = np.arange(1, 13) * 0.01
        idx = d.CASES.index("long_mixed")
        data["values"][idx, ..., :3] = delta[:, None, None, None, None]
        data["lag"][idx, ..., :3] = delta[:, None, None, None, None]
        data["switch"][idx, ..., 3] = delta[:, None, None]
        data["goals"][idx, ..., 3] = delta[:, None, None]
        data["reversal"][idx, ..., 0, 2] = delta[:, None, None]
        result = d.summarize(data)
        self.assertEqual(set(result["tests"]), set(d.TESTS))
        for test in result["tests"].values():
            self.assertTrue(test["passed"])
            self.assertEqual(test["positive"], 12)
        for field in ("ordinary", "reversal", "feedback"):
            np.testing.assert_allclose(result["changes"][field]["interaction"]["blocks"], delta)
        self.assertIn("Short mixed", d.results(result))

    def test_archive_replay_compares_every_trial(self):
        i = d.FITS[0]

        class Local:
            @staticmethod
            def map(fn, inputs):
                def outputs(item):
                    if item[2] is not None:
                        return np.zeros((8, 5))
                    return tuple(np.zeros(d.shapes()[k][2:]) for k in d.utility.RISK)

                return map(outputs, inputs)

        with (
            TemporaryDirectory() as root,
            patch.object(d, "ROOT", Path(root)),
            patch.object(d.archive, "digest", return_value="d" * 64),
        ):
            d.collect(Local, i, resume=False, replay=False)
            with self.assertRaises(FileExistsError):
                d.collect(Local, i, resume=False, replay=False)
            d.collect(Local, i, resume=True, replay=False)
            d.collect(Local, i, resume=False, replay=True)
            data = d.read(i)
            data["values"][1, 2, 1, 0, 4] = 0.1
            d.archive.output(d.trial(i), **data)
            with self.assertRaises(AssertionError):
                d.collect(Local, i, resume=False, replay=True)
