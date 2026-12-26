"""Portable checks of the exploratory arm switch screen."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import reach_switch as probe


class ReachSwitch(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = probe.summary()

    def test_report_and_sources_round_trip(self):
        report = (probe.cohort.FOLDER / "reach-switch.md").read_text()
        read_back = json.loads(json.dumps(self.data, sort_keys=True, allow_nan=False))
        self.assertEqual(probe.results(read_back), report)
        self.assertEqual(probe.results(self.data), report)
        expected = {"local-study/reach-switch/link-world.npz": probe.archive.digest(probe.path())}
        self.assertEqual(probe.validate(), expected)
        self.assertEqual([s["sha256"] for s in self.data["sources"]], list(probe.CHECKPOINTS))
        with (
            patch.object(probe.archive, "digest", return_value="changed"),
            self.assertRaisesRegex(ValueError, "checkpoint 1240"),
        ):
            probe.read()

    def test_selection_and_common_prefix(self):
        evidence = probe.read()
        candidates = np.flatnonzero(evidence["lower"] > 0.15)
        self.assertEqual(len(candidates), 523)
        selected = candidates[candidates >= 80][:80]
        self.assertEqual((selected[0], selected[-1]), (94, 716))
        np.testing.assert_array_equal(evidence["rows"], np.r_[0:80, selected])
        np.testing.assert_array_equal(evidence["ports"], np.random.default_rng(4929100).integers(2, size=160))
        self.assertEqual(evidence["pre"].shape, (3, 160, 25))
        ordinary, challenge = self.data["ordinary"], self.data["challenge"]
        self.assertEqual((ordinary["suppressed"], challenge["suppressed"]), (39, 34))
        self.assertEqual((ordinary["port1"], challenge["port1"]), (40, 48))
        self.assertEqual(ordinary["pre_by_fit"], [68, 71, 68])
        self.assertEqual(challenge["pre_by_fit"], [66, 61, 63])
        self.assertEqual((ordinary["pre"], challenge["pre"]), (207, 190))
        self.assertEqual((ordinary["stable"], challenge["stable"]), (168, 130))

    def test_all_conditions_and_failed_recoveries(self):
        for panel, active, replay, failures, matched, stable in (
            (
                "challenge",
                [153, 169, 166, 152, 166],
                [153, 130, 126, 155, 148],
                [37, 21, 24, 38, 24],
                [23, 2, 4, 10, 2],
                [(0, 0, 0), (44, 30, 1), (34, 25, 3), (13, 3, 0), (52, 40, 1)],
            ),
            (
                "ordinary",
                [185, 195, 189, 181, 181],
                [185, 123, 119, 164, 146],
                [22, 12, 18, 26, 26],
                [17, 3, 1, 5, 6],
                [(0, 0, 0), (48, 39, 3), (55, 45, 1), (19, 8, 1), (77, 58, 5)],
            ),
        ):
            rows = [self.data[panel]["cases"][k] for k in probe.CASES]
            self.assertEqual([r["active"]["held"] for r in rows], active)
            self.assertEqual([r["replay"]["held"] for r in rows], replay)
            self.assertEqual([r["active"]["failed"] for r in rows], failures)
            self.assertEqual([r["at_exit"]["reference"] for r in rows], matched)
            keys = ("visits", "active", "reference")
            self.assertEqual([tuple(r["stable_exit"][k] for k in keys) for r in rows], stable)
            self.assertIsNone(rows[0]["stable_exit"]["advantage"])
            for row in rows:
                a = row["active"]
                self.assertEqual(a["held"], a["uninterrupted"] + a["recovered"])
                self.assertEqual(a["exits"], a["recovered"] + a["failed"])
                self.assertEqual(row["at_exit"]["visits"], a["exits"])
                self.assertEqual(row["at_exit"]["active"], a["recovered"])
        half = self.data["challenge"]["cases"]["half1"]["at_switch"]["advantage"]
        self.assertLess(half["mean"], 0)
        self.assertGreater(half["interval"][1], 0)

    def test_stable_exit_bootstrap_resamples_starts_with_all_fits(self):
        data = probe.read()
        pre = (data["pre"][:, 80:] <= 0.10).all(-1)
        flags = np.unpackbits(data["outside"], axis=-1)[..., 80:, :100].astype(bool)
        stable = pre & ~flags[0, 0].any(-1)
        active, _, matched = flags[1]
        mask = stable & active.any(-1)
        delta = matched[..., -25:].any(-1).astype(int) - active[..., -25:].any(-1)
        counts = np.random.default_rng(4939100).multinomial(80, np.full(80, 1 / 80), size=8192)
        totals = counts @ mask.sum(0)
        samples = (counts @ (delta * mask).sum(0)) / totals
        actual = self.data["challenge"]["cases"]["reverse1"]["stable_exit"]["advantage"]
        np.testing.assert_allclose(actual["interval"], np.quantile(samples, [0.025, 0.975]), atol=1e-12, rtol=0)
        self.assertAlmostEqual(actual["mean"], 29 / 44)
        self.assertEqual(actual["valid"], 8192)
        self.assertEqual(self.data["ordinary"]["cases"]["swap"]["replay"]["from_exit"]["valid"], 8191)
        self.assertEqual(self.data["ordinary"]["cases"]["reverse2"]["replay"]["from_event"]["valid"], 8190)

    def test_repeated_and_late_exits(self):
        # Tick 74 leaves exactly 25 samples to recover. Tick 75 leaves only 24.
        flags = np.zeros((1, 4, 100), bool)
        flags[0, 1, 74] = flags[0, 2, 75] = True
        flags[0, 3, [0, 49]] = True
        pre = np.ones((1, 4), bool)
        row = probe._outcomes(flags, np.zeros_like(pre, float), pre, np.ones((1, 4)))
        self.assertEqual((row["uninterrupted"], row["exits"], row["recovered"], row["failed"]), (1, 3, 2, 1))
        self.assertAlmostEqual(row["from_exit"]["mean"], (1 + 74 * 0.04) / 2)
        self.assertAlmostEqual(row["from_event"]["mean"], (4 + 75 * 0.04) / 2)
        self.assertAlmostEqual(row["seconds_out"]["mean"], 0.04)

    def test_modified_records_rejected(self):
        with TemporaryDirectory() as work, np.load(probe.path(), allow_pickle=False) as original:
            data = dict(original)
            for key, index, value, error in (
                ("sources", (), "[]", "sources"),
                ("rows", 80, 81, "selection"),
                ("ports", 1, 1 - data["ports"][1], "port selection"),
                ("outside", (1, 2, 0, 0, 0), data["outside"][1, 2, 0, 0, 0] ^ 128, "matched exits|first exit"),
                ("outside", (1, 1, 0, 0, -1), 1, "bit padding"),
                ("diagnostics", (1, 2, 3, 3), 0.75, "evidence digest"),
                ("pre", (2, 10, 4), np.nan, "pre"),
            ):
                with self.subTest(key=key):
                    changed = data[key].copy()
                    changed[index] = value
                    np.savez(probe.path(Path(work)), **{**data, key: changed})
                    with self.assertRaisesRegex(ValueError, error):
                        probe.read(Path(work))

    def test_missing_and_extra_records_rejected(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            with self.assertRaisesRegex(ValueError, "record set"):
                probe.validate(folder)
            probe.path(folder).write_bytes(probe.path().read_bytes())
            (folder / "extra").touch()
            with self.assertRaisesRegex(ValueError, "record set"):
                probe.validate(folder)
