"""Portable checks of the exploratory closed-loop reach records."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lab.continual.loop import reach_probe as probe


class ReachProbe(TestCase):
    def test_report_and_sources_round_trip(self):
        data = probe.summary()
        read_back = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
        report = (probe.cohort.FOLDER / "reach-probe.md").read_text()
        self.assertEqual(probe.results(read_back), report)
        self.assertEqual(probe.results(data), report)
        self.assertEqual(probe.validate(), {"local-study/reach/link-world.npz": probe.archive.digest(probe.path())})
        self.assertEqual(len(data["sources"]), 9)
        self.assertEqual(data["sources"][2]["sha256"], probe.LIVE_SHA)

    def test_selection_and_repeated_visits(self):
        evidence = probe.read()
        bounds = evidence["lower"]
        candidates = np.flatnonzero(bounds > 0.15)
        self.assertEqual(len(candidates), 521)
        selected = candidates[candidates >= 80][:80]
        self.assertEqual((selected[0], selected[-1]), (82, 652))
        np.testing.assert_array_equal(evidence["rows"], np.r_[0:80, selected])
        self.assertEqual(evidence["zero"].shape[0], 1)
        self.assertEqual(evidence["random"].shape[0], 1)
        self.assertEqual(evidence["online"].shape[:2], (3, 160))
        data = probe.summary()
        ordinary, challenge = data["ordinary"], data["challenge"]
        self.assertEqual((ordinary["events"], challenge["events"]), (30, 28))
        self.assertEqual(ordinary["cases"]["online"]["held_by_fit"], [65, 68, 67])
        self.assertEqual(challenge["cases"]["online"]["held_by_fit"], [67, 66, 59])
        self.assertEqual(challenge["cases"]["online"]["beat"], 231)
        self.assertEqual(challenge["cases"]["online"]["improved"], 240)
        self.assertEqual([challenge["cases"][k]["held"] for k in probe.CASES], [0, 0, 2, 117, 192, 13, 0, 0, 0, 11])

    def test_intervals_keep_the_three_fits_of_each_start_together(self):
        evidence = probe.read()
        reward = probe.FIELDS.index("reward")
        gain = (evidence["online"][:, 80:, reward].astype(float) - evidence["goals"][:, 80:, reward]).mean(0)
        counts = np.random.default_rng(4939000).multinomial(80, np.full(80, 1 / 80), size=8192)
        expected = np.quantile(counts @ gain / 80, [0.025, 0.975])
        actual = probe.summary()["challenge"]["gaps"]["online"]["goals"]["reward"]
        np.testing.assert_allclose(actual, [gain.mean(), *expected], atol=1e-12, rtol=0)

    def test_modified_sources_selection_and_outcomes_rejected(self):
        with TemporaryDirectory() as work, np.load(probe.path(), allow_pickle=False) as original:
            data = dict(original)
            for key, index, value, error in (
                ("sources", (), "[]", "sources"),
                ("rows", 80, 81, "selection"),
                ("online", (0, 80, probe.FIELDS.index("held")), 2, "hold"),
                ("cut1", (1, 23, probe.FIELDS.index("reward")), 0.1, "evidence digest"),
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
