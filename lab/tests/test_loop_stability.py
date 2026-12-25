"""Verify the model, body, delay and replication axes in the failure audit."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import cohort, duration, stability


def labelled(seed, plan):
    """Only the delayed cartpole varies. One of the twelve paired differences is zero."""
    i = seed - 1240
    data = np.zeros((7, 11, 2, 8, 5))
    data[plan.cases.index("short"), 3, 1, :, 3] = 5
    data[plan.cases.index("long"), 3, 1, :, 3] = i
    data[plan.cases.index("long"), 3, 1, :, 0] = (i - 5) / 8
    return {"values": data}


class Stability(TestCase):
    def test_hand_labelled_first_block_does_not_exchange_models_and_bodies(self):
        rows = stability._trained(duration.ORIGINAL, (1240,))
        expected = {
            "short": {"raw_drone": (81, 86), "cartpole": (38, 32), "quad": (71, 71)},
            "long": {"raw_drone": (80, 86), "cartpole": (31, 26), "quad": (70, 78)},
            "long_mixed": {"raw_drone": (90, 92), "cartpole": (33, 28), "quad": (72, 75)},
        }
        for case, counts in expected.items():
            row = stability._record(rows[case])
            self.assertEqual(row["ordinary"], {b: x for b, (x, _) in counts.items()})
            self.assertEqual(row["delayed_failures"], {b: y for b, (_, y) in counts.items()})
            self.assertEqual(row["total"], {"short": 379, "long": 371, "long_mixed": 390}[case])
        self.assertEqual(stability._record(rows["long"])["clear"], {"raw_drone": 0, "cartpole": 2, "quad": 0})

    def test_resample_whole_paired_blocks_and_count_only_strict_tradeoffs(self):
        with patch.object(duration, "read", side_effect=labelled):
            rows = stability._trained(duration.ORIGINAL)
        change = stability._contrast(rows["long"], rows["short"])
        delta = np.arange(12) - 5
        cart = change["bodies"]["cartpole"]
        np.testing.assert_array_equal(cart["0"]["events"]["blocks"], np.zeros(12))
        np.testing.assert_array_equal(cart["40"]["events"]["blocks"], delta)
        np.testing.assert_array_equal(cart["both"]["reward"]["blocks"], delta / 16)
        np.testing.assert_array_equal(change["events"]["blocks"], delta / 6)
        np.testing.assert_array_equal(change["reward"]["blocks"], delta / 48)
        np.testing.assert_array_equal(change["primary"]["blocks"], delta / 112)
        self.assertEqual((change["more_with_higher"], change["fewer_with_lower"]), (6, 5))
        draws = np.random.default_rng(12009).integers(12, size=(20000, 12))
        limits = np.quantile(delta[draws].mean(1) / 6, [0.025, 0.975])
        np.testing.assert_allclose([change["events"]["low"], change["events"]["high"]], limits)
        with self.assertRaisesRegex(ValueError, "all paired training blocks"):
            stability._contrast(rows["long"][:-1], rows["short"][:-1])

    def test_only_matched_files_and_separate_starts_enter_the_report(self):
        read = duration.read

        def visits(seed, plan):
            return read(seed, plan) if seed == 1240 else labelled(seed, plan)

        with patch.object(duration, "read", side_effect=visits) as reader:
            study = stability.summary()
        self.assertEqual(
            [call.args for call in reader.call_args_list],
            [(i, plan) for plan in (duration.ORIGINAL, duration.FOLLOWUP) for i in cohort.FITS],
        )
        archived = json.dumps(study, allow_nan=False, sort_keys=True)
        self.assertEqual(
            set(study["duration"]["changes"]),
            {"long-short", "long_mixed-long", "long_visible-long", "long_mixed-long_visible", "long_mixed-short"},
        )
        self.assertEqual(
            set(study["frequency"]["changes"]),
            {"long-short", "long_mixed-long", "long_changing-long_mixed", "long_mixed-short"},
        )
        # Both viewer archives are real. Even the same Long Mixed file gets different starts in the two studies.
        original, followup = study["duration_fixed"], study["frequency_fixed"]
        self.assertEqual(list(original["changes"]), ["long_mixed-long"])
        self.assertEqual(list(followup["changes"]), ["long_changing-long_mixed"])
        self.assertEqual(original["records"]["long"]["total"], 4506)
        self.assertEqual(original["records"]["long_mixed"]["total"], 4559)
        self.assertEqual(followup["records"]["long_mixed"]["total"], 4614)
        self.assertEqual(followup["records"]["long_changing"]["total"], 4565)
        difference = original["changes"]["long_mixed-long"]
        self.assertAlmostEqual(difference["events"]["gain"], 53 / 576)
        self.assertAlmostEqual(difference["bodies"]["quad"]["40"]["events"]["gain"], -58 / 96)
        self.assertAlmostEqual(difference["bodies"]["raw_drone"]["both"]["events"]["gain"], 76 / 192)
        self.assertAlmostEqual(difference["primary"]["gain"], -0.0031548846891088)
        report = stability.results(study)
        self.assertEqual(stability.results(json.loads(archived)), report)
        self.assertIn("Raw drone | Cartpole | Quad | Total events", report)
        self.assertIn("| Short | 167 | 70 | 142 | 379 | 0.2679 |", report)
        self.assertIn("| Long | 166 | 57 | 148 | 371 | 0.3125 |", report)
        self.assertIn("| Long Mixed | 182 | 61 | 147 | 390 | 0.3024 |", report)
        self.assertIn("Long Mixed | 1048 / 1095 | 321 / 351 | 855 / 889 | 4559 | 0 / 6 / 0", report)
        self.assertIn("4,559 events against 4,506", report)
        self.assertIn("0.396 [0.172, 0.609] for Raw drone", report)
        self.assertIn("Long Changing − Long Mixed", report)
        self.assertIn("Long Mixed − Long Visible", report)
        self.assertIn("stability-design.md", report)

    def test_missing_observations_never_produce_a_partial_report(self):
        with patch.object(duration, "read", side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError):
            stability.summary()
