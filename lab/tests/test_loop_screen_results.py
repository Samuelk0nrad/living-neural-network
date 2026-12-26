"""Numerical and pairing checks for the fixed, offline development report."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import screen_results as study


class ScreenResults(TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(study.archive, "load", wraps=study.archive.load) as load,
            patch.object(study, "_read_displacement", wraps=study._read_displacement) as diagnostic,
        ):
            cls.data = study.summary()
            cls.panels = cls.data["panels"]
            cls.screens = [c.args[0].name for c in load.call_args_list]
            cls.diagnostics = [c.args[0].name for c in diagnostic.call_args_list]

    def test_reads_only_the_first_41_runs_and_their_24_control_diagnostics(self):
        pilots = (
            "effect-balanced",
            "effect-hold",
            "effect-smooth",
            "depth-base",
            "depth-wide",
            "magnitude-1",
            "magnitude-2",
            "magnitude-4",
        )
        transfer = (
            "transfer",
            "precision",
            "ramp-full-64",
            "ramp-low-64",
            "ramp-warm-64",
            "ramp-full-1024",
            "ramp-low-1024",
            "ramp-warm-1024",
        )
        three = ("effect", "effect-renew", "retain", *transfer)
        expected = [f"{k}-{i}.json.gz" for k in three for i in "abc"] + [f"{k}-a.json.gz" for k in pilots]
        self.assertCountEqual(self.screens, expected)
        self.assertCountEqual(self.diagnostics, [f"{k}-{i}-control.json.gz" for k in transfer for i in "abc"])
        self.assertEqual((self.data["screens"], self.data["diagnostics"]), (41, 24))
        for k, p in self.panels.items():
            self.assertEqual(len(p["fits"]), 1 if k in pilots else 3)
            self.assertEqual(set(p["act"]), {"no_action", *p["control"]["pulse1"]})
            if k in transfer:
                self.assertEqual(p["fits"], [2260100, 2260101, 2260102])
                self.assertEqual([x["seed"] for x in p["parents"]], [1240, 1241, 1242])
                self.assertNotIn("physics", p)
            else:
                self.assertEqual(p["parents"], [])
                self.assertNotIn("displacement", p)

    def test_scratch_effects_are_paired_before_averaging(self):
        p = self.panels["effect"]
        self.assertEqual(p["fits"], [2260000, 2260001, 2260002])
        self.assertAlmostEqual(p["act"]["relative"]["overall"]["mean"], -0.17919917669)
        self.assertEqual(p["physics"]["pulse1"]["single"]["overall"]["single"]["count"], 6240)
        comparisons = self.data["comparisons"]
        renewed = comparisons["effect-renew vs effect"]
        self.assertEqual(renewed["cold"]["reward"]["overall"]["blocks"], [0.0] * 3)
        self.assertEqual(renewed["effect"]["reward"]["overall"]["positive"], 2)
        self.assertAlmostEqual(renewed["effect"]["reward"]["overall"]["mean"], -0.04236, places=5)
        # Only the A fit of the white reference belongs in a one-fit comparison.
        hold = comparisons["effect-hold vs effect"]["matched"]["reward"]["overall"]
        self.assertEqual(len(hold["blocks"]), 1)
        self.assertAlmostEqual(hold["mean"], -0.24165, places=5)
        pulse = self.panels["magnitude-4"]["physics"]
        self.assertEqual(set(pulse), {"pulse1", "pulse4"})
        self.assertAlmostEqual(pulse["pulse4"]["strong"]["overall"]["single"]["skill"], 0.60927080105)

    def test_count_harm_on_the_same_start_and_report_it_separately_from_mean_reward(self):
        scratch = self.panels["retain"]["act"]
        self.assertAlmostEqual(scratch["no_action"]["overall"]["mean"], -0.26350125720)
        strong = scratch["keep_strong"]["overall"]
        self.assertEqual((strong["visits"], strong["below_no_action"]), (720, 473))
        self.assertEqual(strong["vs_no_action"]["negative"], 3)
        self.assertAlmostEqual(strong["vs_relative"]["mean"], -0.149280718933)
        act = self.panels["precision"]["act"]
        self.assertAlmostEqual(act["no_action"]["flight"]["mean"], -0.744987514336)
        self.assertAlmostEqual(act["no_action"]["thrust"]["mean"], -0.293580190424)
        row = act["finer"]["overall"]
        self.assertEqual((row["starts"], row["visits"], row["below_no_action"]), (160, 480, 164))
        self.assertEqual(row["below_no_action_by_fit"], [52, 57, 55])
        self.assertEqual(sum(act["finer"][k]["below_no_action"] for k in study.archive.FAMILIES), 164)
        self.assertAlmostEqual(row["vs_relative"]["mean"], 0.03906329480)
        self.assertEqual(row["vs_relative"]["positive"], 3)
        self.assertEqual(self.panels["transfer"]["act"]["keep_motion"], act["keep_motion"])
        self.assertEqual(self.panels["transfer"]["act"]["single"], act["relative"])

    def test_pooled_direction_and_target_diagnostics_have_distinct_denominators(self):
        p = self.panels["precision"]
        pulse = p["control"]["pulse1"]["finer"]
        single = pulse["overall"]["single"]
        self.assertEqual((single["count"], single["nonzero"]), (4160, 2291))
        self.assertAlmostEqual(single["direction"], 0.90908907673)
        self.assertAlmostEqual(single["skill"], 0.69884052655)
        self.assertAlmostEqual(single["gain"], 0.67769940811)
        self.assertAlmostEqual(pulse["overall"]["multi"]["skill"], 0.73636213483)
        self.assertAlmostEqual(pulse["flight"]["permuted"]["single"]["direction"], 0.4575127127)
        d = p["displacement"]
        self.assertEqual(d["shapes"]["arm"], {"family": "arm", "sensors": 8, "motors": 4})
        self.assertEqual(d["options"], {"seed": 2321000, "batch": 16, "batches": 6})
        target = d["control"]["finer"]["flight"]["target"]
        self.assertEqual(
            (target["pairs"], target["zero_pairs"], target["count"], target["nonzero"]), (192, 92, 384, 200)
        )
        self.assertAlmostEqual(target["direction"], 0.55342940631)
        self.assertAlmostEqual(target["skill"], -30.49272318295)
        self.assertAlmostEqual(target["gain"], 5.56568433553)
        self.assertAlmostEqual(target["fraction_energy"], 0.00007631183723, places=12)
        self.assertEqual(target["vs_parent"]["direction"]["negative"], 3)
        self.assertEqual(target["vs_parent"]["skill"]["positive"], 3)
        pairs = self.data["precision_pairs"]
        self.assertAlmostEqual(pairs["finer vs read_finer"]["reward"]["mean"], 0.02518335174)
        self.assertEqual(pairs["finer vs finer_shuffled"]["single"]["skill"]["positive"], 3)
        self.assertEqual(pairs["finer vs keep_motion"]["reward"]["positive"], 1)

    def test_ramp_uses_its_own_parent_and_both_rate_controls(self):
        p = self.panels["ramp-warm-64"]["displacement"]
        self.assertEqual(p["options"]["batches"], 3)
        self.assertAlmostEqual(p["physics"]["arm"]["target"]["direction"], 0.83874386930)
        self.assertAlmostEqual(
            self.panels["precision"]["displacement"]["physics"]["arm"]["target"]["direction"], 0.82384644181
        )
        pairs = self.data["comparisons"]
        early = pairs["ramp-warm-64 vs ramp-full-64"]["finer"]
        self.assertAlmostEqual(early["reward"]["overall"]["mean"], 0.03883984947)
        self.assertAlmostEqual(early["target"]["arm"]["direction"]["mean"], 0.05596763970)
        self.assertAlmostEqual(early["target"]["flight"]["direction"]["mean"], -0.03370547671)
        self.assertEqual(early["target"]["thrust"]["direction"]["negative"], 3)
        late = pairs["ramp-warm-1024 vs ramp-low-1024"]
        self.assertAlmostEqual(late["finer"]["reward"]["overall"]["mean"], 0.07720341729)
        self.assertTrue(all(r["reward"]["overall"]["positive"] == 3 for r in late.values()))
        self.assertTrue(all(r["target"]["arm"]["direction"]["mean"] < 0 for r in late.values()))

    def test_render_from_json_without_reading_archives_again(self):
        with patch.object(study.archive, "load", side_effect=AssertionError):
            report = study.results(json.loads(json.dumps(self.data, allow_nan=False, sort_keys=True)))
        self.assertEqual(report, study.results(self.data))
        for phrase in ("5/8 precision", "0/24", "473/720", "164/480", "0.909 / 0.699", "Ramp − low", "92/192"):
            self.assertIn(phrase, report)
        for phrase in ("accuracy", "winner", ";", ":"):
            self.assertNotIn(phrase, report.lower())


class PairingChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = study.archive.load(study.ROOT / "screens" / "precision-a.json.gz")
        cls.diag = study._read_displacement(study.ROOT / "displacement" / "precision-a-control.json.gz")

    def test_reject_unmatched_training_and_replay(self):
        seen = {}
        study._screen(self.doc, "precision", 0, seen)
        for path, key, bad in (
            ((), "name", "precision-b"),
            (("manifest", "study"), "seed", 2260101),
            (("manifest", "parent"), "sha256", "0" * 64),
            (("manifest", "files"), "control-keep_motion.npz", "0" * 64),
            (("replay",), "seed", 2320010),
            (("replay",), "steps", 96),
            (("report", "control", "act", "raw", "no_action", "mean"), 0, 9.0),
        ):
            doc = deepcopy(self.doc)
            obj = doc
            for name in path:
                obj = obj[name]
            obj[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                study._screen(doc, "precision", 0, seen)

    def test_reject_swapped_diagnostics_weights_options_and_inconsistent_totals(self):
        flight = ("results", "flight")
        target = (*flight, "by_lesson", "finer", "target")
        for path, key, bad in (
            ((), "name", "precision-b"),
            ((), "stage", "physics"),
            ((), "manifest_sha256", "0" * 64),
            (("weights",), "parent", "0" * 64),
            (("weights",), "read", "0" * 64),
            (("options",), "batches", 3),
            ((*flight, "protocol"), "seed", 2321000),
            ((*flight, "protocol"), "fit", 2260102),
            ((*flight, "protocol", "shape"), "motors", 4),
            (target, "direction", 0.6),
            (target, "fraction_weight", 1.0),
            ((*target, "totals"), "count", 200),
            ((*target, "totals"), "zero_pairs", 0),
            ((*target, "totals"), "error_sq", float("nan")),
        ):
            diag = deepcopy(self.diag)
            obj = diag
            for name in path:
                obj = obj[name]
            obj[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                study._displacement(diag, self.doc, "precision", study.PRECISION, {})
