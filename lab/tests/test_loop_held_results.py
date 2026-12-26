"""Pairing, pooling and offline reproducibility of the fixed private duration study."""

import gzip
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import held_results as study


class HeldResults(TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(study.archive, "load", wraps=study.archive.load) as load,
            patch.object(study.screens, "_read_displacement", wraps=study.screens._read_displacement) as diagnostic,
        ):
            cls.data = study.summary()
            calls = load.call_args_list + diagnostic.call_args_list
            cls.paths = [c.args[0].relative_to(study.ROOT).as_posix() for c in calls]
        cls.short, cls.long = (cls.data["diagonal"][cell] for cell in ("1-1", "8-8"))

    def test_exact_inventory_and_file_identities(self):
        names = [f"held-{t}-{t}-{s}" for t in (1, 8) for s in "abc"] + ["held-1-8-a", "held-8-1-a"]
        expected = [f"screens/{n}.json.gz" for n in names]
        expected += [
            f"{directory}/{name}-{stage}.json.gz"
            for directory in ("displacement", "displacement-320ms")
            for name in names
            for stage in ("physics", "control")
        ]
        self.assertCountEqual(self.paths, expected)
        self.assertEqual((self.data["screens"], self.data["diagnostics"]), (8, 32))
        self.assertEqual(
            study.validate(),
            {f"local-study/{path}": hashlib.sha256((study.ROOT / path).read_bytes()).hexdigest() for path in expected},
        )

    def test_three_paired_fits_and_real_64_step_returns(self):
        self.assertEqual(self.data["replay"]["steps"], 64)
        self.assertEqual(self.short["fits"], [2400111, 2401111, 2402111])
        self.assertEqual(self.long["fits"], self.short["fits"])
        self.assertEqual([p["seed"] for p in self.short["parents"]], [1240, 1241, 1242])
        self.assertEqual(self.long["parents"], self.short["parents"])
        self.assertEqual(self.short["act"]["no_action"], self.long["act"]["no_action"])
        self.assertAlmostEqual(self.short["act"]["no_action"]["overall"]["mean"], -0.17812373749)
        self.assertEqual(self.long["act"]["keep"]["overall"]["below_no_action_by_fit"], [57, 47, 45])
        self.assertAlmostEqual(self.long["act"]["keep"]["flight"]["mean"], -0.734078709977)
        expected = {"plain": 0.05848838697, "light": 0.06344484293, "keep": 0.05868502999, "motion": 0.04547511226}
        self.assertEqual(self.data["paired"].keys(), expected.keys())
        for lesson, value in expected.items():
            paired = self.data["paired"][lesson]["act"]
            self.assertAlmostEqual(paired["overall"]["mean"], value)
            self.assertEqual(paired["overall"]["positive"], 3)
            for family in ("overall", "base", "mechanism", "arm", "flight", "thrust"):
                a, b = [p["act"][lesson][family] for p in (self.long, self.short)]
                self.assertEqual(a["starts"], 160 if family == "overall" else 32)
                blocks = [x - y for x, y in zip(a["blocks"], b["blocks"], strict=True)]
                self.assertEqual(paired[family]["blocks"], blocks)
        self.assertEqual(self.data["paired"]["light"]["act"]["flight"]["negative"], 2)
        self.assertLess(self.data["paired"]["motion"]["act"]["thrust"]["mean"], 0)

    def test_fit_a_controls_never_borrow_the_diagonal_mean(self):
        cells = self.data["factorial"]
        self.assertEqual(set(cells), {"1-1", "1-8", "8-1", "8-8"})
        for cell, panel in cells.items():
            self.assertEqual(panel["fits"], [2400111])
            self.assertEqual(panel["runs"], [f"held-{cell}-a"])
            self.assertEqual(panel["physics"], cells[f"{cell[0]}-1"]["physics"])
            self.assertEqual(panel["act"]["plain"], cells[f"{cell[0]}-1"]["act"]["plain"])
            reference = self.short if cell[0] == "1" else self.long
            fit_a = reference["act"]["plain"]["overall"]["blocks"][0]
            self.assertEqual(panel["act"]["plain"]["overall"]["mean"], fit_a)
        effects = self.data["simple_effects"]
        self.assertEqual(effects["1-8 vs 1-1"]["plain"]["overall"], 0)
        self.assertEqual(effects["8-8 vs 8-1"]["plain"]["overall"], 0)
        self.assertAlmostEqual(effects["8-8 vs 8-1"]["keep"]["overall"], 0.0446540956)
        self.assertAlmostEqual(effects["8-1 vs 1-1"]["keep"]["overall"], -0.00525, places=5)
        self.assertAlmostEqual(cells["1-8"]["control"]["320ms"]["motion"]["overall"]["target"]["skill"], 0.122718625)

    def test_refuse_an_unpaired_contrast(self):
        for field in ("fits", "parents"):
            altered = self.short | {field: list(reversed(self.short[field]))}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "paired"):
                study._contrast(self.long, altered)

    def test_common_labels_keep_both_stages_and_distinct_pulse_denominators(self):
        for panel in (self.short, self.long):
            for stage in ("physics", "control"):
                self.assertEqual(set(panel[stage]), {"40ms", "320ms"})
                for label in panel[stage]:
                    self.assertEqual(set(panel[stage][label]), {"plain", "light", "keep", "motion"})
                    row = panel[stage][label]["keep"]
                    self.assertEqual(row["overall"]["all"]["count"], 6656)
                    self.assertEqual(row["overall"]["target"]["count"], 1536)
                    self.assertEqual(row["overall"]["target"]["pairs"], 640)
            self.assertEqual(panel["pulse"]["control"]["40ms"]["keep"]["count"], 4160)
        self.assertNotIn("320ms", self.short["pulse"]["control"])
        self.assertIn("320ms", self.long["pulse"]["control"])
        self.assertAlmostEqual(self.long["pulse"]["control"]["40ms"]["keep"]["skill"], -4.41164973636)
        before = self.long["physics"]["320ms"]["keep"]["overall"]["target"]
        self.assertAlmostEqual(before["direction"], 0.7546852222)
        self.assertAlmostEqual(before["skill"], 0.23169968552)
        post = self.long["control"]["320ms"]["keep"]
        self.assertAlmostEqual(post["overall"]["target"]["direction"], 0.73747292362)
        self.assertAlmostEqual(post["flight"]["target"]["skill"], -0.22977150601)
        self.assertAlmostEqual(post["overall"]["all"]["gain"], 0.52436270554)
        self.assertAlmostEqual(self.long["control"]["40ms"]["keep"]["overall"]["target"]["gain"], 20.77002168)
        paired = self.data["paired"]["keep"]["control"]
        self.assertAlmostEqual(paired["320ms"]["overall"]["target"]["direction"]["mean"], 0.20919311728)
        self.assertEqual(paired["40ms"]["overall"]["target"]["skill"]["negative"], 3)
        self.assertEqual(paired["320ms"]["overall"]["target"]["skill"]["positive"], 3)

    def test_keep_changes_subtract_physics_from_goals_within_fit_and_label(self):
        changes = self.data["keep_after_goals"]
        for cell, panel in self.data["diagonal"].items():
            for label in ("40ms", "320ms"):
                for family in ("overall", "arm", "flight", "thrust"):
                    for key in ("all", "target"):
                        after = panel["control"][label]["keep"][family][key]["blocks"]
                        before = panel["physics"][label]["keep"][family][key]["blocks"]
                        for metric in ("direction", "skill", "gain"):
                            delta = [x - y for x, y in zip(after[metric], before[metric], strict=True)]
                            self.assertEqual(changes[cell][label][family][key][metric]["blocks"], delta)
        self.assertAlmostEqual(changes["8-8"]["320ms"]["overall"]["target"]["direction"]["mean"], -0.01721229858)

    def test_ratios_use_pooled_sums_inside_each_fit_then_equal_fit_weights(self):
        for label, share, zeros in (("40ms", 0.797396, 120), ("320ms", 0.475606, 34)):
            scored = self.long["control"][label]["keep"]
            self.assertAlmostEqual(scored["arm"]["target"]["direction_share"], share, places=6)
            self.assertEqual(scored["overall"]["target"]["zero_pairs"], zeros)
            for key in ("all", "target"):
                by_family = [scored[f][key] for f in ("arm", "flight", "thrust")]
                pooled = scored["overall"][key]
                for i in range(3):
                    d = sum(r["blocks"]["direction"][i] * r["direction_share"] for r in by_family)
                    s = sum(r["blocks"]["skill"][i] * r["energy_share"] for r in by_family)
                    g = math.sqrt(sum(r["blocks"]["gain"][i] ** 2 * r["energy_share"] for r in by_family))
                    for metric, value in zip(("direction", "skill", "gain"), (d, s, g), strict=True):
                        self.assertAlmostEqual(pooled["blocks"][metric][i], value)
                        self.assertAlmostEqual(pooled[metric], fmean(pooled["blocks"][metric]))
                self.assertNotAlmostEqual(pooled["direction"], fmean(r["direction"] for r in by_family))

    def test_render_identically_from_strict_sorted_json_without_archives(self):
        data = json.loads(json.dumps(self.data, allow_nan=False, sort_keys=True))
        self.assertEqual(data, self.data)
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            text = study.results(data)
            self.assertEqual(text, study.results(self.data))
        for phrase in ("no duration input", "79.7%", "47.6%", "60/128", "34/128", "3/3", "2 × 2", "+0.04465"):
            self.assertIn(phrase, text)
        for word in ("accuracy", "winner", ";", ":"):
            self.assertNotIn(word, text.lower())


class HeldValidation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = study.archive.load(study.ROOT / "screens" / "held-8-8-a.json.gz")
        cls.diag = study.screens._read_displacement(study.ROOT / "displacement-320ms" / "held-8-8-a-control.json.gz")

    def test_reject_changed_design_endpoint_or_baseline(self):
        seen = {}
        study._screen(self.doc, "8-8", 0, seen)
        for path, key, bad in (
            ((), "name", "held-8-1-a"),
            (("manifest", "parent"), "sha256", "0" * 64),
            (("manifest", "study"), "seed", 2401111),
            (("manifest", "study"), "held_ticks", [1, 8]),
            (("manifest", "study"), "refresh_horizon", 1),
            (("manifest", "study", "lessons", 1), "refresh", 0.1),
            (("manifest", "files"), "physics-light.npz", "0" * 64),
            (("replay",), "steps", 96),
            (("report", "control", "act", "raw", "no_action", "mean"), 0, 1.0),
        ):
            doc = deepcopy(self.doc)
            obj = doc
            for field in path:
                obj = obj[field]
            obj[key] = bad
            with self.subTest(path=path, key=key), self.assertRaises(ValueError):
                study._screen(doc, "8-8", 0, seen)

    def test_reject_swapped_stage_parent_horizon_duration_input_or_bad_totals(self):
        protocol = ("results", "flight", "protocol")
        target = ("results", "flight", "by_lesson", "keep", "target")
        for path, key, bad in (
            ((), "name", "held-1-8-a"),
            ((), "stage", "physics"),
            ((), "manifest_sha256", "a" * 64),
            (("weights",), "parent", "b" * 64),
            (("weights",), "keep", "c" * 64),
            (("options",), "batches", 6),
            (protocol, "horizon", 1),
            (protocol, "query_ticks", 8),
            (protocol, "fit", 2401111),
            (protocol, "seed", 2406100),
            (target, "direction", 0.9),
            (target, "fraction_weight", 1),
            ((*target, "totals"), "zero_pairs", 0),
            ((*target, "totals"), "actual_sq", float("nan")),
            ((*target, "totals"), "predicted_sq", 0.0),
        ):
            diag = deepcopy(self.diag)
            obj = diag
            for field in path:
                obj = obj[field]
            obj[key] = bad
            with self.subTest(path=path, key=key), self.assertRaises(ValueError):
                study._diagnostic(diag, self.doc, "control", 8, {})

    def test_common_label_and_fixed_prediction_checks_are_independent_of_ratio_validation(self):
        # Alter a consistent row while preserving its skill, sign credit and gain.
        for mode in ("label", "prediction"):
            seen = {}
            study._diagnostic(self.diag, self.doc, "control", 8, seen)
            d = deepcopy(self.diag)
            row = d["results"]["arm"]["by_lesson"]["keep"]["target"]
            totals = row["totals"]
            if mode == "label":
                totals["weight"] *= 0.99
                totals["correct"] *= 0.99
                row["fraction_weight"] *= 0.99
            else:
                totals["predicted_sq"] *= 0.99
                row["predicted_power"] *= 0.99
                row["gain"] *= math.sqrt(0.99)
                row["predicted_rms"] *= math.sqrt(0.99)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "labels|fixed prediction"):
                study._diagnostic(d, self.doc, "control", 8, seen)

    def test_reject_duplicate_keys_and_invalid_gzip(self):
        for bad in (gzip.compress(b'{"kind":1,"kind":2}'), b"partial"):
            with patch.object(Path, "read_bytes", return_value=bad), self.assertRaises(ValueError):
                study.screens._read_displacement(Path("held-8-8-a-control.json.gz"))
