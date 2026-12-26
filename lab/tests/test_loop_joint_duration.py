"""Offline checks for paired fixed and duration-conditioned training."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import joint_duration as study


class JointDuration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = study.summary()
        cls.panels = cls.data["panels"]
        cls.joint = cls.panels["joint"]

    def test_exact_input_files_and_units(self):
        names = [f"{p}-{fit}" for p in ("held-1-1", "held-8-8", "joint-hold") for fit in "abc"]
        files = [f"screens/{n}.json.gz" for n in names]
        files += [
            f"{d}/{n}-{s}.json.gz"
            for d in ("displacement", "displacement-320ms")
            for n in names
            for s in ("physics", "control")
        ]
        self.assertEqual(
            study.validate(),
            {f"local-study/{f}": hashlib.sha256((study.ROOT / f).read_bytes()).hexdigest() for f in files},
        )
        self.assertEqual((self.data["screens"], self.data["diagnostics"]), (9, 36))
        for key in ("physics_ms", "refresh_ms"):
            self.assertEqual([self.panels[c][key] for c in ("1-1", "8-8", "joint")], [40, 320, [40, 320]])
        self.assertEqual(self.joint["fits"], [2400111, 2401111, 2402111])
        self.assertEqual([p["seed"] for p in self.joint["parents"]], [1240, 1241, 1242])
        self.assertEqual(self.data["replay"]["steps"], 64)

    def test_common_displacement_labels_and_distinct_pulse_denominators(self):
        self.assertNotIn("320ms", self.panels["1-1"]["pulse"]["control"])
        for stage in ("physics", "control"):
            for label, zeros in (("40ms", 120), ("320ms", 34)):
                self.assertEqual(self.joint["pulse"][stage][label]["keep"]["count"], 4160)
                for lesson in ("plain", "light", "keep", "motion"):
                    r = self.joint[stage][label][lesson]
                    target = r["overall"]["target"]
                    self.assertEqual((target["pairs"], target["zero_pairs"]), (640, zeros))
                    self.assertEqual((r["overall"]["all"]["count"], target["count"]), (6656, 1536))
                    for key in ("all", "target"):
                        for i in range(3):
                            pooled = sum(
                                r[f][key]["energy_share"] * r[f][key]["blocks"]["skill"][i]
                                for f in ("arm", "flight", "thrust")
                            )
                            self.assertAlmostEqual(r["overall"][key]["blocks"]["skill"][i], pooled)
        self.assertAlmostEqual(self.joint["physics"]["320ms"]["keep"]["overall"]["target"]["skill"], 0.05094842925)
        self.assertAlmostEqual(self.joint["control"]["40ms"]["keep"]["overall"]["target"]["skill"], -13.4492263274)
        self.assertAlmostEqual(self.joint["control"]["320ms"]["keep"]["overall"]["target"]["skill"], 0.03342037356)
        self.assertEqual(
            self.data["paired"]["8-8"]["keep"]["control"]["320ms"]["overall"]["target"]["skill"]["negative"], 3
        )

    def test_closed_loop_pairing_from_raw_starts(self):
        for i, run in enumerate(self.joint["runs"]):
            raw = study.archive.load(study.ROOT / "screens" / f"{run}.json.gz")["report"]["control"]["act"]["raw"]
            for lesson, scores in raw["by_lesson"].items():
                for j, family in enumerate(("overall", "base", "mechanism", "arm", "flight", "thrust")):
                    starts = scores["mean"][(j - 1) * 32 : j * 32] if j else scores["mean"]
                    got = self.joint["act"][lesson][family]
                    self.assertEqual(got["starts"], len(starts))
                    self.assertEqual(got["blocks"][i], fmean(starts))
                    for cell in ("1-1", "8-8"):
                        ref = self.panels[cell]["act"][lesson][family]["blocks"][i]
                        delta = self.data["paired"][cell][lesson]["act"][family]
                        self.assertEqual(delta["blocks"][i], fmean(starts) - ref)
        self.assertAlmostEqual(self.data["paired"]["8-8"]["keep"]["act"]["overall"]["mean"], -0.060739198905)
        self.assertEqual(self.data["paired"]["8-8"]["motion"]["act"]["overall"]["positive"], 2)

    def test_render_sorted_json_without_archives(self):
        data = json.loads(json.dumps(self.data, allow_nan=False, sort_keys=True))
        self.assertEqual(data, self.data)
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            text = study.results(data)
            self.assertEqual(text, study.results(self.data))
        for phrase in ("40 ms labels", "320 ms labels", "−0.75", "-0.0607 (0/3)", "0.0334", "64 decisions"):
            self.assertIn(phrase, text)
        self.assertFalse(set(":;") & set(text))


class JointValidation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixed = study.archive.load(study.ROOT / "screens" / "held-8-8-b.json.gz")
        cls.doc = study.archive.load(study.ROOT / "screens" / "joint-hold-b.json.gz")
        cls.seen = {}
        study.held._screen(cls.fixed, "8-8", 1, cls.seen)

    def test_reject_training_lineage_and_shared_start_mismatches(self):
        for fields, key, bad in (
            ((), "name", "joint-hold-c"),
            (("manifest", "parent"), "sha256", "0" * 64),
            (("manifest", "study"), "held_ticks", [1, 4]),
            (("manifest", "study", "lessons", 0), "wrong_history", 0.5),
            (("manifest", "files"), "physics-light.npz", "a" * 64),
            (("replay",), "steps", 8),
            (("report", "control", "act", "raw", "no_action", "mean"), 0, 1.0),
            (("report", "physics", "pulse8", "by_family", "arm", "keep", "single"), "actual_rms", 1.0),
        ):
            doc = deepcopy(self.doc)
            obj = doc
            for field in fields:
                obj = obj[field]
            obj[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                study._joint_screen(doc, self.fixed, 1, self.seen.copy())

    def test_reject_swapped_diagnostics_bad_units_and_inconsistent_totals(self):
        protocol = ("results", "arm", "protocol")
        target = ("results", "arm", "by_lesson", "keep", "target")
        for h, folder in ((1, "displacement"), (8, "displacement-320ms")):
            root = study.ROOT / folder
            ref = study.screens._read_displacement(root / "held-8-8-b-control.json.gz")
            record = study.screens._read_displacement(root / "joint-hold-b-control.json.gz")
            seen = self.seen.copy()
            study.held._diagnostic(ref, self.fixed, "control", h, seen)
            for fields, key, bad in (
                ((), "name", "joint-hold-a"),
                ((), "manifest_sha256", "a" * 64),
                ((), "stage", "physics"),
                (("weights",), "keep", ref["weights"]["keep"]),
                (("weights",), "parent", ref["weights"]["parent"]),
                (protocol, "query_ticks", 8 if h == 1 else None),
                (protocol, "step_ms", 320),
                (protocol, "horizon", 9 - h),
                (protocol, "fit", 2402111),
                (protocol, "seed", 2406200),
                (target, "skill", 0.0),
                ((*target, "totals"), "count", 1),
                ((*target, "totals"), "predicted_sq", float("nan")),
            ):
                data = deepcopy(record)
                obj = data
                for field in fields:
                    obj = obj[field]
                if bad is None:
                    del obj[key]
                else:
                    obj[key] = bad
                with self.subTest(h=h, key=key), self.assertRaises(ValueError):
                    study._joint_diagnostic(data, self.doc, "control", h, ref["results"], seen.copy())

    def test_reject_consistent_ratios_on_different_physical_labels(self):
        root = study.ROOT / "displacement-320ms"
        ref = study.screens._read_displacement(root / "held-8-8-b-control.json.gz")
        data = study.screens._read_displacement(root / "joint-hold-b-control.json.gz")
        seen = self.seen.copy()
        study.held._diagnostic(ref, self.fixed, "control", 8, seen)
        row = data["results"]["arm"]["by_lesson"]["keep"]["target"]
        for key in ("weight", "correct"):
            row["totals"][key] *= 0.99
        row["fraction_weight"] *= 0.99
        with self.assertRaisesRegex(ValueError, "labels"):
            study._joint_diagnostic(data, self.doc, "control", 8, ref["results"], seen)
