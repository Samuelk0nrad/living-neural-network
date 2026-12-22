"""Cross-check the archived measurements against the portable numeric checkpoints."""

import copy
import hashlib
import json
import re
import unittest
from statistics import fmean
from urllib.parse import urlparse

import numpy as np

from lab.continual.trust import (
    analysis,
    archive,
    choices,
    chronology,
    notes,
    portable,
    replication,
    spec,
    visits,
)


class PublishedInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tapes, cls.weights, cls.training, cls.keys = archive.inputs()

    def test_training_timestamp_is_never_an_identifier(self):
        new = copy.deepcopy(self.training)
        for row in new["post"]:
            row["seconds"] += 0.1
        self.assertEqual(self.keys, archive.check_training(new, self.weights, archive.PRIMARY))
        new["post"][0]["data"] = new["streams"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "post-training split"):
            archive.check_training(new, self.weights, archive.PRIMARY)

    def test_changed_budget_or_weights_never_load(self):
        new = copy.deepcopy(self.training)
        row = next(r for r in new["post"] if r["case"] == "relative-regret")
        row["updates"] -= 1
        with self.assertRaisesRegex(ValueError, "budget"):
            archive.check_training(new, self.weights, archive.PRIMARY)
        w = self.weights.copy()
        key = (1000, "relative-regret")
        w[key] = {**w[key], "readout": w[key]["readout"] + 1e-12}
        with self.assertRaisesRegex(ValueError, "Incorrect scorer"):
            archive.check_training(self.training, w, archive.PRIMARY)

    def test_check_decision_alignment_and_zero_padding(self):
        damaged = dict(self.tapes)
        damaged["history"] = self.tapes["history"].copy()
        damaged["history"][0, 0, 0, 1] = 3
        with self.assertRaisesRegex(ValueError, "history or padding"):
            archive.validate_tapes(damaged, cross=True)
        for field in ("rewards", "failures"):
            damaged = dict(self.tapes)
            damaged[field] = self.tapes[field].copy()
            damaged[field][0, 0, -1] = 1
            with self.assertRaisesRegex(ValueError, "branch results"):
                archive.validate_tapes(damaged, cross=True)
        damaged = dict(self.tapes)
        damaged["live"] = self.tapes["live"].copy()
        damaged["live"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "recorded command"):
            archive.validate_tapes(damaged, cross=True)

    def test_order_controls_preserve_valid_rows_and_newest_when_requested(self):
        h = self.tapes["history"][0, :24]
        rng = np.random.default_rng(31253)
        keys = rng.random(h.shape[:2])
        for fixed in (True, False):
            other = chronology.temporal_shuffle(h, keys, fixed)
            self.assertFalse(np.array_equal(h, other))
            np.testing.assert_array_equal(other[..., 0], h[..., 0])
            self.assertEqual(np.array_equal(other[:, -1], h[:, -1]), fixed)
            for x, y in zip(h, other, strict=True):
                self.assertEqual(sorted(map(tuple, x)), sorted(map(tuple, y)))

    def test_cable_draw_and_coverage_substitution_fails(self):
        doc = archive.read_json(archive.DATA / "stress.json.gz")
        doc[0]["draws"][0] = "different"
        with self.assertRaisesRegex(ValueError, "draws"):
            archive.check_stress(doc, self.keys)
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            archive.check_stress(doc[1:], self.keys)

    def test_all_portable_bases_match_their_training_fingerprint(self):
        for tag in ("", "repeat-"):
            doc = archive.read_json(archive.paths(tag)["training"])
            for row in doc["base"]:
                net, digest = portable.checkpoint(row["init"], row["role"])
                self.assertEqual(digest, row["sha256"])
                self.assertTrue(all(not w.flags.writeable for w in net.weights))

    def test_single_file_precisely_replays_ordinary_delayed_and_changed_visits(self):
        for init, name, body, timing in (
            (1000, "relative-regret", "cartpole", "trials"),
            (1006, "switch-replan10", "rover", "delayed"),
            (1011, "fit-cross", "tanks", "long"),
            (1029, "average-menu", "arm", "change"),
        ):
            row = portable.verify(init, name, body, timing)
            self.assertEqual((row["decisions"], row["proposals"]), (250, 5000))
        with self.assertRaisesRegex(ValueError, "recorded start"):
            portable.verify(1029, "average-menu", "arm", "change", 170000)
        with self.assertRaisesRegex(ValueError, "Unregistered method"):
            portable.load(1029, "relative-regret")


class Reports(unittest.TestCase):
    def test_dashboard_means_and_paired_wins_from_individual_visits(self):
        """Check the viewer independently of the research aggregation functions."""
        study = json.loads((archive.DATA / "dashboard.json").read_text())
        primary = {"polar", "arm", "raw_drone", "cartpole", "tracker", "quad", "rover"}
        for tag, methods in (("", study["methods"]), ("repeat-", study["repeat"]["methods"])):
            records = archive.read_json(archive.paths(tag)["visits"])
            by_method = {}
            for run in records["runs"]:
                fits = by_method.setdefault(run["case"], {})
                self.assertNotIn(run["init"], fits)
                values = {"reversal": fmean(v["reversal"] for v in run["goals"])}
                for timing in ("trials", "delayed", "long", "change"):
                    rows = run[timing]
                    self.assertEqual(len(rows), 88)
                    self.assertEqual(len({(v["seed"], v["body"]) for v in rows}), 88)
                    self.assertEqual({(v["decisions"], v["proposals"]) for v in rows}, {(250, 5000)})
                    values[timing] = fmean(v["mean"] for v in rows if v["body"] in primary)
                fits[run["init"]] = values
            self.assertEqual(by_method.keys(), methods.keys())
            for case, fits in by_method.items():
                self.assertEqual(len(fits), 12)
                row = methods[case]
                for metric, field in (
                    ("trials", "main" if tag else "reward"),
                    ("delayed", "delayed"),
                    ("reversal", "reversal"),
                ):
                    with self.subTest(tag=tag, case=case, metric=metric):
                        self.assertAlmostEqual(fmean(v[metric] for v in fits.values()), row[field], places=12)
                        wins = sum(v[metric] > by_method["original"][i][metric] for i, v in fits.items())
                        if tag and case != "original":
                            self.assertEqual(wins, row["drivingWins"][field])
                        elif not tag and metric != "reversal":
                            self.assertEqual(wins, row["ordinaryWins" if metric == "trials" else "delayedWins"])

    def test_artifact_manifest_and_viewer_files(self):
        manifest = (archive.DATA / "SHA256SUMS").read_text().splitlines()
        observed = {path: digest for digest, path in (line.split("  ", 1) for line in manifest)}
        expected = {
            path.name: path for path in archive.DATA.iterdir() if path.name.endswith((".npz", ".json", ".json.gz"))
        }
        expected.update({"../live/" + path.name: path for path in (spec.FOLDER / "live").glob("*.npz")})
        self.assertEqual(len(manifest), len(expected))
        self.assertEqual(set(observed), set(expected))
        for key, path in expected.items():
            with self.subTest(path=key), path.open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), observed[key])

    def test_notes_and_code_links_resolve(self):
        notes = list(spec.FOLDER.glob("*.md"))
        index = (spec.FOLDER / "README.md").read_text()
        for path in notes:
            if path.name != "README.md":
                self.assertIn(f"]({path.name})", index)
        notes.append(spec.FOLDER.parent / "external/when-to-trust-feedback.md")
        for path in notes:
            for link in re.findall(r"\[[^\]\n]+\]\(([^ )\n]+)\)", path.read_text()):
                target = urlparse(link)
                if target.scheme or not target.path:
                    continue
                with self.subTest(page=path.name, link=link):
                    self.assertTrue((path.parent / target.path).exists())

    def test_published_comparisons_and_decision_requirements(self):
        data = analysis.results_for()
        self.assertEqual(set(data["decisions"]["main"]), set(choices.ALL))
        self.assertEqual(len(choices.ALL), 22)
        selected = {k for k, r in data["decisions"]["main"].items() if r.get("pass")}
        self.assertEqual(selected, {"relative-regret"})
        for case in visits.NOMINATED:
            row = data["decisions"]["main"][case]
            x = row["contrasts"]["original"]
            self.assertEqual(row["pass"], x["delta"] < 0 and x["high"] < 0 and x["lower"] >= 10 and row["holm"] < 0.05)
        for key in ("sequence-margin-pool", "switch-nohistory", "sequence-pool"):
            self.assertEqual(data["chronology"]["main"][key]["change_full"], 0)
        self.assertFalse(data["driving"]["checks"]["relative-regret"]["promote"])
        self.assertEqual(data["distribution"]["main"]["total"]["n"], 10752)
        self.assertEqual(data["distribution"]["transfer"]["total"]["n"], 6144)
        self.assertEqual(data["cable"]["coverage"]["visits"], 3072)
        self.assertEqual(analysis.dashboard(data), json.loads((archive.DATA / "dashboard.json").read_text()))

    def test_fresh_comparisons_with_independent_seeds(self):
        separate = analysis.results_for("repeat-")
        self.assertEqual(set(separate["driving"]["scores"]), set(replication.CASES))
        self.assertEqual(set(separate["tests"]), {"choices", "reversal", "reversal_history"})
        for case in replication.BLANK:
            for r in separate["decisions"].values():
                self.assertAlmostEqual(r[case]["mean"], r[case]["shuffle"], places=14)
                self.assertEqual(r[case]["contrasts"]["shuffle"]["diff"], [0.0] * len(spec.FITS))
        for test in separate["tests"].values():
            self.assertEqual(len(test["diff"]), 12)
            self.assertGreaterEqual(test["holm"], test["p"])
            self.assertTrue(test["pass"])
        self.assertFalse(separate["driving"]["checks"]["rank"]["promote"])
        self.assertEqual(separate["tests"]["reversal_history"]["lower"], 12)
        self.assertEqual(set(replication.P.INITS).intersection(spec.FITS), set())

    def test_rebuild_notes(self):
        notes.build(check=True)
