"""Public extra-reading pilots. No simulator, checkpoints or training imports."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import extra_results as study


class ExtraResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {}
        cls.trials = {}
        for path in study.VISITS:
            cls.raw[path] = json.loads(gzip.decompress((study.ROOT / path).read_bytes()))
            cls.trials.update(cls.raw[path]["trials"])
        cls.docs = {run: study.archive.load(study.ROOT / f"screens/{run}-a.json.gz") for run in study.DESIGN}
        cls.data = study.summary()

    def test_inventory_and_offline_render(self):
        self.assertEqual(len(self.data["sources"]), 10)
        self.assertEqual(self.data["sources"], study.validate())
        for path, digest in self.data["sources"].items():
            self.assertEqual(hashlib.sha256((study.ROOT.parent / path).read_bytes()).hexdigest(), digest)
        self.assertEqual((self.data["rows"], self.data["unique_rows"]), (25344, 23936))
        self.assertEqual((self.data["fit"], self.data["starts"]), (2416000, 16))
        frozen = json.loads(json.dumps(self.data, allow_nan=False, sort_keys=True))
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            text = study.results(frozen)
            self.assertEqual(text, study.results(self.data))
        for phrase in ("25,344", "23,936", "One training seed", "40 ms motor delay", "+1.0779 (16)", "-0.1584 (4)"):
            self.assertIn(phrase, text)
        self.assertFalse(set(":;") & set(text))
        self.assertNotIn(".cache", text)

    def test_public_cells_and_crash_free_counts(self):
        for delay in (0, 40):
            cases = self.data["delays"][str(delay)]["cases"]
            self.assertEqual(set(cases), set(self.trials))
            self.assertEqual(len(cases), 34)
            self.assertEqual(cases[study.PARENT]["raw_drone"]["original"]["clear"], 9 if delay == 0 else 7)
            for name, trial in self.trials.items():
                rows = [r for r in trial["rows"] if r["delay_ms"] == delay]
                self.assertEqual(len(rows), 352)
                self.assertEqual(cases[name]["raw_drone"]["sine8"]["clear"], 0)
                for body, panel in cases[name].items():
                    bodies = {"polar", "tray", "tracker"} if body == "other" else {body}
                    for condition, result in panel.items():
                        group = [r for r in rows if r["body"] in bodies and r["condition"] == condition]
                        self.assertEqual(len(group), 16 * len(bodies))
                        self.assertAlmostEqual(result["mean"], fmean(r["reward"] for r in group))
                        self.assertAlmostEqual(result["vs_original"]["mean"], fmean(r["reward_delta"] for r in group))
                        if body == "raw_drone":
                            self.assertEqual(result["clear"], sum(not r["contact_ticks"] for r in group))
                            self.assertEqual(result["contacts"], sum(len(r["contact_ticks"]) for r in group))
                        else:
                            self.assertFalse(condition.startswith("rays"))

    def test_paired_contrasts_and_equal_weighting_within_starts(self):
        lookup = {
            k: {(r["seed"], r["delay_ms"], r["condition"], r["body"]): r for r in t["rows"]}
            for k, t in self.trials.items()
        }
        pairs = [
            ("vs_parent", "extra-sine", "extra-sine-a-cost", "long_run-1241"),
            ("practice", "rays-ray vs extra-shared", "rays-ray-a-cost", "extra-shared-a-cost"),
            ("refresh", "rays-ray-a-steady", "rays-ray-a-steady", "rays-ray-a-cost"),
            ("refresh", "rays-noise-a-slight", "rays-noise-a-slight", "rays-noise-a-plain"),
        ]
        for a, b in study.SPLITS:
            for lesson in ("plain", "cost", "slight", "steady"):
                pairs.append(("split", f"{a}-a-{lesson}", f"{a}-a-{lesson}", f"{b}-a-{lesson}"))
        for delay in (0, 40):
            panel = self.data["delays"][str(delay)]
            for kind, key, a, b in pairs:
                result = panel[kind][key]
                for body, conditions in result.items():
                    bodies = ("tracker", "polar", "tray") if body == "other" else (body,)
                    for c, cell in conditions.items():
                        changes, gained, lost = [], 0, 0
                        for s in range(5210000, 5210016):
                            keys = [(s, delay, c, t) for t in bodies]
                            changes.append(fmean(lookup[a][k]["reward"] - lookup[b][k]["reward"] for k in keys))
                            if body == "raw_drone":
                                x, y = (lookup[n][keys[0]]["clear"] for n in (a, b))
                                gained += x and not y
                                lost += y and not x
                        self.assertAlmostEqual(cell["mean"], fmean(changes))
                        self.assertEqual(cell["positive"], sum(v > 0 for v in changes))
                        self.assertEqual(cell["negative"], sum(v < 0 for v in changes))
                        if body == "raw_drone":
                            self.assertEqual((cell["clear_gained"], cell["clear_lost"]), (gained, lost))
                if kind == "split" and a.endswith("-cost"):
                    self.assertLess(result["raw_drone"]["original"]["mean"], 0)
            self.assertEqual(panel["vs_parent"]["extra-sine"]["other"]["sine8"]["positive"], 16)

    def test_reject_checkpoint_substitution_wrong_fit_or_plan(self):
        for path, runs in study.VISITS.items():
            raw = self.raw[path]
            docs = {run: self.docs[run] for run in runs}
            trials = raw["trials"]
            case = f"{runs[-1]}-a-cost"
            for bad in (
                dict(raw, conditions=raw["conditions"][::-1]),
                dict(raw, seeds=raw["seeds"][::-1]),
                dict(raw, schema=True),
                dict(raw, stride=1),
                dict(raw, trials=trials | {"other": trials[case]}),
                dict(raw, trials=trials | {case: trials[f"{runs[-1]}-a-plain"]}),
                dict(raw, trials=trials | {case: dict(trials[case], fit=1241)}),
                dict(raw, trials=trials | {"zero": dict(trials["zero"], fit=False)}),
            ):
                with self.assertRaises(ValueError):
                    study._match(bad, docs)
            doc = docs[runs[0]]
            for change in ({"goals": 769}, {"attention": 2}, {"extra_readings": [2, 0, 0]}):
                manifest = doc["manifest"]
                with self.assertRaises(ValueError):
                    study._screen(dict(doc, manifest=dict(manifest, study=manifest["study"] | change)), runs[0])

    def test_reject_missing_duplicate_or_reordered_rows_and_changed_measurements(self):
        rows = self.trials[study.PARENT]["rows"]
        for change in (
            rows[1:],
            rows + rows[:1],
            rows[:1] + rows[:-1],
            [rows[1], rows[0], *rows[2:]],
        ):
            with self.assertRaises(ValueError):
                study._index(change, False)
        for edit in (
            {"delay_ms": False},
            {"condition": "sine1"},
            {"seed": 5210001},
            {"clear": False},
            {"reward_delta": 0.1},
            {"reward": float("nan")},
            {"ports": [0]},
            {"forecast": dict(rows[0]["forecast"], skill=0.25)},
        ):
            with self.assertRaises(ValueError):
                study._index([rows[0] | edit, *rows[1:]], False)
        crashed = next(r for r in rows if r.get("contacts"))
        for edit in ({"contact_ticks": [4, 5]}, {"risk_ticks": 500}, {"contacts": 0}, {"first_s": 0}):
            with self.assertRaises(ValueError):
                study._row(crashed | edit, False)
        zero = self.trials["zero"]["rows"]
        with self.assertRaisesRegex(ValueError, "zero control"):
            study._index([dict(zero[0], distance_m=1.0), *zero[1:]], True)

    def test_reject_corruption_duplicates_and_plausible_edits(self):
        path = study.ROOT / "visits/extra-rays-26.json.gz"
        original = path.read_bytes()
        source = gzip.decompress(original)
        visit = self.trials["rays-ray-a-cost"]["rows"][0]
        field = f'"distance_m":{visit["distance_m"]}'.encode()
        changed = source.replace(field, b'"distance_m":1.25', 1)
        self.assertNotEqual(source, changed)
        parent = self.trials[study.PARENT]["rows"][0]
        field = f'"distance_m":{parent["distance_m"]}'.encode()
        mismatch = source.replace(field, b'"distance_m":1.25', 1)
        read = Path.read_bytes
        for bad, label in (
            (original[:-5], "Malformed"),
            (gzip.compress(b'{"a":1,"a":2}'), "duplicate"),
            (gzip.compress(mismatch, compresslevel=1), "repeated reference"),
            (gzip.compress(changed, compresslevel=1), "archive digest"),
        ):
            with (
                self.subTest(label=label),
                patch.object(
                    Path, "read_bytes", autospec=True, side_effect=lambda p, v=bad: v if p == path else read(p)
                ),
                self.assertRaisesRegex(ValueError, label),
            ):
                study.validate()
