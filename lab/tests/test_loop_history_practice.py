"""Public history practice pilot. No model loads or simulated visits."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import history_practice as study


class HistoryPractice(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = study.archive.load(study.ROOT / study.SCREEN)
        cls.raw = json.loads(gzip.decompress((study.ROOT / study.VISITS).read_bytes()))
        cls.trials = cls.raw["trials"]
        cls.data = study.summary()

    def test_exact_public_inputs_and_render_without_files(self):
        files = ("screens/stale-mix-a.json.gz", "visits/visits-stale-26.json.gz")
        expected = {f"local-study/{f}": hashlib.sha256((study.ROOT / f).read_bytes()).hexdigest() for f in files}
        self.assertEqual(study.validate(), expected)
        self.assertEqual(self.data["sources"], expected)
        self.assertEqual((self.data["fit"], self.data["starts"], self.data["rows"]), (2410000, 24, 4032))
        ordered = json.loads(json.dumps(self.data, allow_nan=False, sort_keys=True))
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            text = study.results(ordered)
            self.assertEqual(text, study.results(self.data))
        for phrase in (
            "One training seed",
            "24 public starts",
            "10 to 12 s",
            "40 ms motor delay",
            "+0.1412 (19)",
            "+0.1927 (20)",
            "-0.7126",
            "4,032",
        ):
            self.assertIn(phrase, text)
        self.assertFalse(set(":;") & set(text))

    def test_equal_bodies_and_paired_starts_at_each_delay(self):
        def delta(x, seed, mode):
            return fmean(x[seed, body, mode] - x[seed, body, "steady"] for body in ("arm", "rover", "tracker"))

        for d in (0, 40):
            panel = self.data["delays"][str(d)]
            cases = panel["cases"]
            by_case = {}
            for c, name in (
                ("plain", "ordinary"),
                ("gentle", "gentle"),
                ("stale", "stale"),
                ("mixed", "mixed"),
                ("long_run-1241", None),
                ("zero", None),
            ):
                rows = self.trials[f"stale-mix-a-{name}" if name else c]["rows"]
                selected = [r for r in rows if r["delay_ms"] == d]
                by_case[c] = {(r["seed"], r["body"], r["mode"]): r["post_early"] for r in selected}
                steady = [r for r in selected if r["mode"] == "steady"]
                flight = [r for r in steady if r["body"] == "raw_drone"]
                self.assertEqual(len(steady), 192)
                self.assertAlmostEqual(cases[c]["overall"], fmean(r["reward"] for r in steady))
                self.assertEqual(cases[c]["clear"], sum(not r["contact_ticks"] for r in flight))
                self.assertEqual(cases[c]["contacts"], sum(len(r["contact_ticks"]) for r in flight))
                for mode in ("reverse_all", "reverse_one"):
                    r = cases[c][mode]
                    self.assertAlmostEqual(r["reward"] - cases[c]["undisturbed"], r["delta"])
                    self.assertAlmostEqual(r["delta"], fmean(r["by_body"].values()))
            for a, b in (("stale", "plain"), ("mixed", "gentle")):
                for mode in ("reverse_all", "reverse_one"):
                    diffs = [delta(by_case[a], s, mode) - delta(by_case[b], s, mode) for s in range(5200000, 5200024)]
                    got = panel["paired"][a][mode]
                    self.assertAlmostEqual(got["mean"], fmean(diffs))
                    self.assertEqual(got["positive"], sum(x > 0 for x in diffs))
                    self.assertGreater(got["mean"], 0)
                self.assertLess(panel["paired"][a]["flight"]["mean"], 0)
            for c in ("stale", "mixed", "gentle", "plain"):
                self.assertLess(cases[c]["steady"]["raw_drone"], cases["long_run-1241"]["steady"]["raw_drone"])
                self.assertGreater(cases[c]["overall"], cases["zero"]["overall"])
                for key, baseline in (("vs_parent", "long_run-1241"), ("vs_zero", "zero")):
                    diff = cases[c]["overall"] - cases[baseline]["overall"]
                    self.assertAlmostEqual(panel[key][c]["overall"]["mean"], diff)
            self.assertEqual(panel["vs_parent"]["stale"]["flight"]["positive"], 3 if d == 0 else 0)

    def test_bad_gzip_duplicate_keys_and_plausible_edit_are_rejected(self):
        raw = (study.ROOT / study.VISITS).read_bytes()
        screen = (study.ROOT / study.SCREEN).read_bytes()
        payload = gzip.decompress(raw)
        swapped = payload.replace(b'"distance_m":0.5406031339280121', b'"distance_m":0.3406031339280121', 1)
        self.assertNotEqual(payload, swapped)
        for bad, reason in (
            (raw[:-5], "Malformed"),
            (gzip.compress(b'{"a":1,"a":2}'), "duplicate"),
            (gzip.compress(swapped), "digest"),
        ):
            with (
                self.subTest(reason=reason),
                patch.object(
                    Path,
                    "read_bytes",
                    autospec=True,
                    side_effect=lambda p, v=bad: v if p.name.startswith("visits-") else screen,
                ),
                self.assertRaisesRegex(ValueError, reason),
            ):
                study.summary()

    def test_reject_plan_checkpoint_and_controller_substitutions(self):
        parent = self.trials[study.PARENT]
        for data in (
            dict(self.raw, schema=True),
            dict(self.raw, seeds=self.raw["seeds"][::-1]),
            dict(self.raw, cut_commands=249),
            dict(self.raw, trials=dict(self.trials, extra=parent)),
            dict(self.raw, trials=self.trials | {study.PARENT: dict(parent, fit=2410000)}),
            dict(self.raw, trials=self.trials | {study.PARENT: dict(parent, sha256="0" * 64)}),
        ):
            with self.assertRaises(ValueError):
                study._match(data, self.doc)
        with (
            patch.object(study, "HASHES", study.HASHES | {study.VISITS: "0" * 64}),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            study.validate()

    def test_reject_missing_duplicate_or_unmatched_rows_and_bad_windows(self):
        rows = self.trials[study.PARENT]["rows"]
        index = study._index(list(reversed(rows)), False, {})
        self.assertEqual(len(index), 672)
        changed = next(r for r in rows if r["mode"] == "reverse_one")
        mismatch = dict(changed, pre=0.1, reward=(0.1 + changed["post"]) / 2)
        for bad in (
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], seed=5200024), *rows[1:]],
            [dict(rows[0], delay_ms=False), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                study._index(bad, False, {})
        for change in (
            mismatch,
            {"ports": [1 - changed["ports"][0]]},
            {"post_early_delta": 0.3},
            {"last_1s_delta": 0.1},
            {"post_delta": 0.1},
            {"reward": float("nan")},
        ):
            bad = [r | change if r is changed else r for r in rows]
            with self.subTest(change=change), self.assertRaises(ValueError):
                study._index(bad, False, {})

    def test_flight_events_zero_target_and_zero_reference(self):
        rows = self.trials[study.PARENT]["rows"]
        drone = next(r for r in rows if r.get("contacts"))
        still = next(r for r in rows if r["post_forecast"]["actual_ss"] == 0)
        study._row(still, False, {})
        for bad in (
            dict(drone, contacts=0),
            dict(drone, contact_ticks=[11, 12]),
            dict(drone, risk_ticks=1000),
            dict(drone, first_s=20),
            dict(still, post_forecast=dict(still["post_forecast"], skill=0.0)),
            dict(still, forecast=dict(still["forecast"], skill=None)),
        ):
            with self.assertRaises(ValueError):
                study._row(bad, False, {})
        zero = self.trials["zero"]["rows"]
        with self.assertRaisesRegex(ValueError, "zero branch"):
            study._index([dict(zero[0], distance_m=2.0), *zero[1:]], True, {})
