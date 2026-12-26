"""Portable fixed-target measurements. Validation and summaries need no sprint cache."""

import gzip
import json
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import hover_panel as hover


class HoverPanelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = hover.validate()
        cls.archive = json.loads(gzip.decompress((hover.RECORDS / "hover-a-26.json.gz").read_bytes()))
        cls.expected = {name: trial["sha256"] for name, trial in cls.archive["trials"].items()}

    def test_summary_deduplicates_and_counts_actual_visits(self):
        data = hover.summary()
        self.assertEqual(set(data["controllers"]), {name for cases in data["panels"].values() for name in cases})
        for name, trial in self.trials.items():
            summary = data["controllers"][name]
            self.assertEqual(summary["all"]["visits"], 64)
            for ms in (0, 40):
                rows = [r for r in trial["rows"] if r["delay_ms"] == ms]
                stats = summary["by_delay"][str(ms)]
                self.assertEqual(stats["visits"], 32)
                self.assertEqual(stats["clear"], sum(r["crashes"] == 0 for r in rows))
                self.assertEqual(stats["stable_5s"], sum(r["stable_streak_s"] >= 5 for r in rows))
                self.assertEqual(stats["sustained"], sum(r["score"] == 1 for r in rows))
        expert = data["controllers"]["expert"]["all"]
        self.assertEqual((expert["sustained"], expert["clear"]), (64, 64))
        self.assertEqual(data["controllers"]["zero"]["all"]["stable_1s"], 0)
        example = data["controllers"]["start-oscillators-a-weak_motion"]["all"]
        self.assertEqual((example["stable_1s"], example["sustained_5s"], example["clear_5s"]), (4, 0, 0))
        landing = self.trials["longer-1241-goals"]["rows"][26]
        self.assertTrue(landing["clear_5s"])
        self.assertEqual((landing["first_s"], landing["stable_streak_s"], landing["score"]), (5.44, 0.42, 0))
        report = hover.results(json.loads(json.dumps(data, allow_nan=False)))
        self.assertEqual(report, (hover.RECORDS.parent / "hover-panel.md").read_text())
        self.assertNotIn(".cache/", report)

    def test_exact_identity_inventory_and_order(self):
        trials = self.archive["trials"]
        case = "start-thrust-a-finer"
        trial = trials[case]
        rows = trial["rows"]
        changed = (
            self.archive | {"seeds": self.archive["seeds"][::-1]},
            self.archive | {"batch": 8.0},
            self.archive | {"seconds": 5},
            self.archive | {"trials": dict(reversed(trials.items()))},
            self.archive | {"trials": trials | {"other": trial}},
        )
        for data in changed:
            with self.assertRaises(ValueError):
                hover._panel(data, self.expected)
        for replacement in (
            trial | {"sha256": "0" * 64},
            trial | {"file": "wrong.npz"},
            trial | {"rows": rows[:-1]},
            trial | {"rows": rows[32:] + rows[:32]},
            trial | {"rows": [rows[1], *rows[1:]]},
        ):
            with self.assertRaises(ValueError):
                hover._panel(self.archive | {"trials": trials | {case: replacement}}, self.expected)

    def test_contact_and_stability_constraints(self):
        row = self.trials["zero"]["rows"][0]
        for field, value in (
            ("clear", True),
            ("clear_5s", True),
            ("crashes", False),
            ("crashes", 0),
            ("crashes", 50),
            ("stable_1s", True),
            ("stable_5s", 0),
            ("sustained", True),
            ("sustained_5s", True),
            ("stable_fraction", 1.0),
            ("score", 1.0),
            ("score_5s", 0.001),
            ("first_s", 2.001),
            ("stable_streak_s", 0.0),
            ("reward", float("nan")),
            ("pre_peak_abs_z_m", 0.0),
            ("pre_mean_xy_m", None),
            ("pre_peak_speed_mps", float("inf")),
            ("pre_peak_tilt_deg", 181.0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                hover._row(row | {field: value}, 0, hover.SEEDS[0])
        last = self.trials["expert"]["rows"][0] | {
            "crashes": 1,
            "clear": False,
            "sustained": False,
            "score": 949 / 950,
            "stable_s": 19.98,
            "stable_streak_s": 19.98,
            "stable_fraction": 0.999,
        }
        hover._row(last, 0, hover.SEEDS[0])
        with self.assertRaises(ValueError):
            hover._row(last | {"score": 1.0}, 0, hover.SEEDS[0])

    def test_sprint_identity_uses_archived_name_and_lesson(self):
        case = "station-warm-a-packet"
        doc = {"name": "station-warm-a", "manifest": {"files": {"control-packet.npz": "a" * 64}}}
        with patch.object(hover.screen_archive, "load", return_value=doc) as load:
            screens = {}
            self.assertEqual(hover._identity(case, screens), "a" * 64)
            load.assert_called_once_with(hover.ROUND / "local-study" / "screens" / "station-warm-a.json.gz")
            with self.assertRaises(ValueError):
                hover._identity("station-warm-a-other", screens)
            with self.assertRaises(ValueError):
                hover._identity("station-cold-a-packet", {})

    def test_replay_preserves_batch_and_rejects_changed_output(self):
        from lab.continual.loop import hover_check

        with patch.object(hover, "validate", return_value=self.trials), patch.object(hover_check, "evaluate") as run:
            run.return_value = self.trials["expert"]["rows"][40:48]
            self.assertEqual(hover.replay("expert", delay=40, batch=1), 8)
            run.assert_called_once_with("expert", hover.SEEDS[8:16], 40, seconds=20)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                hover.replay("expert", delay=0, batch=1)

    def test_shared_references_and_checksum(self):
        cases = tuple(hover.REFERENCES)
        sample = dict(self.archive, trials={k: self.archive["trials"][k] for k in sorted(cases)})
        raw = json.dumps(sample).encode()
        sample = json.loads(raw)
        sample["trials"]["zero"]["rows"][0] = sample["trials"]["zero"]["rows"][0] | {"reward": 0.01}
        other = json.dumps(sample).encode()
        panels = {"first": (cases, hover._sha(raw)), "second": (cases, hover._sha(other))}
        with patch.object(hover, "PANELS", panels), patch.object(hover.Path, "read_bytes") as read:
            read.side_effect = [gzip.compress(raw), gzip.compress(other)]
            with self.assertRaisesRegex(ValueError, "shared controller"):
                hover.validate()
            read.side_effect = [gzip.compress(other)]
            with self.assertRaisesRegex(ValueError, "checksum"):
                hover.validate()

    def test_replay_routes_only_registered_public_endpoints(self):
        self.assertEqual(hover._endpoint("station-warm-a-packet"), ("station-warm-a", "control-packet.npz"))
        self.assertEqual(hover._endpoint("station-shared-a-both"), ("station-shared-a", "control-both.npz"))
        with self.assertRaises(ValueError):
            hover._endpoint("../station-warm-a-packet")
        with patch.object(hover, "validate", return_value=self.trials):
            for case in ("../zero", "start-thrust-a-finer"):
                with self.assertRaises(ValueError):
                    hover.replay(case)
            with self.assertRaises(ValueError):
                hover.replay("zero", batch=4)
            with self.assertRaises(ValueError):
                hover.replay("zero", delay=False)
            with (
                patch.object(hover.Path, "read_bytes", return_value=b"different"),
                self.assertRaisesRegex(ValueError, "checkpoint"),
            ):
                hover.replay("start-thrust-a-finer", sprint_root=hover.RECORDS)
