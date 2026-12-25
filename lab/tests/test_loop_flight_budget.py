"""Keep the original discovery weights and all eight new training blocks separate."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, batch_scale, coverage, policy
from lab.continual.loop import flight_budget as b
from lab.continual.loop import flight_budget_results as result


class Budgets(TestCase):
    def test_followup_changes_only_the_step_count(self):
        self.assertEqual(b.FITS, tuple(range(1241, 1249)))
        self.assertEqual(b.DISCOVERY, 1240)
        self.assertNotIn(b.DISCOVERY, b.FITS)
        self.assertEqual(b.UPDATES, 16384)
        self.assertEqual(b.schedule(1240), batch_scale.schedule("long_run"))
        for k in b.CASES:
            self.assertEqual(b.path(k, 1240), batch_scale.path(k))
        for i in b.FITS:
            self.assertEqual(b.schedule(i), replace(coverage.schedule("extended", i), updates=16384))
            self.assertEqual(b.path("parent", i), coverage.path("parent", i))
            self.assertEqual(b.path("extended", i), coverage.path("extended", i))
            self.assertNotEqual(b.folder(i), coverage.folder("extended", i))
            self.assertNotEqual(b.path("long_run", i), batch_scale.path("long_run"))
        with self.assertRaises(ValueError):
            b.folder(1240)
        with self.assertRaises(ValueError):
            b.schedule(1249)
        with self.assertRaises(ValueError):
            b.model("extended", 1241, file=b.path("long_run", 1241))

    def test_reject_relabelled_discovery_file_and_wrong_schedule(self):
        net, meta = policy.load(b.path("long_run", 1240))
        with patch.object(policy, "load", return_value=(net, meta)):
            with self.assertRaisesRegex(ValueError, "Wrong flight"):
                b.model("long_run", 1241)
            meta["recipe"].update(seed=1241, stream=b.schedule(1241).stream)
            meta["source"].update(seed=1241, sha256=archive.digest(b.path("parent", 1241)))
            self.assertIs(net, b.model("long_run", 1241))
            for bad in (
                {"step": 4096},
                {"recipe": {**meta["recipe"], "updates": 4096}},
                {"source": {**meta["source"], "threads": 4}},
                {"history": meta["history"][:-1]},
            ):
                with patch.dict(meta, bad), self.assertRaisesRegex(ValueError, "Wrong flight"):
                    b.model("long_run", 1241)

    def test_interval_sign_and_threshold_are_all_required(self):
        good = result.primary(np.full(8, 0.2))
        self.assertTrue(good["passed"])
        self.assertEqual(good["p"], 1 / 256)
        spread = result.primary([0.11] * 7 + [-0.5])
        self.assertEqual(spread["p"], 9 / 256)
        self.assertLess(spread["low"], 0.1)
        self.assertFalse(spread["passed"])
        tied = result.primary([0.4] * 6 + [0.1] * 2)
        self.assertEqual(tied["p"], 1 / 64)
        self.assertEqual(tied["negative"], 0)
        self.assertFalse(tied["passed"])
        for x in ([0.5] * 7, [0.5] * 9, [0.5] * 7 + [float("nan")]):
            with self.assertRaises(ValueError):
                result.primary(x)


def example():
    return {
        "flight": np.zeros((2, 3, 2, 8, 2, 6)),
        "reference_events": np.zeros((3, 2, 8, 3000), bool),
        "references": np.zeros((3, 2, 8, 2, 6)),
        "same_sign": np.array([True, False] * 4),
        "native": np.zeros((2, 3, 11, 2, 8, 6)),
        "tracker": np.zeros((2, 3, 8, 4)),
        "goals": np.zeros((2, 3, 8, 4, 2, 3)),
    }


class Summaries(TestCase):
    def test_source_axes_pooled_risk_and_unchanged_new_runs(self):
        records = {i: example() for i in b.FITS}
        for v in records.values():
            v["flight"][:, :, :, :, :, 3] = [1000, 3000]
            v["flight"][1, 2, ..., 0] = 0.7
            v["flight"][0, 2, 0, ..., 0] = 0.4
            v["flight"][0, 2, 0, :4, 1, 1] = 1
            v["flight"][0, 2, 0, :4, 1, 3] = 2950
            v["native"][0, 2, archive.BODIES.index("raw_drone"), ..., 0] = 0.6
            v["native"][0, 2, archive.BODIES.index("quad"), ..., 0] = 0.8
            v["goals"][0, 2, ..., 0, -1] = 0.4
            v["goals"][0, 2, ..., 1, -1] = -0.2
        data = result.summarize(records, ("independent", "discovery"), ("zero", "expert", "hover"))
        self.assertIn("### Motor delay", result.results(data))
        self.assertIn("0 ms | 32/64 | 32", result.results(data))
        self.assertTrue(data["primary"]["passed"])
        self.assertAlmostEqual(data["primary"]["gain"], 0.2)
        row = data["sources"]["independent"]["long_run"]
        self.assertAlmostEqual(row["other"], 0.08)
        self.assertAlmostEqual(row["goal"][0][-1], 0.4)
        self.assertAlmostEqual(row["goal"][1][-1], -0.2)
        self.assertEqual(row["flight"]["20"]["all"]["clear"], 128)
        minute = row["flight"]["60"]["all"]
        self.assertAlmostEqual(minute["per_minute"], 32 * 3000 / (128 * 3000 - 32 * 50))
        self.assertEqual(minute["clear"], 96)
        self.assertEqual(row["flight"]["60"]["wires"][1]["clear"], 48)
        self.assertAlmostEqual(data["sources"]["discovery"]["long_run"]["flight"]["20"]["all"]["reward"], 0.7)
        text = result.results(data)
        for word in ("passed", "96/128", "0.2000", "16,384", "64 fresh", "Previous goal"):
            self.assertIn(word, text)
        with self.assertRaises(ValueError):
            result.summarize({**records, 1240: example()}, ("independent", "discovery"), ())
        records[1241]["flight"][0, 2, 0, 6, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "crash-free"):
            result.summarize(records, ("independent", "discovery"), ("zero", "expert", "hover"))
