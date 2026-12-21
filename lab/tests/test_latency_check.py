"""Audit hidden motor delays, the paired histories and their live replays."""

import json
import unittest

import numpy as np

from lab.continual import latency_check as study
from lab.continual import latency_results as results
from lab.watch.experiment import TRANSFER, Experiment


class LatencyTests(unittest.TestCase):
    def test_onset_after_tick_500_retains_previous_command(self):
        class Motor:
            motors = 1

            def __init__(self):
                self.values = []

            def step(self, action, *, ticks, on_tick=None):
                for _ in range(ticks):
                    self.values.append(float(action[0]))
                    on_tick()
                return float(action[0])

        for ticks in (4, 5):
            motor = Motor()
            wire = study.Onset(motor)
            samples = []
            for i in range(500 // ticks + 2):
                command = np.array([i / 256])
                first = len(samples)
                observed = wire.step(
                    command, ticks=ticks, on_tick=lambda out=samples, source=motor: out.append(source.values[-1])
                )
                command[0] = 0
                self.assertAlmostEqual(observed, np.mean(samples[first:]))
                self.assertEqual(wire.active, len(samples) >= 500)
            self.assertEqual(samples, motor.values)
            clean = np.repeat(np.arange(500 // ticks + 2) / 256, ticks)
            np.testing.assert_array_equal(samples[:500], clean[:500])
            np.testing.assert_array_equal(samples[500:503], [clean[499]] * 3)
            np.testing.assert_array_equal(samples[503:], clean[500:-3])

    def test_adoption_and_fixed_mean_control(self):
        data = results.load()
        self.assertEqual(results.report(data), (TRANSFER / "latency-results.md").read_text())
        self.assertEqual(
            data["decision"],
            {
                "main": True,
                "delayed": True,
                "varying": False,
                "losses": [],
                "increased": ["raw_drone"],
                "promote": False,
            },
        )
        change = data["comparisons"]["original"]
        for key, wins, positive in (
            ("main", 445, 11),
            ("delayed", 473, 12),
            ("long", 438, 12),
            ("change", 400, 12),
            ("effect", 369, 6),
        ):
            self.assertEqual((change[key]["n"], change[key]["wins"], change[key]["positive"]), (672, wins, positive))
        self.assertLess(change["effect"]["low"], 0)
        self.assertNotIn("delayed", data["comparisons"]["neutral"])
        self.assertNotIn("change", data["comparisons"]["joint"])
        data["failures"]["variable"]["raw_drone"] -= 3
        self.assertTrue(results.decision(data["comparisons"], data["failures"])["promote"])
        change["long"].update(gain=-0.1, negative=10)
        self.assertFalse(results.decision(data["comparisons"], data["failures"])["promote"])

    def test_mismatched_trials_and_onset(self):
        raw = json.loads(study.SOURCE.read_text())
        for bad in ({"delays": {}}, {"dt": 0.04}, {"runs": raw["runs"][:-1]}, {"runs": raw["runs"] + [raw["runs"][0]]}):
            with self.assertRaises(ValueError):
                results.indexed({**raw, **bad})
        run = next(r for r in raw["runs"] if r["case"] == "variable")
        for field, key in [
            ("trials", "proposals"),
            ("delayed", "seed"),
            ("long", "decisions"),
            ("change", "early"),
            ("change", "mean"),
            ("change", "late"),
        ]:
            row = run[field][0]
            before = row[key]
            row[key] = before + (1 if type(before) is int else 0.0001)
            with self.assertRaises(ValueError):
                results.indexed(raw)
            row[key] = before
        del run["long"]
        with self.assertRaises(ValueError):
            results.indexed(raw)

    def test_live_trial_and_audit_across_onset(self):
        rows = results.indexed(json.loads(study.SOURCE.read_text()))
        poses = None
        for model, ref in [("variable", "original440"), ("original440", "variable")]:
            run = Experiment(model=model, reference=ref, body="rover", seed=54000, delay=60, onset=10)
            start = run.start()
            n = start["steps"]
            self.assertEqual((start["delay"], start["onset"]), (60, 10))
            frames = [run.step() for _ in range(n)]
            current = {}
            for side, case in (("model", model), ("reference", ref)):
                self.assertIsNone(frames[n // 2 - 1][side]["late"])
                self.assertIsNotNone(frames[n // 2][side]["late"])
                t = next(
                    t
                    for t in rows[case.removesuffix("440"), 440]["change"]
                    if (t["body"], t["seed"]) == ("rover", 54000)
                )
                for key in ("mean", "early", "late", "crashes"):
                    self.assertAlmostEqual(frames[-1][side][key], t[key], places=14)
                current[case] = [p for f in frames for p in f[side]["poses"]]
                self.assertEqual(len(current[case]), 1000)
            for i in (n // 2, n // 2 + 1, n):
                actual = frames[i - 1]["model"]
                self.assertEqual(run.inspect(i)["outcomes"][actual["chosen"]][0], actual["reward"])
            if poses is not None:
                self.assertEqual(current, poses)
            poses = current

    def test_reject_unsupported_delay_settings(self):
        for delay, onset in ((40, 10), (0, 10), (60, 9), (60, 10.0), (60, True), (80, 0)):
            with self.assertRaises(ValueError):
                Experiment(model="variable", reference="original440", delay=delay, onset=onset)
        with self.assertRaises(ValueError):
            Experiment(model="faster", reference="original", delay=60)
