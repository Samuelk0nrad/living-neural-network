"""Pair different decision rates on one physics clock, including interventions."""

import json
import unittest

import numpy as np

from lab.continual import timing_check as study
from lab.continual import timing_results as results
from lab.watch.experiment import TRANSFER, Experiment, menu


class TimingTests(unittest.TestCase):
    def test_motor_delay_exactly_shifts_inputs(self):
        class Motor:
            motors = 1

            def __init__(self):
                self.values = []

            def step(self, action, *, ticks, on_tick=None):
                for _ in range(ticks):
                    self.values.append(float(action[0]))
                    if on_tick:
                        on_tick()
                return float(action[0])

        for ticks in (4, 5):
            for delay in (1, 2, 3):
                motor = Motor()
                wire = study.Delay(motor, delay)
                seen = []
                for x in (0.25, -0.75, 0.125):
                    command = np.array([x])
                    mean = wire.step(
                        command, ticks=ticks, on_tick=lambda events=seen, drive=motor: events.append(drive.values[-1])
                    )
                    command[0] = 1
                    self.assertEqual(mean, np.mean(seen[-ticks:]))
                expected = [0] * delay + [0.25] * ticks + [-0.75] * ticks + [0.125] * (ticks - delay)
                self.assertEqual(motor.values, expected)
                self.assertEqual(seen, expected)
        for bad in (0, True, 4, -1, 1.0):
            with self.assertRaises(ValueError):
                study.Delay(Motor(), bad)

    def test_ordinary_gain_is_insufficient_when_delay_regresses(self):
        data = results.load()
        self.assertEqual(results.report(data), (TRANSFER / "timing-results.md").read_text())
        self.assertEqual(data["decision"], {"promote": False, "main": True, "losses": ["delayed"], "increased": []})
        change = data["comparisons"]["original"]
        self.assertEqual((change["main"]["wins"], change["main"]["positive"]), (403, 12))
        self.assertEqual((change["delayed"]["wins"], change["delayed"]["negative"]), (305, 11))
        self.assertEqual(change["delayed"]["n"], 672)
        self.assertNotIn("delayed", data["comparisons"]["neutral"])

    def test_invalid_budget_or_pairs(self):
        raw = json.loads(study.SOURCE.read_text())
        for bad in (
            {**raw, "duration": 250},
            {**raw, "delay": 1},
            {**raw, "runs": raw["runs"][:-1]},
            {**raw, "runs": raw["runs"] + [raw["runs"][0]]},
        ):
            with self.assertRaises(ValueError):
                results.indexed(bad)
        for name, key in [
            ("trials", "proposals"),
            ("trials", "decisions"),
            ("delayed", "seed"),
            ("switches", "steady_late"),
        ]:
            row = raw["runs"][0][name][0]
            before = row[key]
            row[key] += 1
            with self.assertRaises(ValueError):
                results.indexed(raw)
            row[key] = before

    def test_live_common_clock_at_both_speeds(self):
        data = results.indexed(json.loads(study.SOURCE.read_text()))
        for name, delay in (("cartpole", 0), ("polar", 40)):
            poses = None
            for model, comparison in [("faster", "original"), ("original", "faster")]:
                run = Experiment(model=model, reference=comparison, body=name, seed=52000, delay=delay)
                start = run.start()
                self.assertEqual(start["steps"] * start["ticks"], 1000)
                self.assertEqual(start["delay"], delay)
                self.assertEqual(menu()["models"][model]["steps"], start["steps"])
                frames = [run.step() for _ in range(start["steps"])]
                self.assertEqual(sum(f["model"]["count"] for f in frames), 5000)
                actions = [x for f in frames for x in f["reference"]["started"]]
                self.assertEqual(len(actions) * start["referenceTicks"], 1000)
                self.assertEqual(sum(a["count"] for a in actions), 5000)
                self.assertEqual(len({f["reference"]["early"] for f in frames if f["step"] * start["ticks"] >= 255}), 1)
                new = {}
                for side, case in [("model", model), ("reference", comparison)]:
                    trials = data[case, 420]["delayed" if delay else "trials"]
                    expected = next(t for t in trials if t["body"] == name and t["seed"] == 52000)
                    for key in ("mean", "crashes"):
                        self.assertEqual(frames[-1][side][key], expected[key])
                    self.assertAlmostEqual(frames[-1][side]["early"], expected["early"], places=14)
                    new[case] = [p for f in frames for p in f[side]["poses"]]
                    self.assertEqual(len(new[case]), 1000)
                if poses is not None:
                    self.assertEqual(poses, new)
                poses = new
                for index in (1, 2, 117, start["steps"]):
                    record = frames[index - 1]["model"]
                    audit = run.inspect(index)
                    self.assertEqual(audit["outcomes"][record["chosen"]][0], record["reward"])
                    self.assertEqual(len(audit["outcomes"]), record["count"])
                self.assertEqual(run.step()["step"], 1)
                with self.assertRaises(ValueError):
                    run.inspect(start["steps"])

    def test_reference_reads_only_completed_outcomes(self):
        run = Experiment(model="faster", reference="original", body="rover", seed=52000, delay=40)
        other = Experiment(model="faster", reference="neutral", body="rover", seed=52000, delay=40)
        for frame in range(1, 11):
            a, b = run.step(frame % 2 == 0), other.step(frame % 2 == 0)
            self.assertEqual(len(run.reference.scores), frame * 4 // 5)
            self.assertEqual(len(a["reference"]["poses"]), 4)
            self.assertEqual(a["model"], b["model"])
            self.assertEqual(a["model"]["count"], 19 if frame % 2 else 21)
        with self.assertRaises(ValueError):
            Experiment(model="immediate", delay=40)
        for bad in (-1, True, 40.0, 41):
            with self.assertRaises(ValueError):
                Experiment(model="original", delay=bad)
