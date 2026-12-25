"""Receipt integrity, practice schedules and selection boundaries for one frozen controller."""

import collections
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, coverage, flight, flight_budget
from lab.continual.loop import demo_results as report
from lab.continual.loop import demo_selection as choice
from lab.continual.loop import demo_training as d
from lab.continual.loop import demo_trials as t


def fixture():
    # Convenient exact binary values. Keep all nonfailure bodies free of events.
    native = np.zeros((11, 2, 8, 6))
    native[..., :3] = 0.75
    goals = np.full((8, 4, 2, 3), 0.75)
    goals[:, :, 1, 1:] = -0.75
    return {"native": native, "goals": goals, "tracker": np.full((8, 4), 0.75), "single": np.full((8, 3, 3), 0.75)}


class Demonstration(unittest.TestCase):
    def test_schedule_preserves_multiplicity_and_seeds(self):
        for i in d.FITS:
            base = flight_budget.schedule(i)
            cfg = d.schedule("persistent", i, final=True)
            self.assertEqual(cfg, d.schedule("reordered", i, final=True))
            self.assertEqual((cfg.seed, cfg.stream, cfg.updates, cfg.lr), (i, base.stream, 65536, 0.0004))
            self.assertEqual(collections.Counter(cfg.batches()), collections.Counter(base.batches() * 4))
            for j in range(0, 64, 8):
                self.assertEqual(cfg.batches()[j : j + 4], ((8, 2, 12),) * 4)
                self.assertEqual(len(set(cfg.batches()[j + 4 : j + 8])), 1)
        self.assertEqual(d.schedule("original", 1240, final=False), flight_budget.schedule(1240))
        self.assertEqual(d.treatment("reordered"), "both_changes")
        self.assertEqual(d.treatment("reordered", partial=True), "both_one")
        self.assertEqual(d.treatment("persistent", partial=True), "both_long_one")
        self.assertTrue(set(coverage.PILOT).isdisjoint(coverage.GPU))
        with self.assertRaises(ValueError):
            d.schedule("persistent", 1241, final=False)

    def test_fixed_shape_and_source(self):
        meta = t._metadata(d.PARENT, False, 0)
        data = fixture()
        t.check(d.PARENT, False, 0, meta | data)
        with self.assertRaisesRegex(ValueError, "starts changed"):
            t.check(d.PARENT, False, 1, meta | data)
        with self.assertRaisesRegex(ValueError, "Feedback changed"):
            data["goals"][0, 0, 0, 0] = 0
            t.check(d.PARENT, False, 0, meta | data)
        with self.assertRaisesRegex(ValueError, "Steady motor"):
            t.check(d.PARENT, False, 0, meta | fixture() | {"single": np.zeros((8, 3, 3))})
        self.assertFalse(set(t.DEVELOPMENT).intersection(t.REHEARSAL))
        self.assertEqual(sum(t.blocks(True), ()), tuple(range(1510000, 1510096)))

    def test_imported_rehearsal_also_requires_the_chosen_controller(self):
        with patch.object(choice, "selected_file", return_value="reordered") as selected:
            with self.assertRaisesRegex(ValueError, "Rehearse only"):
                t.collect(None, "persistent", fresh=True, replay=False, resume=False)
            selected.assert_called_once_with(verify=True)

    def test_timing_no_divergence_and_late_action(self):
        with patch.object(choice, "LOCK", Path(__file__)):
            meta = t._metadata(d.PARENT, True, 0)
            a = np.full((8, 4), -1, dtype=np.int32)
            data = meta | fixture() | {"event_ms": a}
            with self.assertRaisesRegex(ValueError, "Slider score"):
                t.check(d.PARENT, True, 0, data)
            data["goals"][:, 0, 1] = data["goals"][:, 0, 0]
            t.check(d.PARENT, True, 0, data)
            a[0] = (10040, 10040, 12000, 12040)
            data["goals"][0, 0, 1, 1] = -0.5
            with self.assertRaisesRegex(ValueError, "Slider score"):
                t.check(d.PARENT, True, 0, data)
            a[0] = (10040, 10040, 10080, 10120)
            t.check(d.PARENT, True, 0, data)
            for bad in (
                (10000, 10040, 10080, 10120),
                (10040, 10040, 10080, 10080),
                (-1, -1, 10080, -1),
                (10041, 10080, 10120, -1),
            ):
                a[0] = bad
                with self.assertRaisesRegex(ValueError, "Impossible"):
                    t.check(d.PARENT, True, 0, data)

    def test_freeze_requires_current_committed_inputs_but_reading_does_not_need_git(self):
        with patch.object(choice.subprocess, "check_output", return_value="a" * 40) as git:
            with self.assertRaisesRegex(ValueError, "checkout"):
                choice._check_revision("b" * 40)
            git.side_effect = ["a" * 40, " M lab/continual/loop/demo_selection.py"]
            with self.assertRaisesRegex(ValueError, "Commit the controller"):
                choice._check_revision("a" * 40)
            git.side_effect = ["a" * 40, "", "tracked files"]
            choice._check_revision("a" * 40)

    def test_no_delay_or_body_or_wire_can_hide_in_a_mean(self):
        base = choice.metrics(fixture())
        winner = choice.assess(base, base)
        self.assertTrue(winner["eligible"])
        data = fixture()
        data["native"][archive.BODIES.index(flight.BODY), 1, :5, 3] = 1
        score = choice.assess(choice.metrics(data), base)
        self.assertEqual(score["margins"]["flight"], -0.125)
        self.assertTrue(score["eligible"])
        for name in choice.RETAIN:
            m = deepcopy(base)
            m["native"][name] -= 0.051
            self.assertFalse(choice.assess(m, base)["eligible"])
        for name in t.WIRES:
            m = deepcopy(base)
            m["single"][name][1] -= 0.21
            self.assertFalse(choice.assess(m, base)["eligible"])
        for key in ("goals", "slider", "advantage"):
            self.assertFalse(choice.assess(base | {key: 0.49}, base)["eligible"])

    def test_decisions_are_applied_in_the_registered_order(self):
        control = choice.metrics(fixture())
        strong = choice.assess(control, control)
        failed = deepcopy(strong)
        failed["one_wire"]["rover"] = -0.01
        failed.update(eligible=False, worst=-0.01)
        results = {k: failed for k in d.CASES}
        self.assertTrue(choice.needs_single(results))
        self.assertEqual(choice.rank(results, final=False), "original")
        self.assertEqual(choice.rank(results, final=True), d.PARENT)
        results["persistent"] = strong
        self.assertFalse(choice.needs_single(results))
        results[d.FINAL[1]] = strong
        self.assertEqual(choice.rank(results, final=True), "persistent")
        results[d.FINAL[2]] = strong | {"mean_flight": 0.76}
        self.assertEqual(choice.rank(results, final=True), d.FINAL[2])
        results[d.FINAL[3]] = failed | {"worst": 0.9, "mean_flight": 1}
        self.assertEqual(choice.rank(results, final=True), d.FINAL[2])

    def test_receipt_is_exclusive_and_detects_a_changed_choice(self):
        with tempfile.TemporaryDirectory() as work:
            lock = Path(work) / "receipt.json"
            record = {"chosen": d.PARENT, "revision": "a" * 40, "sha256": archive.digest(d.path(d.PARENT))}
            with patch.object(choice, "LOCK", lock), patch.object(choice, "_receipt", return_value=record):
                choice._write_once(lock, record)
                self.assertEqual(choice.selected_file(verify=True), d.PARENT)
                with self.assertRaises(FileExistsError):
                    choice._write_once(lock, record)
                lock.write_text(json.dumps(record | {"sha256": "0" * 64}))
                with self.assertRaises(ValueError):
                    choice.selected_file(verify=True)

    def test_single_wire_both_indices_preserve_original_prefix(self):
        seeds = list(t.DEVELOPMENT[:2])
        net = d.model(d.PARENT)
        for b in t.WIRES:
            rows = t._wire(net, seeds, b)
            self.assertEqual(rows.shape, (2, 3))
            self.assertTrue(np.all(rows[:, 1] != rows[:, 2]))

    def test_exact_rehearsal_gates_and_generated_model_card(self):
        baseline = {k: np.concatenate([v] * 12, axis=2 if k == "native" else 0) for k, v in fixture().items()}
        baseline["event_ms"] = np.tile([10040, 10040, 10040, 10080], (96, 1))
        data = deepcopy(baseline)
        data["goals"][72:, 0, 1, 1:] = 0.75
        data["native"][archive.BODIES.index(flight.BODY), 1, :, 3] = 1
        # An application can show feedback without clearing the separate flight threshold.
        score = report.rehearsal(data, baseline)
        self.assertTrue(score["ready"])
        self.assertFalse(score["flight_pass"])
        self.assertEqual(score["hidden"]["slide"]["wins"], 72)
        self.assertGreater(score["interval"][0], 0.0)
        self.assertEqual(score["events"]["command"]["median"], 40)
        row = score["admission"]
        wire = {"reward": 0.1, "late": 0.2, "events": 5, "active_reward": 0.3}
        card = report.results(
            {
                "chosen": d.PARENT,
                "fresh": score,
                "training_recipe": d.PILOTS[0],
                "mixed_reversals": True,
                "model_sha256": "a" * 64,
                "selection_sha256": "b" * 64,
                "file": "test.npz",
                "revision": "c" * 40,
                "unseen": [{"delay": [wire, wire]}] * 2,
                "development": {k: row for k in d.CASES},
            }
        )
        self.assertIn("72 of 96", card)
        self.assertIn("flight check **failed**", card)
        data["goals"][71, 0, 1, 1:] = 0.75
        self.assertFalse(report.rehearsal(data, baseline)["ready"])
        for b in report.BODIES:
            for delay in (0, 1):
                data = deepcopy(baseline)
                data["native"][archive.BODIES.index(b), delay, 71:, 0] = 0
                score = report.rehearsal(data, data)
                self.assertTrue(score["admission"]["eligible"])
                self.assertEqual(sum(not v for v in score["checks"].values()), 1)
                self.assertFalse(score["ready"])

    def test_independent_feedback_rehearsal_matches_batched_evaluator(self):
        from lab.continual.loop import guard_groups

        net = d.model(d.PARENT)
        times, windows = t._events(net, 1120000)
        self.assertEqual(times, [10040, 10040, 10040, 10080])
        expected = guard_groups._reversed(net, [1120000], "slide")
        np.testing.assert_array_equal(windows, expected[0])
