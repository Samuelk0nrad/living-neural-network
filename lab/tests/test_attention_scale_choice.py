"""Cross-check the locked scaling decision and its provenance without a GPU."""

import hashlib
import json
import unittest
from itertools import product

import numpy as np

from lab.continual import latency_selection, selection, transfer_check
from lab.continual.attention import choice, scale, screen, trust
from lab.continual.attention import scale_choice as study


def digest(*keys):
    return hashlib.sha256(repr(keys).encode()).hexdigest()


def synthetic():
    # Cloning the corresponding CPU control throughout produces an exact tie
    # with at least one mandatory reference, including its body and goal scores.
    references = {
        (r["case"], r["init"]): r for r in json.loads(screen.SOURCE.read_text())["runs"] if r["case"] in trust.REFERENCE
    }
    raw = {"numpy": np.__version__, **json.loads(json.dumps(scale.settings())), "training": [], "runs": []}
    times = []
    for case, i in product(scale.CASES, selection.INITS):
        key = {"case": case, "init": i, "sha256": digest(case, i)}
        count = scale.REGIMES[scale.CASES[case][0]][0]
        raw["training"].append(
            {
                **key,
                "parameters": scale.dimensions(case)[2],
                "updates": 8192,
                "losses": [0.2] * 8,
                "data": digest(count, i),
            }
        )
        times.append(
            {
                **key,
                "device": "synthetic",
                "cuda": "1",
                "torch": "2",
                "peak_bytes": 2048,
                "setup_s": 0.1,
                "train_s": 0.5,
            }
        )
    for k, i in product(scale.COMBINATIONS, selection.INITS):
        case, rule = scale.COMBINATIONS[k]
        source = references[rule, i]
        raw["runs"].append(
            {
                "case": k,
                "init": i,
                "sha256": digest(case, i),
                **{name: source[name] for name in ("trials", "delayed", "goals", "moving")},
            }
        )
    return raw, times


class ScaleChoiceTests(unittest.TestCase):
    def test_both_rules_share_one_file_but_neither_numerical_replay_can_win(self):
        raw, times = synthetic()
        for row in raw["runs"]:
            if row["case"] in scale.ANCHORS:
                for key in ("trials", "delayed"):
                    row[key] = [dict(t, mean=1.0) for t in row[key]]
        values, rows, winner = study.summarize(raw)
        self.assertEqual(len(values), 38)
        self.assertEqual(set(values), set(study.NAMES))
        self.assertEqual(set(rows), set(scale.COMBINATIONS) - set(scale.ANCHORS))
        self.assertIsNone(winner)
        for anchor in scale.ANCHORS:
            self.assertEqual(
                choice.choose({anchor: {k: choice.compare(values, anchor, k) for k in trust.REFERENCE}}), anchor
            )
        challenger = "fresh-signed/fixed8"
        # Ordinary-only improvements do not pass. Raising the delayed scores too does.
        for key, expected in (("trials", None), ("delayed", challenger)):
            for row in raw["runs"]:
                if row["case"] == challenger:
                    row[key] = [dict(t, mean=0.95) for t in row[key]]
            self.assertEqual(study.summarize(raw)[-1], expected)
        self.assertIn(f"**Nominate {study.NAMES[challenger]}", study.report(raw, times))

    def test_reject_incomplete_or_mismatched_training_and_visits(self):
        raw, _ = synthetic()
        for field in ("runs", "training"):
            with self.assertRaises(ValueError):
                study.validate({**raw, field: raw[field][:-1]})
            with self.assertRaises(ValueError):
                study.validate({**raw, field: raw[field][::-1]})
        for field, value in (("rate", 0.003), ("precision", "float16"), ("reward_penalty", 0.01), ("ticks", 5)):
            with self.assertRaises(ValueError):
                study.validate({**raw, field: value})
        for field, value in (
            ("parameters", 9),
            ("updates", 8191),
            ("sha256", "z" * 64),
            ("sha256", raw["training"][1]["sha256"]),
            ("data", digest("unchecked")),
            ("losses", [np.nan] * 8),
            ("losses", [0.1]),
        ):
            training = [{**raw["training"][0], field: value}, *raw["training"][1:]]
            with self.assertRaises(ValueError):
                study.validate({**raw, "training": training})
        for key, i in (("trials", 0), ("delayed", 6), ("goals", 12), ("moving", 215)):
            row = raw["runs"][i]
            for bad in ({"sha256": raw["runs"][i - 1]["sha256"]}, {key: row[key][:-1]}):
                runs = raw["runs"].copy()
                runs[i] = {**row, **bad}
                with self.assertRaises(ValueError):
                    study.summarize({**raw, "runs": runs})
        first = raw["runs"][0]
        fewer = [{**first["trials"][0], "proposals": 4999}, *first["trials"][1:]]
        with self.assertRaises(ValueError):
            study.summarize({**raw, "runs": [{**first, "trials": fewer}, *raw["runs"][1:]]})

    def test_timing_pairing_and_units(self):
        raw, times = synthetic()
        self.assertTrue(all(len(v) == 6 for v in study.costs(raw, times).values()))
        for invalid in (times[::-1], times[:-1]):
            with self.assertRaises(ValueError):
                study.costs(raw, invalid)
        for field, value in (
            ("setup_s", np.nan),
            ("train_s", -1.0),
            ("peak_bytes", 0),
            ("device", "another GPU"),
            ("sha256", digest("wrong")),
        ):
            with self.assertRaises(ValueError):
                study.costs(raw, [{**times[0], field: value}, *times[1:]])

    def test_matched_controls(self):
        for title, pairs in study.controls():
            self.assertEqual(len(pairs), len(set(pairs)))
            for first, second in pairs:
                a, r = scale.COMBINATIONS[first]
                b, s = scale.COMBINATIONS[second]
                left, right = scale.CASES[a], scale.CASES[b]
                self.assertEqual(sum(m != n for m, n in zip((*left, r), (*right, s), strict=True)), 1, title)
                if r != s:
                    self.assertEqual((r, s), ("adaptive", "fixed8"))
                    self.assertEqual(a, b)
                if left[1] != right[1]:
                    self.assertLess(abs(scale.dimensions(a)[2] / scale.dimensions(b)[2] - 1), 0.01)

    @unittest.skipUnless(scale.SOURCE.is_file(), "The training archive is still being collected")
    def test_archived_scores_and_report(self):
        raw = json.loads(scale.SOURCE.read_text())
        times = json.loads(scale.TIMES.read_text())
        self.assertEqual(study.OUTPUT.read_text(), study.report(raw, times))
        values, rows, candidate = study.summarize(raw)
        self.assertEqual(candidate, choice.choose(rows))
        self.assertEqual((len(raw["training"]), len(raw["runs"]), len(times)), (108, 216, 108))
        self.assertEqual(
            [seed for i in selection.INITS for seed in latency_selection.seeds(i)], list(range(44000, 44024))
        )
        for k in scale.COMBINATIONS:
            records = [r for r in raw["runs"] if r["case"] == k]
            for key, field in (("trials", "main"), ("delayed", "delayed")):
                direct = [sum(t["mean"] for t in r[key]) / 28 for r in records]
                np.testing.assert_allclose(values[k][field], direct, atol=1e-14, rtol=0)
                failures = [
                    sum(t["crashes"] for r in records for t in r[key] if t["body"] == b)
                    for b in transfer_check.FAILURES
                ]
                np.testing.assert_array_equal(values[k][key + "_failures"], failures)
