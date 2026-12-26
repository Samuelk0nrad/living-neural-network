"""Synthetic matched reversal panels. No checkpoints, simulator or recorded data needed."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual.loop import change_flight as change
from lab.continual.loop import reversal_age as age


def contact(y, tick):
    y[..., tick : tick + 50] = 2
    if tick + 50 < y.shape[-1]:
        y[..., tick + 50] = 3


class ReversalAge(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weights = {"copy-steady-a-plain": "b" * 64, "copy-flip-a-plain": "a" * 64}
        for at in (25, 75, 150):
            self.write(at)

    def write(self, at, modify=None, **changes):
        meta = dict(
            change.PROTOCOL,
            batch=256,
            seed=2637000,
            seconds=11,
            pack=2,
            at=at,
            channels=[12],
            modes=list(change.MODES),
            models=["copy-flip-a-plain", "copy-steady-a-plain"],
            weights=["a" * 64, "b" * 64],
            torch="test",
            device="cpu",
        )
        meta.update(changes)
        data = {
            "panel": np.array(json.dumps(meta)),
            "trace": np.ones((2, 1, 3, 256, 550), np.uint8),
            "lag": np.arange(256) >= 128,
            "ports": change._ports(meta["seed"], 256),
        }
        if modify:
            modify(data)
        np.savez(self.directory / f"age-{at}.npz", **data)

    def test_prior_loss_regain_and_relaunch(self):
        def modify(data, at):
            y = data["trace"][0, 0]
            contact(y[:, 0], 10)  # stable again before the preceding second
            y[:, 1, 100] = 0  # first tick of preceding second
            if at != 75:
                return
            single, double = y[1], y[2]
            single[1, 150] = 0  # no prior hold
            contact(single[2], 150)
            single[3:6, 150] = 0
            single[3, 200:] = 0  # 49 stable ticks
            single[4, 201:] = 0  # 50 stable ticks, then lost again
            single[6, 399] = 0  # last tick of final second
            contact(single[7], 400)  # just beyond the window
            single[8, 350] = 0  # first tick of final second
            single[9, 150] = 0
            contact(single[9], 201)  # regained before first contact
            double[128, 152] = 0  # first affected tick with delay
            contact(double[129], 152)

        for at in (25, 75, 150):
            self.write(at, lambda data, at=at: modify(data, at))
        rows = age.summary(self.directory, self.weights)
        self.assertEqual(len(rows), 18)
        pooled, direct, delayed = [r for r in rows if r["at"] == 75 and r["name"] == "copy-flip-a-plain"]
        self.assertEqual([r["lag_ms"] for r in (pooled, direct, delayed)], [None, 0, 40])
        self.assertEqual((direct["launches"], direct["survived"], direct["prior_hold"]), (128, 127, 126))
        self.assertEqual(direct["steady"]["final_hold"], 127)
        self.assertEqual(
            direct["single"],
            {"clear": 125, "final_hold": 121, "prior_hold": 126, "prior_lost": 7, "prior_regained": 3},
        )
        self.assertEqual(
            delayed["double"],
            {"clear": 127, "final_hold": 127, "prior_hold": 128, "prior_lost": 2, "prior_regained": 1},
        )
        for mode in change.MODES:
            for k, count in pooled[mode].items():
                self.assertEqual(count, direct[mode][k] + delayed[mode][k])
        report = age.results(self.directory, self.weights)
        self.assertIn("125 · 121 · 3/7", report)
        self.assertIn("127 · 127 · 1/2", report)
        self.assertIn("256 · 256 · —", report)

    def test_exact_five_second_window_at_each_age(self):
        for at in (25, 75, 150):

            def window(data, at=at):
                single = data["trace"][1, 0, 1]
                end = 2 * at + 250
                contact(single[0], end - 1)
                contact(single[1], end)

            self.write(at, window)
        rows = age.summary(self.directory, self.weights)
        selected = [r for r in rows if r["name"] == "copy-steady-a-plain" and r["lag_ms"] is None]
        self.assertEqual([r["age_s"] for r in selected], [1, 3, 6])
        for r in selected:
            self.assertEqual(r["steady"]["clear"], 256)
            self.assertEqual(r["single"]["clear"], 255)
            self.assertEqual(r["single"]["final_hold"], 255)

    def test_strict_panel_and_digest_checks(self):
        for changes in (
            {"pack": 1},
            {"device": "cuda"},
            {"seed": 2637001},
            {"torch": "different"},
            {"models": list(self.weights)},
            {"weights": list(self.weights.values())},
            {"channels": [38]},
            {"batch": 256.0},
            {"at_extra": 10},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.write(75, **changes)
                age.summary(self.directory, self.weights)
        self.write(75)
        for weights in ({}, dict.fromkeys(self.weights, "c" * 64)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                age.summary(self.directory, weights)

    def test_reject_unmatched_or_invalid_traces_even_after_cutoff(self):
        for key, index, value in (
            ("lag", 0, True),
            ("ports", (0, 0), 9),
            ("trace", (1, 0, 0, 0, 549), 0),  # unchanged twin differs beyond cutoff
            ("trace", (0, 0, 1, 0, 49), 0),  # pre-change mismatch
            ("trace", (0, 0, 2, 128, 51), 0),  # queued packet mismatch
            ("trace", (0, 0, 2, 0, 300), 3),  # relaunch without contact
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                self.write(25, lambda data, key=key, index=index, value=value: data[key].__setitem__(index, value))
                age.summary(self.directory, self.weights)


if __name__ == "__main__":
    unittest.main()
