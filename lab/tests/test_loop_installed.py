"""Verify the frozen viewer comparison on off-study starts and synthetic records."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval
from lab.continual.loop import archive, cohort, installed, reference, streaming
from lab.continual.proposals import spec
from lab.watch.experiment import MODELS


def fixture():
    """All candidates better in every block with matched histories and no failures."""
    data = {k: np.asarray(v) for k, v in installed.metadata().items()}
    for k, axes in installed.SHAPES.items():
        shape = (len(installed.CASES), *installed.STARTS.shape, *axes)
        if k in ("menus", "actions"):
            data[k] = np.full(shape, "4" * 64)
        else:
            data[k] = np.zeros(shape)
            data[k][2:] = 0.25
    data["menus"][2:] = ""
    data["values"][..., 3] = 0
    data["lag"][..., 3] = 0
    return data


class Installed(TestCase):
    def test_exact_policies_and_distinct_starts(self):
        np.testing.assert_array_equal(installed.STARTS, np.arange(680000, 680096).reshape(12, 8))
        ids = installed.identities()
        self.assertEqual(len(installed.PROTECTED_OUTCOMES), 21)
        self.assertEqual(len(set(installed.PROTECTED_OUTCOMES)), 21)
        self.assertEqual(ids["rank"]["source"], spec.rank(1020)[1])
        self.assertEqual(ids["rank"]["method"], "relative-regret")
        self.assertEqual([x["seed"] for x in ids.values()], [460, 1020, 1240] + [201260] * 5)
        self.assertEqual([x["interval_ms"] for x in ids.values()], [80, 80] + [40] * 6)
        self.assertEqual(len({x["sha256"] for x in ids.values()}), 8)
        with (
            patch.dict(MODELS, {"candidate": replace(MODELS["candidate"], sampling="uniform")}),
            self.assertRaisesRegex(ValueError, "policy or timing"),
        ):
            installed.identities()

    def test_both_menu_policies_match_independent_physics(self):
        seed, name = 8750123, "cartpole"
        choices = command_interval.proposals(seed, 1, 4, "budget")
        expected = np.concatenate([menu * np.abs(menu).max(1, keepdims=True) for menu in choices])
        digest = hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
        for case, delay in (("fit460", 0), ("rank", 40)):
            row, actions, menus = installed.native(case, seed, name, delay)
            np.testing.assert_allclose(row, reference.control(case, 1020, name, delay, seed), rtol=0, atol=2e-12)
            self.assertEqual(menus, digest)
            self.assertEqual(len(actions), 64)

    def test_midpoint_feedback_and_pending_motor_match_independent_clock(self):
        seed = 8750123
        key = installed.PRESETS["changing"]
        row, _, menus = installed.native("changing", seed, "rover", 40)
        net = MODELS[key].load("frozen", seed).model
        expected, calls = streaming.rollout(net, "rover", [seed], 40, schedule=np.full((250, 1), 2))
        np.testing.assert_array_equal(calls, 2)
        np.testing.assert_allclose(row[:4], expected[0, :4], rtol=0, atol=2e-12)
        self.assertAlmostEqual(row[4], expected[0, 4], places=7)
        self.assertEqual(menus, "")

    def test_missing_starts_mixed_menus_and_broken_prefixes_are_rejected(self):
        data = fixture()
        installed.check(data)
        for key, index, value in (
            ("seeds", (0, 1), 680000),
            ("menus", (1, 0, 0, 1, 0), "0" * 64),
            ("actions", (6, 0, 6, 4, 1), ""),
            ("values", (4, 0, 2, 0, 0, 3), 0.5),
            ("switch", (2, 0, 0, 1, 3), -0.5),
            ("lag", (3, 0, 0, 1, 0, 0), 0.55),
            ("moving", (0, 0, 0, 1), np.nan),
            ("goals", (1, 0, 0, 2, 3), 1.01),
        ):
            with self.subTest(key=key):
                copy = data[key].copy()
                copy[index] = value
                with self.assertRaises(ValueError):
                    installed.check({**data, key: copy})
        with self.assertRaises(ValueError):
            installed.check({**data, "extra": np.zeros(2)})

    def test_twelve_comparisons_and_separate_guard_vetoes(self):
        data = fixture()
        data["goals"][installed.CASES.index("physics"), ..., 3] = -0.2
        drone = archive.BODIES.index("raw_drone")
        data["values"][installed.CASES.index("fixed"), 0, 0, drone, 0, 3] = 1
        with TemporaryDirectory() as temp, patch.object(cohort, "FOLDER", Path(temp)):
            folder = Path(temp) / "installed"
            with patch.multiple(installed, ROOT=folder, FILE=folder / "visits.npz"):
                archive.output(installed.FILE, **data)
                self.assertEqual(list(installed.validate()), ["installed/visits.npz"])
                with self.assertRaises(FileExistsError):
                    installed.evaluate(1)
                r = installed.summary()
        json.dumps(r, allow_nan=False)
        self.assertEqual(len(r["tests"]), 12)
        for result in r["tests"].values():
            self.assertTrue(result["passed"])
            self.assertEqual(result["adjusted"], 12 / 4096)
            self.assertEqual(result["positive"], 12)
        for ref in installed.CONTROLS:
            self.assertEqual(r["guards"]["physics-" + ref]["decision"]["losses"], ["reversal"])
            self.assertEqual(r["guards"]["fixed-" + ref]["decision"]["increased"], ["raw_drone"])
        self.assertEqual({k for k, v in r["both"].items() if not v}, {"physics", "fixed"})
