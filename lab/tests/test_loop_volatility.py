"""Paired hidden changes, identical pre-feedback histories and memory-only interventions."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import goals, worlds
from lab.continual.loop import archive, cohort, utility
from lab.continual.loop import volatility as v
from lab.continual.loop.rhythm import Rhythm


class Treatment(TestCase):
    def test_schedule_and_starts_are_matched(self):
        self.assertEqual(v.FITS, utility.FITS)
        used = set()
        for i in v.FITS:
            cfg = replace(utility.schedule("changing", i), stream=810000 + i, variety=14)
            self.assertEqual(v.schedule("single", i), cfg)
            self.assertEqual(v.schedule("hazard", i), replace(cfg, variety=15))
            self.assertTrue(all(kind == 15 for *_, kind in v.schedule("hazard", i).batches()))
            for case in ("parent", "fixed", "changing"):
                self.assertEqual(v.path(case, i), utility.path(case, i))
            starts = v.seeds(i)
            self.assertEqual(starts[0], 620000 + v.FITS.index(i) * 8)
            for family in v.FAMILIES:
                seed, motors = v.hidden_seeds(i, family)
                starts.extend([seed, *motors])
            self.assertEqual(len(set(starts)), 8 + 5 * 9)
            self.assertTrue(used.isdisjoint(starts))
            used.update(starts)
        self.assertTrue(used.isdisjoint(s for i in v.FITS for s in utility.seeds(i)))
        for case, seed in (("changing", v.FITS[0]), ("hazard", 1240)):
            with self.assertRaises(ValueError):
                v.schedule(case, seed)

    def test_export_checks_parent_recipe_and_history_without_training(self):
        i = v.FITS[0]
        with (
            TemporaryDirectory() as work,
            patch.object(v, "ROOT", Path(work) / "portable"),
            patch.object(cohort, "TRAIN", Path(work) / "training"),
        ):
            v.fit("parent", i, resume=True)
            with np.load(v.path("parent", i), allow_pickle=False) as t:
                initial = dict(t)
            case = "hazard"
            # Only synthetic metadata for the recovery test. All files are temporary.
            info = json.loads(str(initial.pop("meta")))
            info["recipe"] = asdict(v.schedule(case, i))
            info["source"] = {"seed": i, "step": 3072, "sha256": archive.digest(v.path("parent", i))}
            src = cohort.TRAIN / f"volatility-{case}-{i}" / "step-3072.npz"
            archive.output(src, meta=json.dumps(info), **initial)
            v.fit(case, i, resume=True)
            self.assertEqual(archive.digest(src), archive.digest(v.path(case, i)))
            v.fit(case, i, resume=True)
            with self.assertRaises(ValueError):
                v.fit(case, i, resume=False)
            with self.assertRaises(ValueError):
                v.model("single", i, file=src)
            for key, value in (("source", {**info["source"], "seed": 1}), ("history", info["history"][:-1])):
                archive.output(src, meta=json.dumps({**info, key: value}), **initial)
                with self.assertRaises(ValueError):
                    v.model(case, i, file=src)


def independent(net, lag, erase, scenario):
    """Direct visit without copying a driver, physical world or prior trajectory."""
    starts = [6842000, 6842001]
    rng = np.random.default_rng(6841000)
    body = worlds.Batch(rng, 2, family="cable", sensors=5, motors=3, ticks=2)
    a = rng.choice([-0.45, 0.45], (2, 2))
    b, c = rng.uniform(-0.72, 0.72, (2, 2, 2))
    driver = Rhythm(net, 5, 3, starts)
    onset = 4 if scenario == "early" else 10
    r = np.zeros(2)
    pending = np.zeros((2, 3))
    trace = []
    for t in range(onset + 8):
        if t == onset + 1 and erase:
            driver.agent.h.fill(0)
        if t % 2:
            u = driver.middle(body.observation, r)
        else:
            u = driver.start(body.observation, r, requests=[True, True])
        body.step(pending if lag else u)
        pending = u
        goal = a
        if scenario in ("settled", "repeated") and t < 7:
            goal = c
        if t >= onset:
            if scenario in ("early", "reversal"):
                goal = -a
            elif scenario in ("redraw", "repeated"):
                goal = b
        r = goals._score(body.observation, goal)
        trace.append(r)
    y = np.array(trace)[onset:]
    return np.stack((trace[onset - 1], y[0], y[1], y[:4].mean(0), y[4:].mean(0), y.mean(0)), -1)


class Measurements(TestCase):
    def test_all_forked_conditions_match_direct_visits(self):
        net = v.model("parent", v.FITS[0])
        for delay in archive.DELAYS:
            scores = v.hidden(net, "cable", 6841000, [6842000, 6842001], delay, events=(4, 7, 10), window=4)
            for (j, name), erase in product(enumerate(v.SCENARIOS), (0, 1)):
                expected = independent(net, delay, erase, name)
                np.testing.assert_array_equal(scores[j, erase], expected)
            np.testing.assert_array_equal(scores[:, 0, :, :2], scores[:, 1, :, :2])
            if delay:
                np.testing.assert_array_equal(scores[:, 0, :, 2], scores[:, 1, :, 2])
            else:
                self.assertTrue((scores[:, 0, :, 2] != scores[:, 1, :, 2]).any())
            self.assertTrue((scores[:, 0, :, -1] != scores[:, 1, :, -1]).any())
        with self.assertRaises(ValueError):
            v.hidden(net, "cable", 6841000, [6842000], 20)
        with self.assertRaises(ValueError):
            v.hidden(net, "cable", 6841000, [6842000], 0, events=(10, 4, 7))

    def test_corrupted_axes_timing_and_rewards_are_rejected(self):
        k, i = "parent", v.FITS[0]
        data = v.metadata(k, i)
        data.update({name: np.zeros(shape) for name, shape in v.shapes().items()})
        v.check(k, i, data)
        for field, where, value in (
            ("hidden", (0, 0, 0, 0, 0, 1), 0.8),
            ("hidden", (0, 1, 0, 1, 0, 2), 0.8),
            ("hidden", (0, 0, 1, slice(None), 0, 0), 0.8),
            ("hidden", (0, 0, 4, slice(None), 0, 0), 0.8),
            ("hidden", (0, 0, 1, 1, 0, 5), 0.8),
            ("native", (0, 0, 0, 3), 0.5),
            ("native", (0, 1, 0, 4), 1.1),
            ("native", (0, 0, 0, 0), np.nan),
        ):
            data[field][where] = value
            with self.assertRaises(ValueError):
                v.check(k, i, data)
            data[field][where] = 0.0
        for key, value in (
            ("source", "different"),
            ("starts", data["starts"][::-1]),
            ("motor_seeds", data["motor_seeds"][::-1]),
            ("native", data["native"].astype(np.float32)),
            ("extra", True),
        ):
            with self.assertRaises(ValueError):
                v.check(k, i, {**data, key: value})

    def test_temporary_evaluation_and_independent_replay(self):
        k, i = "parent", v.FITS[0]
        with (
            TemporaryDirectory() as work,
            patch.object(v, "ROOT", Path(work)),
            patch.object(v, "ProcessPoolExecutor", ThreadPoolExecutor),
            patch.object(archive, "BODIES", ("polar",)),
            patch.object(v, "FAMILIES", ("slide",)),
            patch.object(v, "seeds", return_value=list(range(6850000, 6850008))),
            patch.object(v, "hidden_seeds", return_value=(6851000, list(range(6852000, 6852008)))),
            patch.object(v, "hidden", partial(v.hidden, events=(4, 7, 10), window=4)),
            patch.object(v, "EVENTS", (4, 7, 10)),
            patch.object(v, "WINDOW", 4),
        ):
            v.evaluate([k], [i], 1, resume=False, replay=False)
            file = v.trial(k, i)
            before = (archive.digest(file), file.stat().st_mtime_ns)
            v.evaluate([k], [i], 1, resume=True, replay=False)
            with self.assertRaises(ValueError):
                v.evaluate([k], [i], 1, resume=False, replay=False)
            v.evaluate([k], [i], 1, resume=False, replay=True)
            self.assertEqual(before, (archive.digest(file), file.stat().st_mtime_ns))
            with np.load(file, allow_pickle=False) as t:
                rows = dict(t)
            rows["native"][0, 0, 0, 0] *= 0.5
            archive.output(file, **rows)
            with self.assertRaises(AssertionError):
                v.evaluate([k], [i], 1, resume=True, replay=True)

    def test_summary_preserves_fits_delays_and_memory_direction(self):
        def fake(case, i):
            row = {name: np.zeros(shape) for name, shape in v.shapes().items()}
            if case == "hazard":
                row["hidden"][0, 0, -1, 0, :, 3:] = 0.5
                row["hidden"][:, :, 1, 0, :, 3:] = 0.125 if i > v.FITS[1] else -0.125
                row["native"][:, :, :, 0] = -0.125
                row["native"][archive.BODIES.index("raw_drone"), 1, 0, 3] = 1
            return row

        with patch.object(v, "read", side_effect=fake), patch.object(v, "model"):
            result = v.summary()
        json.dumps(result, allow_nan=False)
        item = result["scores"]["hazard"]["repeated"]
        self.assertAlmostEqual(item["mean"], 0.05)
        self.assertAlmostEqual(item["by_family"]["slide"], 0.25)
        self.assertAlmostEqual(item["by_delay"]["0"], 0.1)
        self.assertAlmostEqual(item["by_delay"]["40"], 0)
        self.assertAlmostEqual(item["memory_by_delay"]["0"], 0.1)
        self.assertAlmostEqual(item["memory_by_delay"]["40"], 0)
        self.assertAlmostEqual(item["memory"]["gain"], 0.05)
        self.assertEqual(len(item["blocks"]), 12)
        self.assertEqual(set(result["tests"]), {"stable", "repeated"})
        self.assertEqual(result["tests"]["repeated"]["adjusted"], 2 / 4096)
        self.assertEqual(result["tests"]["stable"]["positive"], 10)
        self.assertEqual(result["tests"]["stable"]["adjusted"], 79 / 4096)
        self.assertAlmostEqual(result["native"]["gain"], -0.125)
        self.assertEqual(result["records"]["hazard"]["delayed_failures"]["raw_drone"], len(v.FITS))

    def test_inventory_contains_all_and_only_trial_and_model_files(self):
        i = v.FITS[0]
        with (
            TemporaryDirectory() as work,
            patch.object(cohort, "FOLDER", Path(work)),
            patch.object(v, "ROOT", Path(work) / "volatility"),
            patch.object(v, "FITS", (i,)),
            patch.object(v, "CASES", ("single", "hazard")),
            patch.object(v, "read"),
            patch.object(v, "model"),
        ):
            expected = {}
            for k, kind in product(v.CASES, ("models", "trials")):
                file = v.ROOT / kind / f"{k}-{i}.npz"
                archive.output(file, k=k)
                expected[f"volatility/{kind}/{file.name}"] = archive.digest(file)
            self.assertEqual(v.validate(), expected)
            archive.output(v.ROOT / "extra.npz", y=1)
            with self.assertRaises(ValueError):
                v.validate()
