"""Synthetic-only tests for transfer eligibility, visit pairing and held-out reporting."""

import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cohort, external, unseen


class Serial:
    map = staticmethod(map)


def source(case, i):
    return object(), f"synthetic-{case}-{i}"


def episode(task, seed, delay, case, net):
    # Distinct controlled outcomes for every task, independent from any real controller.
    j = unseen.TASKS.index(task)
    score = 0.02 * (j + 1) + unseen.CASES.index(case) * 0.01
    power = 0 if case == "idle" else 0.1
    initial = external.fingerprint([seed, j])
    actions = external.fingerprint([0 if case == "idle" else delay, score], [seed])
    return (score, score, power, score), initial, actions


class Eligibility(TestCase):
    def test_selects_all_and_only_remaining_compatible_tasks_without_running_worlds(self):
        axes = {**unseen.INTERFACES, ("other", "slow"): (7, 1, None)}
        active = []

        def load(d, t, *, task_kwargs):
            self.assertEqual(task_kwargs, {"random": 32})
            sensors, motors, repeat = axes[d, t]
            active.append((d, t))
            return SimpleNamespace(
                control_timestep=lambda: 0.04 / repeat if repeat else 0.025,
                observation_spec=lambda: {"a": np.empty(sensors - 1), "b": np.empty(())},
                action_spec=lambda: np.empty(motors),
                close=lambda: active.remove((d, t)),
            )

        suite = SimpleNamespace(BENCHMARKING=(*external.TASKS, *reversed(axes)), load=load)
        with (
            patch.dict(sys.modules, {"dm_control": SimpleNamespace(suite=suite)}),
            patch.object(external, "environment") as parent,
        ):
            unseen.environment()
            parent.assert_called_once()
            self.assertFalse(active)
            axes["other", "slow"] = (7, 1, 2)
            with self.assertRaisesRegex(ValueError, "clock-compatible"):
                unseen.environment()
            self.assertFalse(active)
            suite.BENCHMARKING = suite.BENCHMARKING[:-2]
            with self.assertRaises(ValueError):
                unseen.environment()

    def test_registered_fit_and_source_mapping(self):
        self.assertEqual([s for i in cohort.FITS for s in unseen.starts(i)], list(range(860000, 860096)))
        self.assertFalse(set(external.TASKS) & set(unseen.TASKS))
        self.assertEqual(len(unseen.TASKS), 6)
        self.assertEqual(len(unseen.DOMAINS), 4)
        self.assertEqual(len(unseen.cases()), 11)
        unseen.source.cache_clear()
        self.addCleanup(unseen.source.cache_clear)
        fake = SimpleNamespace(source=lambda k, i: (None, f"extra-{k}-{i}"))
        with (
            patch("lab.continual.loop.response_learning", fake, create=True),
            patch.object(external, "source", side_effect=source),
        ):
            for case in unseen.CASES:
                role = "extra" if case in unseen.EXTRA else "synthetic"
                self.assertEqual(unseen.source(case, 1241)[1], f"{role}-{case}-1241")
            for case, i in (("bad", 1241), ("idle", 1252)):
                with self.assertRaises(ValueError):
                    unseen.path(case, i)
                with self.assertRaises(ValueError):
                    unseen.source(case, i)


class Archive(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.enterContext(patch.object(cohort, "FOLDER", self.base))
        self.enterContext(patch.object(unseen, "ROOT", self.base / "unseen"))
        self.enterContext(patch.object(unseen, "source", side_effect=source))
        self.sim = self.enterContext(patch.object(external, "episode", side_effect=episode))
        self.enterContext(redirect_stdout(StringIO()))

    def measure(self, key, *, resume=False, replay=False):
        unseen.measure(Serial(), key, 1241, resume=resume, replay=replay)

    def test_original_resume_replay_and_refuse_changed_results(self):
        self.measure("physics")
        n = len(unseen.TASKS) * 2 * cohort.LIVES
        self.assertEqual(self.sim.call_count, n)
        self.measure("physics", resume=True)
        self.assertEqual(self.sim.call_count, n)
        with self.assertRaises(FileExistsError):
            self.measure("physics")
        self.measure("physics", replay=True, resume=True)
        self.assertEqual(self.sim.call_count, 2 * n)
        self.measure("idle")
        filename = unseen.path("physics", 1241)
        rows = unseen.read("physics", 1241)
        for field in ("actions", "values"):
            altered = rows[field].copy()
            if field == "actions":
                altered[0, 0, 0] = "b" * 64
            else:
                altered[0, 1, 0, 2] += 0.2
            archive.output(filename, **{**rows, field: altered})
            with self.assertRaises(AssertionError):
                self.measure("physics", replay=True)
        altered = rows["initial"].copy()
        altered[0, :, 0] = "d" * 64
        archive.output(filename, **{**rows, "initial": altered})
        with self.assertRaises(AssertionError):
            self.measure("physics", resume=True)

    def test_rejects_bad_draws_reward_power_and_lag_pairing(self):
        self.measure("idle")
        data = unseen.read("idle", 1241)
        for field in ("source", "tasks", "delays", "seeds", "interfaces", "version", "tapes", "clock_ms"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                unseen.check("idle", 1241, {**data, field: "not the same"})
        for field, value in (("initial", "c" * 64), ("actions", "e" * 64), ("actions", "q" * 64), ("actions", "x")):
            changed = data[field].copy()
            changed.flat[0] = value
            with self.assertRaises(ValueError):
                unseen.check("idle", 1241, {**data, field: changed})
        for column, value in ((0, np.nan), (0, -0.5), (1, 1.1), (2, 0.7), (3, 0)):
            changed = data["values"].copy()
            changed[0, 0, 0, column] = value
            with self.assertRaises(ValueError):
                unseen.check("idle", 1241, {**data, "values": changed})

    def test_manifest_and_all_comparisons_validate_pairing_across_methods(self):
        arrays = {}
        for i in cohort.FITS:
            for key in unseen.CASES:
                file = unseen.path(key, i)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"synthetic")
                v = np.zeros((len(unseen.TASKS), 2, cohort.LIVES, 4))
                v[..., (0, 1, 3)] = unseen.CASES.index(key) * 0.04
                arrays[key, i] = {"initial": np.array([i]), "values": v}
        with patch.object(unseen, "read", side_effect=lambda key, i: arrays[key, i]):
            self.assertEqual(len(unseen.validate()), len(cohort.FITS) * len(unseen.CASES))
            report = unseen.summary()
            self.assertAlmostEqual(report["tests"]["physics-direct"]["gain"], 0.04)
            self.assertEqual(report["tests"]["affine-mixed"]["positive"], len(cohort.FITS))
            self.assertEqual(report["records"]["idle"]["positive"], [0] * len(unseen.TASKS))
            self.assertAlmostEqual(report["records"]["random"]["totals_over_idle"][0], 8.0)
            self.assertEqual(unseen.results(report), unseen.results(json.loads(json.dumps(report))))
            self.assertIn("Manipulator · Bring ball", unseen.results(report))
            self.assertNotIn("passed", report["tests"]["changing-visible"])
            (unseen.ROOT / "unexpected.npz").write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "inventory"):
                unseen.validate()
            arrays["varied", 1251]["initial"][0] += 1
            with self.assertRaisesRegex(ValueError, "wires"):
                unseen.summary()

    def test_equal_domain_weights_and_native_totals(self):
        v = np.zeros((len(cohort.FITS), len(unseen.TASKS), 2, cohort.LIVES, 4))
        for domain in unseen.DOMAINS:
            a = v.copy()
            for j, (d, _) in enumerate(unseen.TASKS):
                if d == domain:
                    a[:, j, ..., (0, 1, 3)] = 1.0
            report = unseen.summarize(a)
            self.assertAlmostEqual(report["mean"], 0.25)
            self.assertEqual(report["domains"][domain], 1)
            for j, task in enumerate(unseen.TASKS):
                repeats = unseen.INTERFACES[task][2]
                self.assertEqual(report["native_totals"][j], (task[0] == domain) * 200 * repeats)
        with self.assertRaises(ValueError):
            unseen.summarize(v[:, :-1])
