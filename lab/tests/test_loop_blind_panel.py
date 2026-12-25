"""Protocol tests with temporary files and unregistered toy-world starts only."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, blind, coverage, statistics
from lab.continual.loop import blind_panel as p
from lab.tests.test_loop_blind import weights


class Toy:
    def __init__(self, index, seed):
        self.motors = 1 + index
        self.observation = np.array([0.0, seed / 10000, 0.3] + [0.2] * index)
        self.crashes = self.active_ticks = self.calls = 0
        self.active_reward = 0.0

    def step(self, action, ticks):
        assert action.shape == (self.motors,) and ticks == 2
        self.calls += 1
        self.crashes += int(self.calls == 400)
        self.observation[0] = action[0]
        if 400 < self.calls <= 410:
            return -1.0
        r = 0.5 * float(action[0]) + 0.25
        self.active_ticks += ticks
        self.active_reward += ticks * r
        return r

    def expert(self, goal=True):
        return np.full(self.motors, 1.0 if goal else 0.0)


class SameProcess:
    map = staticmethod(map)


class Registration(TestCase):
    def test_registered_counts_and_all_frozen_references(self):
        self.assertEqual(len(p.CASES), 19)
        self.assertEqual(set(p.CASES), {*blind.CONTROLS, *blind.MENUS, *coverage.ALL, *coverage.FOLLOWUP})
        self.assertEqual(p.DELAYS, (0, 40))
        for b in p.BODIES:
            starts = [s for i in p.FITS for s in p.starts(i, b)]
            self.assertEqual(starts, list(range(1360000 + 10000 * b, 1360096 + 10000 * b)))
        for i in p.FITS:
            _, row = p._controller("rank", i)
            self.assertEqual(row["seed"], 1020 + i - 1240)
            self.assertEqual([len(row[k]) for k in ("sha256", "base_sha256", "head_sha256")], [64] * 3)
        _, row = p._controller("fit460", 1240)
        self.assertEqual(row["seed"], 460)
        np.testing.assert_array_equal(statistics.DRAWS, np.random.default_rng(12009).integers(12, size=(20000, 12)))

    def test_refuse_bundle_with_wrong_hash(self):
        with patch.object(p, "BUNDLE", Path(__file__)), self.assertRaisesRegex(ValueError, "implementation"):
            p._factory()

    def test_preset_settings_are_frozen_even_when_the_file_is_unchanged(self):
        preset, row = p._controller("fit460", 1240)
        for field in row["settings"]:
            with (
                self.subTest(field=field),
                patch.dict(p.MODELS, {"candidate": replace(preset, **{field: "changed"})}),
                self.assertRaisesRegex(ValueError, "Fit 460"),
            ):
                p._controller("fit460", 1240)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stack = stack

    def temporary(self):
        root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.net = weights()
        self.identity = "a" * 64

        def load(k, i):
            return (None, {"control": k}) if k in blind.CONTROLS else (self.net, {"seed": i, "sha256": self.identity})

        for name, value in {
            "FIRST": (100, 500),
            "CASES": (*blind.CONTROLS, "parent", "lag"),
            "ROOT": root,
            "SEAL": root / "panel.json",
            "BUNDLE": root / "dummy.py",
            "_factory": lambda: Toy,
            "_controller": load,
        }.items():
            self.stack.enter_context(patch.object(p, name, value))
        p.freeze()
        return p.verify()

    def test_manifest_binds_sources_starts_and_weights(self):
        seal = self.temporary()
        self.assertEqual(archive.digest(p.SEAL), seal)
        with self.assertRaises(FileExistsError):
            p.freeze()
        self.identity = "b" * 64
        with self.assertRaisesRegex(ValueError, "commitment"):
            p.verify()
        self.identity = "a" * 64
        with patch.object(p, "FIRST", (101, 501)), self.assertRaisesRegex(ValueError, "commitment"):
            p.verify()
        p.BUNDLE.write_text("test")
        with self.assertRaisesRegex(ValueError, "before receipt"):
            p.freeze()

    def test_each_start_has_the_same_number_of_sensors(self):
        self.temporary()

        def irregular(index, seed):
            body = Toy(index, seed)
            if seed == 104:
                body.observation = np.append(body.observation, 1)
            return body

        job = ("idle", 1240, 0, 40, {"control": "idle"}, (3, 1))
        with patch.object(p, "_factory", return_value=irregular), self.assertRaisesRegex(ValueError, "Port counts"):
            p._trial(job)

    def test_separate_demo_file_matches_original_body_and_is_excluded_from_original_tests(self):
        from lab.continual.loop import demo_blind as d

        seal = self.temporary()
        i = p.FITS[0]
        pool = SameProcess()
        p.collect(pool, i, seal, replay=False, resume=False)
        before = archive.digest(p.path(i))
        with (
            patch.object(d, "ROOT", p.ROOT / "demo"),
            patch.object(d.choice, "LOCK", p.SEAL),
            patch.object(d.choice, "selected_file", return_value=d.study.PARENT),
            patch.object(d.study, "model", return_value=self.net),
            patch.object(d.study, "path", return_value=p.SEAL),
        ):
            identity = d._identity()
            for replay in (False, True):
                d.collect(pool, i, identity, replay=replay, resume=False)
            self.assertEqual(before, archive.digest(p.path(i)))
            original = p.read(i, seal)
            extra = d.read(i, identity)
            self.assertEqual(extra["values"].shape, (1, 2, 2, 8, 6))
            np.testing.assert_array_equal(extra["values"][0], original["values"][p.CASES.index("parent")])
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                d.read(i, identity | {"checkpoint": "1" * 64})
            extra["initial"][:] = "0" * 64
            with self.assertRaisesRegex(ValueError, "different bodies"):
                d.check(i, identity, extra, original)
            with self.assertRaisesRegex(ValueError, "fixed demonstration"):
                d.collect(pool, i, identity | {"case": "persistent"}, replay=True, resume=False)

    def test_toy_panel_counters_hashes_and_replay(self):
        seal = self.temporary()
        i = p.FITS[0]

        def run(replay=False, resume=False):
            p.collect(SameProcess(), i, seal, replay=replay, resume=resume)

        run()
        saved = archive.digest(p.path(i))
        run(replay=True)
        run(resume=True)
        self.assertEqual(archive.digest(p.path(i)), saved)
        with self.assertRaises(FileExistsError):
            run()
        with self.assertRaises(ValueError):
            run(replay=True, resume=True)
        data = p.read(i, seal)
        np.testing.assert_array_equal(data["sizes"], [[3, 1], [4, 2]])
        self.assertEqual(data["values"].shape, (6, 2, 2, 8, 6))
        for k, r in (("expert", 0.75), ("idle", 0.25), ("safe", 0.25)):
            rows = data["values"][p.CASES.index(k), :, 0]
            np.testing.assert_allclose(rows[..., 0], 0.98 * r - 0.02)
            np.testing.assert_allclose(rows[..., 1], 0.96 * r - 0.04)
            np.testing.assert_array_equal(rows[..., 2], 1)
            np.testing.assert_array_equal(rows[..., 4], 980)
            np.testing.assert_allclose(rows[..., 5], 980 * r)
        for k, index, value in (
            ("panel", (), "0" * 64),
            ("starts", (0, 0), 57),
            ("values", (0, 0, 0, 0, 0), np.nan),
            ("values", (0, 0, 0, 0, 2), 1.5),
            ("values", (0, 0, 0, 0, 4), 1001),
            ("values", (0, 0, 0, 0, 5), 500),
            ("initial", (1, 0, 0, 0), "0" * 64),
            ("actions", (1, 0, 1, 1), "0" * 64),
            ("actions", (2, 1, 0, 2), "bad"),
        ):
            with self.subTest(field=k, index=index):
                bad = dict(data)
                bad[k] = bad[k].copy()
                bad[k][index] = value
                with self.assertRaises(ValueError):
                    p.check(i, seal, bad)
        data["actions"][-1, 0, 0, 0] = "e" * 64
        archive.output(p.path(i), **data)
        with self.assertRaisesRegex(AssertionError, "Different hidden replay"):
            run(replay=True)


class Analysis(TestCase):
    def test_selects_lag_and_never_uses_an_alternative_candidate(self):
        from lab.continual.loop import blind_results as r

        values = np.zeros((12, len(p.CASES), 2, 2, 8, 6), np.float64)
        values[..., 4] = 1000
        values[:, p.CASES.index("focus"), ..., 0] = 0.9
        lag = values[:, p.CASES.index("lag")]
        lag[..., 0] = 0.2
        lag[:, 1, 0, :, 0] = -0.5
        a = r.summarize(values)
        self.assertFalse(a["passed"])
        self.assertEqual(len(a["tests"]), 4)
        self.assertAlmostEqual(a["tests"]["1-idle"]["gain"], -0.15)
        self.assertTrue(a["tests"]["0-parent"]["passed"])
        lag[:, 1, 1, :, 0] = 0.7
        b = r.summarize(values)
        self.assertTrue(b["passed"])
        self.assertAlmostEqual(b["tests"]["1-parent"]["gain"], 0.1)
        self.assertIn("passed all four", r.results(b | {"panel": "test", "source": "test"}))
        with self.assertRaises(ValueError):
            r.summarize(values[:-1])

    def test_rates_are_pooled_over_exposure(self):
        from lab.continual.loop import blind_results as r

        stats = r.aggregate(np.array([[0, 0, 1, 0, 500, 0], [1, 1, 0, 0, 1000, 1000]], dtype=float))
        self.assertEqual(stats["events_per_minute"], 2)
        self.assertEqual(stats["active_reward"], 2 / 3)
        self.assertEqual(stats["clear"], 1)
        self.assertEqual(stats["seconds"], 30)
