"""Verify scoring, recorded histories and private interventions at several horizons."""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import time_credit as t


class Horizons(TestCase):
    def test_correct_short_forecast_can_hide_later_harm(self):
        truth = np.zeros((7, 32))
        truth[1] = -0.5
        truth[1, :4] = truth[2] = 0.5
        truth[3] = 0.49
        prediction = np.array([0, 0.7, 0.7, 0.49, 0, 0, 0])
        row = t.block(prediction, truth)
        early = row["horizons"]["4"]
        late = row["horizons"]["32"]
        self.assertEqual(early["forecast"]["regret"], 0)
        self.assertEqual(early["forecast"]["gain"], 0.5)
        self.assertAlmostEqual(row["forecast"]["mae"], 0.4 / 6)
        self.assertAlmostEqual(row["forecast"]["optimism"], 0.2)
        self.assertEqual(late["forecast"], late["best4"])
        self.assertEqual(late["best4"]["gain"], 0.0625)
        self.assertEqual(late["best4"]["harm"], 0.1875)
        self.assertEqual(late["best4"]["upside"], 0.25)
        self.assertEqual(late["best4"]["regret"], 0.4375)
        self.assertEqual(late["best4"]["worse"], 0.5)
        self.assertEqual(late["best4"]["best"], 0.5)
        self.assertEqual(late["best4"]["near"], 0.5)
        self.assertAlmostEqual(late["uniform"]["near"], 2 / 7)
        self.assertAlmostEqual(late["challenger"]["best"], 1 / 6)
        self.assertAlmostEqual(late["challenger"]["near"], 2 / 6)
        self.assertAlmostEqual(early["uniform"]["near"], 3 / 7)
        self.assertEqual(late["best32"]["gain"], 0.5)

    def test_sign_of_forecast_cost_can_reverse_and_horizon_split_is_exact(self):
        trace = np.zeros((7, 32))
        trace[1] = -1
        trace[1, :4] = 1
        trace[2] = 0.25
        row = t.block(np.eye(7)[2], trace)
        self.assertEqual(row["forecast_cost"]["4"], 0.75)
        self.assertEqual(row["forecast_cost"]["32"], -1)
        for horizon, scores in row["horizons"].items():
            missed = scores["forecast"]["regret"]
            self.assertAlmostEqual(missed, scores["best4"]["regret"] + row["forecast_cost"][horizon])
            self.assertEqual(scores["best" + horizon]["regret"], 0)
            self.assertEqual(scores["sent"]["gain"], 0)
            for record in scores.values():
                self.assertAlmostEqual(record["upside"] - record["harm"], record["gain"])
        # A question with no consequences contains no losses or tie-breaking information.
        flat = t.block(np.arange(7), np.ones((7, 32)))
        for scores in flat["horizons"].values():
            for record in scores.values():
                self.assertEqual(record["regret"], 0)
                self.assertAlmostEqual(record["near"], 1)
                self.assertAlmostEqual(record["best"], 1)

    def test_axes_and_resampling_preserve_run_means(self):
        rng = np.random.default_rng(128)
        obs = rng.normal(size=(12, 4, 3, 7))
        actual = rng.random(size=(*obs.shape, 32))
        rows = [t.block(x, y) for x, y in zip(obs, actual, strict=True)]
        s = t.summarize(rows)
        self.assertEqual(s["questions_per_fit"], 12)
        real = actual.mean(-1)
        selected = np.take_along_axis(real, obs.argmax(-1, keepdims=True), axis=-1)[..., 0]
        expected = (selected - real[..., 0]).mean((1, 2))
        np.testing.assert_allclose(s["horizons"]["32"]["forecast"]["gain"]["blocks"], expected)
        np.testing.assert_allclose(
            s["horizons"]["32"]["forecast"]["gain"]["low"], np.quantile(expected[t.statistics.DRAWS].mean(1), 0.025)
        )
        self.assertIn("1,280 ms", t.results(s))
        self.assertIn("Horizon cost", t.comparison_tables(s))
        json.dumps(s, allow_nan=False)
        for bad in (rows[:-1], [*rows[1:], t.block(obs[0, 0], actual[0, 0])]):
            with self.assertRaises(ValueError):
                t.summarize(bad)
        for x, y in ((obs, actual[..., :31]), (obs[:0], actual[:0]), (obs * np.nan, actual), (obs[0], actual)):
            with self.assertRaises(ValueError):
                t.block(x, y)


class Records(TestCase):
    def test_seeds_and_source_constraints(self):
        seeds = np.asarray([t.seeds(i) for i in t.cohort.FITS])
        np.testing.assert_array_equal(seeds.ravel(), np.arange(946400, 946448))
        self.assertEqual(t.MOMENTS, (0, 16, 32))
        self.assertEqual(t.LAYOUTS, ((4, 2), (6, 3), (5, 1), (8, 2)))
        self.assertEqual((t.CFG.batch, t.CFG.steps, t.CFG.fast, t.CFG.variety), (48, 64, 1, 4))
        with self.assertRaises(ValueError):
            t.trial(1239)
        with self.assertRaises(ValueError):
            t.source(1252)

    def test_archive_rejects_modified_metadata_padding_and_end_of_continuation(self):
        meta = {"fit": 1240}
        data = {
            **meta,
            "actual": np.zeros((4, 48, 64)),
            "sent": np.zeros((4, 48, 64, 3)),
            "commands": np.zeros((4, 48, 3, 7, 3)),
            "forecast": np.zeros((4, 48, 3, 7)),
            "trace": np.zeros((4, 48, 3, 7, 32)),
        }
        t.check(data, meta)
        for key, index, value in (
            ("commands", (0, 0, 0, 1, 2), 0.1),
            ("sent", (1, 0, 16, 1), 0.1),
            ("actual", (0, 0, 63), 0.4),
            ("trace", (1, 0, 2, 0, 31), 0.7),
            ("trace", (0, 0, 1, 2, 1), 1.1),
            ("forecast", (0, 0, 0, 0), np.nan),
        ):
            data[key][index] = value
            with self.assertRaises(ValueError):
                t.check(data, meta)
            data[key][index] = 0
        for extra in ({"fit": 1241}, {"other": 1}, {"actual": data["actual"].astype(np.float32)}):
            with self.assertRaises(ValueError):
                t.check({**data, **extra}, meta)

    def test_resume_and_replay_verify_the_actual_measurements(self):
        class FakePool:
            calls = 0

            def map(self, func, jobs):
                self.calls += 1
                self.jobs = jobs
                return [
                    {
                        "sent": np.zeros((2, 64, 3)),
                        "actual": np.zeros((2, 64)),
                        "trace": np.zeros((2, 3, 7, 32)),
                        "commands": np.zeros((2, 3, 7, 3)),
                        "forecast": np.zeros((2, 3, 7)),
                    }
                    for _ in jobs
                ]

        pool = FakePool()
        with (
            TemporaryDirectory() as tmp,
            patch.object(t, "ROOT", Path(tmp)),
            patch.object(t, "source", return_value=Path(__file__)),
            patch.object(t, "CFG", replace(t.CFG, batch=2)),
        ):
            t.collect(pool, 1240, False, False)
            self.assertEqual([x[-1] for x in pool.jobs], list(t.seeds(1240)))
            t.collect(pool, 1240, True, False)
            self.assertEqual(pool.calls, 1)
            with self.assertRaises(FileExistsError):
                t.collect(pool, 1240, False, False)
            with self.assertRaises(ValueError):
                t.validate()
            t.collect(pool, 1240, False, True)
            data = t.read(1240)
            data["trace"][0, 0, 0, 2, 31] = 0.5
            t.archive.output(t.trial(1240), **data)
            with self.assertRaises(AssertionError):
                t.collect(pool, 1240, False, True)


@skipUnless(find_spec("torch"), "Training interpreter required")
class GeneratedWorlds(TestCase):
    def test_matches_short_forks_and_rejects_last_motor_change(self):
        import torch

        from lab.continual.loop import effect_learning, interference
        from lab.continual.loop.cell import Loop

        cfg = replace(t.CFG, batch=3)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            old = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                torch.random.default_generator.manual_seed(899111)
                net = Loop(8, change=40, attention=True)
                env, price, _ = interference.draw(cfg, (4, 2), 899112)
                data = t.experiment(net, "single", env, price)
                self.assertEqual(data["trace"].shape, (3, 3, 7, 32))
                starts, _, sent, _ = t._trajectory(net, env, price)
                for j, (time, world, h, x, r, _) in enumerate(starts):
                    commands = torch.from_numpy(data["commands"][:, j, :, :2]).transpose(0, 1)
                    torch.testing.assert_close(commands[0], sent[:, time], rtol=0, atol=0)
                    short, _ = effect_learning.continuations(net, env, world, time, h, x, r, price, commands)
                    np.testing.assert_allclose(
                        short[..., 0].permute(2, 0, 1).numpy(), data["trace"][:, j, :, :4], atol=1e-12, rtol=0
                    )

                follow = t._follow

                def broken(*args):
                    commands, scores, state = follow(*args)
                    commands[:, -1] += 0.01
                    return commands, scores, state

                with patch.object(t, "_follow", broken), self.assertRaises(AssertionError):
                    t.experiment(net, "single", env, price)
            finally:
                torch.set_default_dtype(old)
