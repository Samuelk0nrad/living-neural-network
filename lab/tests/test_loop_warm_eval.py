"""Off-study controls for the shared-history warm-up evaluator."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    archive,
    cohort,
    confidence,
    followthrough,
    retention,
    streaming,
)
from lab.continual.loop import warm_eval as w
from lab.tests.test_loop_trials import weights


def records():
    rows = {k: np.zeros(shape, np.float32 if k == "forecast" else np.float64) for k, shape in w.shapes().items()}
    for k in ("online", *w.CALLS):
        rows[k][..., 5] = 1 if k == "once" else 2
    return rows


class WarmMeasurements(TestCase):
    def test_assignment_and_different_prediction_ages(self):
        self.assertEqual(len(w.READERS), 19)
        self.assertEqual([x for i in w.FITS for x in w.starts(i)], list(range(1140000, 1140096)))
        self.assertEqual([w.cable_seed(i) for i in w.FITS], list(range(1150000, 1162000, 1000)))
        self.assertEqual(archive.BODIES[:7], streaming.MAIN)
        for i in (1239, 1252):
            with self.assertRaises(ValueError):
                w.trial(i)
        raw = np.zeros((12, 3, 5, len(retention.PRED_FIELDS)))
        raw[..., 0] = np.array([4, 2, 1])[None, :, None]
        raw[..., 3] = 3 * raw[..., 0]
        record = w.prediction(raw)
        self.assertAlmostEqual(record["motion"], 58 / 48)
        self.assertAlmostEqual(record["miss"], 174 / 48)
        self.assertEqual(record["ages"]["2-8"]["miss"], 6)
        self.assertEqual(record["ages"]["9-48"]["motion_blocks"], [1] * 12)

    def test_motor_only_updates_cannot_change_forced_forecasts(self):
        net = weights()
        read = net.read.copy()
        read[0] += 0.3
        motor = replace(net, read=read)
        nets = {key: motor if key == ("freeze", "warm") else net for key in w.READERS}
        seeds = [9081234, 9081235]
        with (
            patch.object(w, "_models", return_value=nets),
            patch.object(w, "starts", return_value=seeds),
            patch.object(w, "cable_seed", return_value=9081256),
            patch.object(retention, "N", 4),
            patch.object(confidence, "CHECKS", (0, 2)),
            patch.object(followthrough, "WINDOWS", 4),
        ):
            i = w.FITS[0]
            a = w._motion((i, w.READERS[0]))
            b = w._motion((i, ("freeze", "warm")))
            np.testing.assert_array_equal(a, b)
            for d in archive.DELAYS:
                reward, failures, _, trace, common = w._audit((i, "polar", d))
                np.testing.assert_array_equal(common[0], common[w.READERS.index(("freeze", "warm"))])
                if d:
                    self.assertTrue(np.all(trace[..., 0] == trace[..., :1, 0]))
                visit = net, seeds, "polar", d
                online = w._twice(visit)
                np.testing.assert_allclose(online[:, 0], reward, atol=2e-12, rtol=0)
                np.testing.assert_array_equal(online[:, 3], failures)
                state = w._twice(visit, state_only=True)
                self.assertTrue((state[:, 5] == 2).all())
                self.assertTrue((state[:, 7] == 0).all())
                once, private, fresh = followthrough.visit(visit)
                self.assertTrue((once[:, 5] == 1).all())
                self.assertTrue((private[:, 7] > 0).all())
                self.assertFalse(np.array_equal(once[:, 0], state[:, 0]))
                np.testing.assert_array_equal(online, fresh)

    def test_ranking_highest_forecast_and_best_realized_gain_use_the_declared_horizon(
        self,
    ):
        # Two fits, one body, two lags, two starts, one question, seven commands.
        commands = np.broadcast_to(np.arange(7) / 8, (2, 1, 2, 2, 1, 7))
        belief = np.zeros((*commands.shape[:-1], 4))
        trace = np.repeat(-commands[..., None], 4, axis=-1)
        trace[:, :, 0, ..., 0] = commands[:, :, 0]
        trace[:, :, 1, ..., 0] = 0
        scores = w.interventions(belief, commands, trace)
        early = scores["0"]["40"]
        self.assertEqual(early["choice"]["gain"], 0.75)
        self.assertEqual(early["choice"]["possible"], 0.75)
        self.assertEqual(early["weighted_by_fit"], [1, 1])
        later = scores["0"]["160"]
        self.assertEqual(later["choice"]["gain"], -0.375)
        self.assertEqual(later["choice"]["possible"], 0)
        self.assertEqual(later["alternatives"]["weighted"], 0)
        self.assertIsNone(scores["40"]["40"]["ordering"]["weighted"])
        self.assertEqual(scores["40"]["160"]["choice"]["gain"], -0.5625)
        tied = w.interventions(belief, commands * 0, trace)["0"]["40"]
        self.assertAlmostEqual(tied["choice"]["gain"], 0.375)
        self.assertEqual(tied["ordering"]["weighted"], 0.5)

    def test_checkpoints_clocks_and_shared_outcomes_are_checked(self):
        i = w.FITS[0]
        with patch.object(archive, "digest", side_effect=str):
            meta = w.metadata(i)
        data = {**meta, **records()}
        w.check(data, meta)
        for k, bad in (
            ("sources", meta["sources"][::-1]),
            ("starts", w.starts(i + 1)),
            ("cases", w.CASES[::-1]),
        ):
            with self.assertRaises(ValueError):
                w.check({**data, k: bad}, meta)
        for bad in (data["trace"][:-1], data["trace"].astype(np.float32)):
            with self.assertRaises(ValueError):
                w.check({**data, "trace": bad}, meta)
        for k, position, value in (
            ("online", (0, 0, 0, 0, 5), 1),
            ("warm", (w.CASES.index("freeze"), 1, 0, 0, 0), 0.01),
            ("goals", (0, 0, 0, 0, 3), 0.5),
            ("state", (0, 0, 1, 0, 7), 0.01),
            ("private", (1, 0, 0, 0, 6), 2),
            ("trace", (1, 1, 0, 0, 1, 0), 0.1),
            ("belief", (0, 0, 0, 1, 0), np.nan),
            ("motion", (1, 1, 0, 6), 0.1),
            ("forecast", (0, 0, 0, 0, 0, 0), 0.01),
        ):
            changed = data[k].copy()
            changed[position] = value
            with self.subTest(field=k), self.assertRaises(ValueError):
                w.check({**data, k: changed}, meta)
        with self.assertRaises(ValueError):
            w.check({**data, "extra": 1}, meta)

    def test_trial_assembly_preserves_case_body_delay_axes_and_verifies_driver(self):
        sample = records()
        for k, v in sample.items():
            if k in ("online", "goals", *w.CALLS):
                v[..., 0] = np.arange(v[..., 0].size).reshape(v.shape[:-1]) / 2000

        def control(job):
            _, case, body, delay = job
            a, b, d = (
                w.CASES.index(case),
                archive.BODIES.index(body),
                archive.DELAYS.index(delay),
            )
            keys = ("warm", "goals", "online") + (w.CALLS if body in streaming.MAIN else ())
            return {k: sample[k][a, b, d] for k in keys}

        def audit(job):
            _, body, delay = job
            b, d = archive.BODIES.index(body), archive.DELAYS.index(delay)
            online = sample["online"][w.CASES.index("sequential"), b, d]
            return (
                online[:, 0],
                online[:, 3],
                sample["belief"][b, d],
                sample["trace"][b, d],
                sample["forecast"][:, b, d],
            )

        with (
            ThreadPoolExecutor(1) as pool,
            patch.object(w, "_control", side_effect=control),
            patch.object(
                w,
                "_motion",
                side_effect=lambda job: sample["motion"][w.READERS.index(job[1])],
            ),
            patch.object(w, "_audit", side_effect=audit) as probe,
        ):
            result = w._measure(pool, w.FITS[0])
            self.assertEqual(probe.call_count, 14)
            for k, expected in sample.items():
                np.testing.assert_array_equal(result[k], expected)
            probe.side_effect = lambda job: (np.ones(cohort.LIVES), *audit(job)[1:])
            with self.assertRaises(AssertionError):
                w._measure(pool, w.FITS[0])

    def test_resume_and_replay_verify_provenance_and_last_bit_without_writing(self):
        i, data = w.FITS[0], records()
        with (
            TemporaryDirectory() as folder,
            patch.object(cohort, "FOLDER", Path(folder)),
            patch.object(w, "TRIALS", Path(folder) / "trials"),
            patch.object(w, "FITS", (i,)),
            patch.object(w.warmup, "path", return_value=Path(folder) / "model"),
            patch.object(w, "_measure", return_value=data) as measure,
            patch.object(w, "ProcessPoolExecutor"),
            patch("builtins.print"),
        ):
            src = Path(folder) / "model"
            src.write_bytes(b"fixture")
            w.evaluate([i], 1, resume=False, replay=False)
            sha = archive.digest(w.trial(i))
            self.assertEqual(w.validate(), {f"trials/{i}.npz": sha})
            with self.assertRaises(FileExistsError):
                w.evaluate([i], 1, resume=False, replay=False)
            w.evaluate([i], 1, resume=True, replay=False)
            self.assertEqual(measure.call_count, 1)
            w.evaluate([i], 1, resume=False, replay=True)
            data["online"][0, 0, 0, 0, 0] = np.nextafter(0.0, 1.0)
            with self.assertRaises(AssertionError):
                w.evaluate([i], 1, resume=False, replay=True)
            self.assertEqual(archive.digest(w.trial(i)), sha)
            src.write_bytes(b"different checkpoint")
            with self.assertRaises(ValueError):
                w.evaluate([i], 1, resume=True, replay=False)
            archive.output(w.TRIALS / "unknown.npz", fields=2)
            with self.assertRaisesRegex(ValueError, "unexpected"):
                w.validate()
        for fits, jobs, resume, replay in (
            ([i, i], 1, False, False),
            ([i], 0, False, False),
            ([i], 1, True, True),
        ):
            with self.assertRaises(ValueError):
                w.evaluate(fits, jobs, resume=resume, replay=replay)

    def test_paired_fit_family_transfer_and_markdown(self):
        rows = {k: np.stack([v] * len(w.FITS)) for k, v in records().items()}
        freeze, rehearse = map(w.CASES.index, ("freeze", "rehearse"))
        rows["online"][:, freeze, :7, ..., 0] = 0.125
        rows["online"][:, freeze, 7:, ..., 0] = -0.5
        rows["online"][:9, rehearse, :7, ..., 0] = 0.25
        rows["online"][0, freeze, archive.BODIES.index("quad"), 1, 1, 3] = 3
        rows["state"][:, freeze, ..., 0] = 0.02
        rows["private"][:, freeze, ..., 0] = 0.04
        rows["goals"][:, freeze, ..., 0] = -0.25
        rows["motion"][:, w.READERS.index(("freeze", "goals")), ..., 0] = 0.125
        study = w.summarize(rows)
        self.assertEqual(set(study["tests"]), {"freeze-joint", "rehearse-joint_rehearse"})
        first, second = study["tests"].values()
        self.assertTrue(first["passed"])
        self.assertEqual(first["adjusted"], 2 / 4096)
        self.assertFalse(second["passed"])
        self.assertEqual(second["positive"], 9)
        self.assertEqual(study["records"]["freeze"]["delayed_failures"]["quad"], 3)
        self.assertEqual(study["records"]["freeze"]["transfer"], -0.5)
        self.assertEqual(study["differences"]["goals"]["freeze-joint"]["gain"], -0.25)
        change = study["forecast_changes"]["goals"]["motion"]["freeze-joint"]
        self.assertEqual(change["low"], 0.125)
        self.assertNotIn("p", change)
        self.assertEqual(study["differences"]["online_transfer"]["freeze-joint"]["gain"], -0.5)
        self.assertEqual(study["secondary"]["interaction"]["blocks"], [0.125] * 9 + [-0.125] * 3)
        self.assertNotIn("p", study["secondary"]["interaction"])
        calls = study["calls"]["freeze"]
        self.assertAlmostEqual(calls["memory"]["gain"], 0.02)
        self.assertAlmostEqual(calls["extra"]["gain"], 0.04)
        self.assertAlmostEqual(calls["information"]["gain"], 0.085)
        self.assertIsNone(study["interventions"]["physics"]["40"]["40"]["ordering"]["weighted"])
        text = w.results(study)
        self.assertEqual(text, w.results(json.loads(json.dumps(study, allow_nan=False, sort_keys=True))))
        self.assertIn("1 of 2 comparisons", text)
        self.assertIn("Warm-up + rehearsal", text)
        self.assertIn("ordering is undefined", text)
        self.assertNotIn("None", text)
