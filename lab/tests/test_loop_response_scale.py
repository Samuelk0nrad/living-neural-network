"""Reward conventions affect feedback only. Check both native clocks against reference drivers."""

from importlib.util import find_spec
from itertools import product
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import external, streaming
from lab.continual.loop import response_scale as study
from lab.tests.test_loop_allocation import net


class ResponseScale(TestCase):
    def test_origins_scales_and_domains(self):
        z = np.linspace(0, 1, 25)
        before = z.copy()
        for code, expected in zip(study.FEEDBACK, (z, z - 0.5, 2 * z - 1, np.zeros_like(z)), strict=True):
            for d, actual in (("project", 2 * z - 1), ("external", z)):
                np.testing.assert_allclose(study.signal(actual, d, code), expected, atol=1e-14)
        np.testing.assert_array_equal(before, z)
        for pair in (("project", "other"), ("unknown", "muted")):
            with self.assertRaises(ValueError):
                study.signal(z, *pair)
        draws = [s for d, i in product(study.TASKS, study.cohort.FITS) for s in study.seeds(i, d)]
        self.assertEqual(len(draws), len(set(draws)))

    def test_native_project_score_and_lag_while_changing_signal(self):
        w = net(936)
        starts, length = study.seeds(1240, "project"), 11
        for d in (0, 40):
            reference, _ = streaming.rollout(
                w, "cartpole", starts, d, schedule=np.full((length, len(starts)), 2), length=length
            )
            with patch.dict(study.CYCLES, project=length):
                visits = {u: study.visit(w, "project", "cartpole", starts, d, u) for u in study.FEEDBACK}
            raw, commands = visits["signed"]
            np.testing.assert_allclose(raw.mean(1), reference[:, 0], atol=1e-12, rtol=0)
            for u, (score, sent) in visits.items():
                self.assertEqual(score.shape, (len(starts), 2 * length))
                np.testing.assert_array_equal(sent[:, 0], commands[:, 0])
                n = 1 + int(bool(d))
                np.testing.assert_array_equal(score[:, :n], raw[:, :n])
                if u != "signed":
                    self.assertGreater(float(np.abs(sent[:, 1] - commands[:, 1]).max()), 1e-6)
        with self.assertRaises(ValueError):
            study.visit(w, "project", "cartpole", starts, 80, "signed")

    def test_receipt_rejects_mismatched_clocks_seeds_models_and_digests(self):
        key = "physics", 1240
        with patch.object(external, "source", return_value=(net(615), "x" * 64)):
            rows = study.identity(*key)
            for d, tasks in study.TASKS.items():
                lead = len(tasks), 2
                rows[d + "_scores"] = np.zeros((*lead, 4, study.LIVES))
                rows[d + "_first"] = np.full(lead, "a" * 64)
                rows[d + "_digest"] = np.full((*lead, 4), "b" * 64)
            study.check(*key, rows)
            mismatch = rows["external_scores"].copy()
            mismatch[0, 0, 0, 0] = 0.1
            with self.assertRaisesRegex(ValueError, "first positive reward"):
                study.check(*key, {**rows, "external_scores": mismatch})
            for field in ("feedback", "external_cycles", "project_seeds", "checkpoint", "version", "delays"):
                with self.assertRaises(ValueError):
                    study.check(*key, {**rows, field: np.zeros_like(np.asarray(rows[field]))})
            for field, value in (
                ("external_scores", -0.2),
                ("project_scores", np.nan),
                ("project_first", "c"),
                ("external_digest", "d"),
            ):
                new = np.array(rows[field])
                new.flat[0] = value
                with self.assertRaises(ValueError):
                    study.check(*key, {**rows, field: new})

    @skipUnless(find_spec("dm_control") is not None, "optional external simulator")
    def test_external_native_rewards_commands_and_delay(self):
        from dm_control import suite

        w, task, length = net(163), ("reacher", "easy"), 7
        starts = study.seeds(1243, "external")
        for d in (0, 40):
            with patch.dict(study.CYCLES, external=length):
                rewards, sent = study.visit(w, "external", task, starts, d, "positive")
            for j, s in enumerate(starts):
                env = suite.load(*task, task_kwargs={"random": s})
                try:
                    body = external.Body(env, s, d)
                    _, _, digest = external.drive(body, "physics", w, s, length)
                    self.assertEqual(digest, external.fingerprint(sent[j], rewards[j]))
                finally:
                    env.close()
