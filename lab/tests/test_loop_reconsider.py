"""An extra call can affect the command, state, both or neither under the same clock."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import cohort, exercises, policy, reconsider, streaming
from lab.continual.loop.rhythm import Rhythm


def replay(net, body, seeds, delay, at, grant):
    """Run from birth, overriding just one request after its normal clock draw."""
    worlds = [motion_check.body(body, s) for s in seeds]
    stream = policy.Stream(net, len(worlds[0].observation), worlds[0].motors, seeds)
    rewards, calls = [], []
    feedback = np.zeros(len(seeds))
    for t in range(at + reconsider.HORIZON):
        x = np.stack([w.observation for w in worlds])
        pending = stream.u.copy()
        stream.receive(x, feedback, price=reconsider.PRICE)
        used = np.array([g.random() for g in stream.clock]) < stream.request()
        if t == at:
            used.fill(grant)
        first = stream.issue()
        early = streaming.move(worlds, pending if delay else first, 2)
        if used.any():
            stream.revise(np.flatnonzero(used))
        second = stream.issue()
        late = streaming.move(worlds, first if delay else second, 2)
        feedback = (early + late) / 2
        if t >= at:
            rewards.append(feedback)
            calls.append(used)
    return np.stack((np.sum(rewards, axis=0), np.sum(calls, axis=0), rewards[0]), axis=-1)


class PrivateCalls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = exercises.model("aq3072", cohort.FOLDER / "development")[0]

    def test_no_intermediate_reading_or_feedback(self):
        a, b = [Rhythm(self.net, 4, 2, [12, 13]) for _ in range(2)]
        x = np.arange(8).reshape(2, 4) / 5
        r = np.array([0.15, -0.6])
        first = a.start(x, r, requests=[True, False])
        np.testing.assert_array_equal(b.start(x, r, requests=[True, False]), first)
        with patch.object(policy.Stream, "update", side_effect=AssertionError("accessed packet")):
            sent = a.middle(x + 1, r + 0.2, evidence="repeat")
            other = b.middle(x - 1, r - 0.2, evidence="repeat")
        np.testing.assert_array_equal(sent, other)
        np.testing.assert_array_equal(a.agent.h, b.agent.h)
        np.testing.assert_array_equal(first[1], sent[1])
        np.testing.assert_array_equal(a.agent.calls, [2, 1])
        np.testing.assert_array_equal(a.elapsed, [1.0, 1.0])
        for driver, delta in ((a, 0.2), (b, -0.2)):
            full, next_r = driver.complete(r)
            np.testing.assert_allclose(full, r + delta / 2)
            np.testing.assert_array_equal(full, next_r)

    def test_factorial_control_reconstructs_both_limits(self):
        seeds = list(range(15, 21))
        for d in (0, 40):
            values, budget = reconsider.compare(self.net, "rover", seeds, d, length=18)
            reconsider.validate(values, budget, windows=18)
            actual = dict(zip(reconsider.METHODS, values, strict=True))
            self.assertTrue(np.all(actual["state"][:, 7] == 0))
            self.assertGreater(actual["command"][:, 7].mean(), 0)
            for k, rate in (("none", 1), ("all", 2)):
                target, _ = streaming.rollout(
                    self.net, "rover", seeds, d, schedule=np.full_like(budget, rate), length=18, evidence="repeat"
                )
                np.testing.assert_array_equal(actual[k], target)
            for mode in ("fresh", "stale"):
                target, used = streaming.rollout(self.net, "rover", seeds, d, schedule=budget, length=18, evidence=mode)
                np.testing.assert_array_equal(used, budget)
                np.testing.assert_array_equal(actual[mode], target)
            self.assertTrue(np.any(actual["stale"][:, 0] != actual["requested"][:, 0]))
            self.assertGreater(abs(actual["state"][:, 0] - actual["none"][:, 0]).max(), 0)
            actual["neither"][0, 0] += 1e-4
            with self.assertRaisesRegex(ValueError, "both consequences"):
                reconsider.validate(values, budget, windows=18)

    def test_interventions_require_no_new_evidence(self):
        for evidence in ("erased", "fresh", "stale"):
            with self.assertRaisesRegex(ValueError, "private updates"):
                streaming.rollout(self.net, "tracker", [12], 0, length=1, evidence=evidence, keep="state")
        with self.assertRaisesRegex(ValueError, "private updates"):
            streaming.rollout(self.net, "tracker", [12], 0, length=1, evidence="repeat", keep="unknown")

    def test_schedule_and_all_exchange_tapes_keep_individual_totals(self):
        seeds = list(reconsider.SEEDS)
        budget = np.random.default_rng(1285).integers(1, 3, (17, len(seeds)))
        plans = reconsider.plans(budget, seeds, "arm", 0)
        self.assertEqual(list(plans), list(reconsider.METHODS[1:]))
        self.assertEqual(len(plans["exchange"]), 3)
        for k, runs in plans.items():
            for calls in runs:
                if k not in ("all", "none"):
                    np.testing.assert_array_equal(calls.sum(0), budget.sum(0))
                if k == "exchange":
                    np.testing.assert_array_equal(calls.sum(1), budget.sum(1))
                    self.assertGreater((calls != budget).mean(), 0.2)

    def test_held_histories_match_private_calls_and_direct_replay(self):
        seeds = (300100, 300101, 300102)
        checks = (0, 3, 7)
        w = exercises.model("w3072", cohort.FOLDER / "development")[0]
        for net, body in ((w, "cartpole"), (self.net, "rover")):
            for delay in (0, 40):
                _, calls = streaming.rollout(net, body, seeds, delay, length=11, evidence="repeat")
                with patch.object(policy.Stream, "update", side_effect=AssertionError("accessed packet")):
                    p = reconsider.held_history(net, body, seeds, delay, calls, checks=checks)
                np.testing.assert_array_equal(p[..., 1], calls[list(checks)].T - 1)
                for j, at in enumerate(checks):
                    grant, deny = (replay(net, body, seeds, delay, at, use) for use in (True, False))
                    np.testing.assert_allclose(p[:, j][:, [2, 3, 5]], grant - deny, atol=1e-14, rtol=0)
                np.testing.assert_array_equal(p[..., 4], p[..., 2] - 0.005 * p[..., 3])
                if delay:
                    np.testing.assert_array_equal(p[..., 5], 0)
                    p[0, 0, 5] = 1e-18
                    with self.assertRaisesRegex(ValueError, "current cycle"):
                        reconsider.validate_probes(p, calls, delay, checks=checks)
                    p[0, 0, 5] = 0
                calls[3, 1] = 3 - calls[3, 1]
                with self.assertRaisesRegex(ValueError, "actual request schedule"):
                    reconsider.validate_probes(p, calls, delay, checks=checks)

    def test_sampling_slope_leaves_fixed_actions_and_recurrence_intact(self):
        before = [a.copy() for a in self.net.arrays]
        sharp = reconsider.sharpen(self.net)
        for old, current in zip(before, self.net.arrays, strict=True):
            np.testing.assert_array_equal(old, current)
        seeds = (27, 28, 29)
        a, b = [Rhythm(net, 4, 2, seeds) for net in (self.net, sharp)]
        for step in range(5):
            x = np.arange(12).reshape(3, 4) / 5 + step / 10
            r = np.array([0.1, -0.5, 0.75])
            requests = np.array([True, False, step % 2 == 0])
            commands = [driver.start(x, r, requests=requests) for driver in (a, b)]
            np.testing.assert_array_equal(*commands)
            np.testing.assert_array_equal(np.delete(a.agent.out, 4, -1), np.delete(b.agent.out, 4, -1))
            logit = a.agent.out[..., 4].mean((1, 2))
            np.testing.assert_allclose(b.probability, policy.sigmoid(5 * logit), atol=1e-6, rtol=0)
            np.testing.assert_array_equal(a.middle(None, r, evidence="repeat"), b.middle(None, r, evidence="repeat"))
            np.testing.assert_array_equal(a.agent.h, b.agent.h)

    def test_ranking_only_compares_starts_at_identical_body_lag_and_time(self):
        # Higher base rates between strata would give the wrong direction if pooled.
        rows = np.zeros((2, 2, 2, 3, len(reconsider.PROBE_FIELDS)))
        centers = np.arange(12).reshape(2, 2, 3) * 0.07 + 0.03
        rows[:, :, 0, :, 0] = centers - 0.01
        rows[:, :, 1, :, 0] = centers + 0.01
        rows[:, :, 0, :, 4] = centers + 0.02
        rows[:, :, 1, :, 4] = centers - 0.02
        summary = reconsider.opportunity_summary("w", rows)
        self.assertAlmostEqual(summary["high"] - summary["low"], -0.04)
        self.assertEqual(summary["pairs"], 12)
        self.assertEqual(summary["accuracy"], 0)
        self.assertEqual(summary["weighted"], 0)
        rows[..., 0] = 0.5
        tied = reconsider.opportunity_summary("w", rows)
        self.assertEqual(tied["high"], tied["low"])
        self.assertEqual(tied["accuracy"], 0.5)
        self.assertEqual(tied["weighted"], 0.5)

    def test_perfect_null_estimate_still_requests_and_bs_uses_its_training_fee(self):
        rows = np.zeros((2, 3, len(reconsider.PROBE_FIELDS)))
        rows[..., 3] = 1
        rows[..., 4] = -reconsider.COST
        rows[..., 6] = -reconsider.COST / reconsider.GAIN_UNIT
        rows[..., 0] = policy.sigmoid(rows[..., 6])
        aq = reconsider.opportunity_summary("aq", rows)
        self.assertAlmostEqual(aq["probability"], 0.450166, places=6)
        self.assertEqual(aq["predicted"], aq["net"])
        self.assertEqual(aq["mae"], 0)
        self.assertIsNone(aq["accuracy"])
        bs = reconsider.opportunity_summary("bs", rows)
        self.assertEqual(bs["target"], 0)
        self.assertEqual(bs["net"], aq["net"])
        self.assertAlmostEqual(bs["bias"], -0.005)
        for key in ("w", "bt"):
            result = reconsider.opportunity_summary(key, rows)
            for field in ("predicted", "target", "bias", "mae"):
                self.assertIsNone(result[field])

    def test_separate_diagnostics_validate_the_archived_design_and_fixed_limits(self):
        data = reconsider.design()
        lead = tuple(len(data[k]) for k in ("models", "bodies", "delays"))
        lives = len(data["seeds"])
        values = np.zeros((*lead, len(data["methods"]), lives, len(data["fields"])))
        values[..., 5] = 1
        values[..., reconsider.METHODS.index("all"), :, 5] = 2
        budget = np.ones((*lead, reconsider.WINDOWS, lives), dtype=np.uint8)
        probes = np.zeros((*lead, lives, len(data["checks"]), len(data["probe_fields"])))
        probes[..., 0] = 0.5
        probes[..., 3] = 1
        probes[..., 4] = -reconsider.COST
        data.update(values=values, budget=budget, probes=probes, sharp_values=values[0].copy(), sharp_budget=budget[0])
        with patch.object(reconsider, "metadata", return_value=reconsider.design()):
            primary = reconsider.summarize(data, None)
        result = reconsider.diagnostics(data)
        self.assertEqual(tuple(primary), ("w", "bt", "bl", "aq", "br", "bq", "bs"))
        self.assertEqual(primary["bq"], result["sharp"])
        self.assertEqual(result["scale"], 5)
        self.assertEqual(result["probes"]["aq"]["overall"]["n"], 4928)
        self.assertEqual(result["probes"]["aq"]["lags"][1]["n"], 2464)
        json.dumps(result, allow_nan=False)
        for field, bad in (("scale", 4), ("sharp_model", "aq3072"), ("horizon", 1)):
            with self.assertRaisesRegex(ValueError, "Different private"):
                reconsider.diagnostics({**data, field: bad})
        for field, bad, message in ((4, 0, "fees"), (6, 1, "logit"), (5, 1e-15, "current cycle")):
            edited = probes.copy()
            edited[0, 0, 1, 0, 0, field] = bad
            with self.assertRaisesRegex(ValueError, message):
                reconsider.diagnostics({**data, "probes": edited})
        data["sharp_values"][0, 0, reconsider.METHODS.index("all"), 0, 0] = 0.01
        with self.assertRaisesRegex(ValueError, "fixed schedule"):
            reconsider.diagnostics(data)
