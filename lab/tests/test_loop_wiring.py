"""Causal memory tests on opposite motor wirings using identical auxiliary inputs."""

import json
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import effects, policy, wiring
from lab.tests.test_loop_ablation import weights


def independent(net, name, seed, sign, lag):
    """Scalar 40 ms simulation, without the paired driver or its branch helper."""
    world = motion_check.body(name, seed)
    m = world.motors
    agent = policy.Stream(net, len(world.observation), m, [seed])
    tape = np.random.default_rng([seed, 120477]).uniform(-1, 1, (13, m)).astype(np.float32)
    pending = np.zeros(m, np.float32)
    r = 0.0
    zero = pending.copy()
    for t in range(14):
        agent.receive(
            world.observation[None], [r], elapsed=0.5 if t else 1, price=0.25, noise=agent.noise if t % 2 else None
        )
        u = sign * tape[t] if t < 12 else zero
        agent.issue(u[None])
        r = world.step(sign * (pending if lag else u), ticks=2)
        pending = u
    matched = agent.receive(world.observation[None], [r], elapsed=0.5, price=0.25)[0]
    query = tape[-1]
    forecast = [agent.forecast(v[None])[1][0] - agent.r[0] for v in (query, -query)]

    def trace(first, fresh):
        w, a = deepcopy((world, agent))
        u, pending = first, zero
        values = []
        for i in range(4):
            if i:
                u = (
                    a.receive(
                        w.observation[None], [values[-1]], elapsed=0.5, price=0.25, noise=a.noise if i % 2 else None
                    )[0]
                    if fresh
                    else zero
                )
            a.issue(u[None])
            values.append(w.step(sign * (pending if lag else u), ticks=2))
            pending = u
        return values

    return matched, forecast, query, trace


class PairedWiring(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bodies = ("cartpole", "rover")
        cls.seeds = (8146910, 8146911)
        cls.readers = {"w": weights(), "interacting": replace(weights(17), query="joint")}
        cls.data = wiring.collect(cls.readers, cls.seeds, bodies=cls.bodies)
        cls.report = wiring.summary(cls.data, cls.seeds, bodies=cls.bodies)

    def test_silent_controls_cannot_distinguish_signs_and_motor_queue_must_clear(self):
        json.dumps(self.report, allow_nan=False)
        for reader in self.report.values():
            for lag, table in reader.items():
                for condition in ("initial", "silent"):
                    row = table[condition]
                    self.assertEqual(row["memory_gap"], 0)
                    self.assertEqual(row["command_gap"], 0)
                    self.assertEqual(row["coast"]["gain"], 0)
                    self.assertEqual(row["closed"]["gain"], 0)
                    self.assertEqual(row["coast"]["predicted_flips"], 0)
                    self.assertAlmostEqual(row["coast"]["order"]["weighted"], 0.5)
                    self.assertAlmostEqual(row["coast"]["alignment"], 0.5)
                self.assertGreater(table["probed"]["memory_gap"], 0)
                self.assertGreater(table["probed"]["command_gap"], 0)
                if lag == "40":
                    for row in table.values():
                        self.assertEqual(row["first"]["gain"], 0)
                        self.assertIsNone(row["first"]["order"]["accuracy"])
                        self.assertIsNone(row["first"]["both"])

    def test_independent_scalar_walk_reproduces_the_initial_decision_and_all_four_forks(self):
        for j, net in enumerate(self.readers.values()):
            for d, lag in enumerate((0, 40)):
                pair = [independent(net, "rover", self.seeds[0], sign, lag) for sign in (1, -1)]
                for s, (command, prediction, query, run) in enumerate(pair):
                    key = (j, 1, d, 0, 2, s)
                    np.testing.assert_array_equal(self.data["command"][key], command)
                    np.testing.assert_array_equal(self.data["forecast"][key], prediction)
                    choices = [query, -query, command, pair[1 - s][0]]
                    for field in ("coast", "closed"):
                        actual = [run(u, field == "closed") for u in choices]
                        np.testing.assert_array_equal(self.data[field][key], actual)

    def test_all_forecasts_precede_outcome_measurements_and_rejected_results_stay_private(self):
        events = []
        forecast, follow, coast = policy.Stream.forecast, effects.follow, wiring._coast

        def ask(*args):
            events.append("ask")
            return forecast(*args)

        def measure(*args):
            events.append("coast")
            return coast(*args)

        def disturb(*args):
            events.append("closed")
            result = follow(*args)
            # Only modify one measured reward after any possible lag.
            if events.count("closed") % 4 == 1:
                result[:, -1] *= -1
            return result

        with (
            patch.object(policy.Stream, "forecast", ask),
            patch.object(effects, "follow", disturb),
            patch.object(wiring, "_coast", measure),
        ):
            altered = wiring.collect(self.readers, self.seeds, bodies=self.bodies)
        trial = ["ask"] * 4 + ["coast"] * 2 + (["coast"] * 2 + ["closed"] * 4) * 2
        self.assertEqual(events, trial * 2 * 2 * 3)
        self.assertFalse(np.array_equal(altered["closed"], self.data["closed"]))
        for field in self.data.keys() - {"closed"}:
            np.testing.assert_array_equal(altered[field], self.data[field])

    def test_order_and_actors_can_disagree_and_true_reversals_require_two_correct_signs(self):
        # Body, two starts, both wirings, four commands.
        score = np.array(
            [[[[0.25, 0.0, 0.2, 0.5], [0.0, 0.25, 0.6, 0.9]], [[0.75, 0.0, 0.3, 0.7], [0.0, 0.75, 0.2, 0.6]]]]
        )
        aligned = np.array([[[1.0, -1.0], [1.0, -1.0]]])
        row = wiring._scores(np.array([[[1.0, -1.0], [1.0, 0.0]]]), score, ("arm",), aligned)
        self.assertEqual(row["alignment"], 1.0)
        self.assertEqual(row["flip_count"], 2)
        self.assertEqual(row["predicted_flips"], 1)
        self.assertEqual(row["both"], 0.5)
        self.assertEqual(row["order"]["accuracy"], 0.875)
        self.assertEqual(row["order"]["weighted"], 0.8125)
        self.assertAlmostEqual(row["gain"], -0.35)
        self.assertEqual(row["by_body"]["arm"], row["gain"])
        self.assertIsNone(wiring._scores(np.ones((1, 2, 2)), score * 0, ("arm",), aligned)["both"])

    def test_body_pairing_reader_identity_and_causal_clock_are_verified(self):
        d = self.data

        def validate(data, readers=self.readers, seeds=self.seeds):
            wiring.validate(data, readers, seeds, bodies=self.bodies)

        validate(d)
        for readers in (
            self.readers | {"w": replace(self.readers["w"], query="joint")},
            self.readers | {"w": weights(13)},
            dict(reversed(self.readers.items())),
        ):
            with self.assertRaises(ValueError):
                validate(d, readers=readers)
        with self.assertRaises(ValueError):
            validate(d, seeds=self.seeds[::-1])
        for field, ix, value in (
            ("stimulus", (0, 0, 3, 0), 0.25),
            ("memory", (0, 0, 0, 0, 1, 0), 0.25),
            ("command", (0, 0, 0, 0, 2, 0, 1), 0.25),
            ("forecast", (0, 0, 0, 0, 0, 1, 1), 0.25),
            ("forecast", (0, 0, 0, 0, 2, 0, 1), np.nan),
            ("coast", (0, 0, 0, 0, 2, 1, 1, 3), 0.25),
            ("closed", (0, 0, 1, 0, 2, 0, 2, 1), 0.25),
            ("closed", (0, 0, 1, 0, 1, 0, 3, 3), 0.25),
        ):
            changed = d[field].copy()
            changed[ix] = value
            with self.subTest(field=field, ix=ix), self.assertRaises(ValueError):
                validate(d | {field: changed})
        # Both outcomes corrupted together could agree on the prefix but violate motor lag.
        mixed = {name: d[name].copy() for name in ("coast", "closed")}
        for a in mixed.values():
            a[0, 0, 1, 0, 2, 0, 2, 0] = 0.25
        with self.assertRaises(ValueError):
            validate(d | mixed)

    def test_mixed_reader_batch_matches_solo_and_starts_can_be_reordered(self):
        solo = wiring.collect({"w": self.readers["w"]}, self.seeds[::-1], bodies=("rover",))
        for field in ("memory", "command", "forecast", "coast", "closed"):
            np.testing.assert_array_equal(solo[field][0, 0, :, ::-1], self.data[field][0, 1])
        report = wiring.summary(solo, self.seeds[::-1], bodies=("rover",))["w"]["40"]["probed"]["closed"]
        pair = self.report["w"]["40"]["probed"]["closed"]
        self.assertAlmostEqual(report["order"]["weighted"], pair["without"]["cartpole"])
        self.assertAlmostEqual(report["gain"], pair["by_body"]["rover"])
        self.assertEqual(report["without"], {})
        for bad in ((), (-1,), (1, 1)):
            with self.assertRaises(ValueError):
                wiring.collect(self.readers, bad)
        for jobs in (0, -1):
            with self.assertRaises(ValueError):
                wiring.collect(self.readers, self.seeds, jobs)
