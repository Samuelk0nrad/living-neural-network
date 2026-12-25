"""Validate the external clock, unnamed wires, fingerprints and equal-domain averages on CPU."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from lab.continual.loop import external
from lab.tests.test_loop_allocation import net


class Fixture:
    def __init__(self, native=0.01):
        self.physics = self
        self.native = native
        self.calls = []
        self.terminal = False
        self.state = np.array([0.01, -0.02, 0.06])

    def control_timestep(self):
        return self.native

    def get_state(self):
        return self.state.copy()

    def action_spec(self):
        return SimpleNamespace(shape=(2,), minimum=np.full(2, -1.0), maximum=np.ones(2))

    def packet(self):
        return SimpleNamespace(
            observation={"a": self.state[:2].copy(), "b": self.state[-1].copy()},
            reward=self.state[0],
            last=lambda: self.terminal,
        )

    def reset(self):
        return self.packet()

    def step(self, u):
        self.calls.append(u.copy())
        self.state[0] += 0.001
        return self.packet()


class External(TestCase):
    def test_native_ticks_anonymous_sensors_and_delayed_motors(self):
        for lag in (0, 40):
            env = Fixture()
            body = external.Body(env, 84, lag)
            before = env.state.copy()
            np.testing.assert_array_equal(body.x, before[body.sensors])
            u = np.array([0.25, -0.7])
            self.assertAlmostEqual(body.send(u), 0.0125)
            self.assertAlmostEqual(body.send(-u), 0.0165)
            self.assertEqual(len(env.calls), 8)
            for x in env.calls[:4]:
                np.testing.assert_array_equal(x, np.zeros_like(u) if lag else u[body.order])
            for x in env.calls[4:]:
                np.testing.assert_array_equal(x, u[body.order] if lag else -u[body.order])
            self.assertFalse(np.array_equal(body.x, before[body.sensors]))
            self.assertEqual(body.initial, external.Body(Fixture(), 84, 40 - lag).initial)

    def test_exact_native_horizon_and_uniform_feedback(self):
        for k in ("idle", "random", "rank", "rank40", "physics"):
            seed = 820080
            w = external.source(k, 1240)[0] if k in ("rank", "rank40") else net(105)
            env = Fixture(native=0.02)
            body = external.Body(env, seed, 0)
            stats, key, actions = external.drive(body, k, w, seed, windows=8)
            self.assertEqual(len(env.calls), 32)
            self.assertEqual(len(body.commands), 16)
            self.assertAlmostEqual(stats[0], 0.0265)
            self.assertAlmostEqual(stats[1], 0.0345)
            self.assertEqual(key, body.initial)
            self.assertEqual(actions, external.fingerprint(body.commands, body.reward))
            if k == "rank":
                np.testing.assert_array_equal(body.commands[::2], body.commands[1::2])
            if k == "idle":
                self.assertEqual(stats[2], 0.0)

    def test_bad_steps_and_actions_fail(self):
        with self.assertRaises(ValueError):
            external.Body(Fixture(0.025), 27, 0)
        body = external.Body(Fixture(), 111, 0)
        for u in ([1.0, 2.0], [0.2], [0.0, np.inf]):
            with self.assertRaises(ValueError):
                body.send(u)
        body.env.terminal = True
        with self.assertRaises(ValueError):
            body.send([0.0, 0.0])

    def test_every_domain_has_the_same_influence(self):
        a = np.zeros((12, len(external.TASKS), 2, 8, 4))
        for domain in external.DOMAINS:
            xs = a.copy()
            for j, (d, _) in enumerate(external.TASKS):
                if d == domain:
                    xs[:, j, :, :, :] = 1.0
            result = external.summarize(xs)
            self.assertAlmostEqual(result["mean"], 1.0 / len(external.DOMAINS))
            self.assertEqual(result["domains"][domain], 1.0)
            self.assertEqual(len(result["blocks"]), 12)

    def test_rejects_mismatched_metadata_actions_and_starts(self):
        case, i = "idle", 1240
        meta = external.identity(case, i)
        dims = len(external.TASKS), 2, 8
        data = {
            **meta,
            "values": np.zeros((*dims, 4)),
            "actions": np.full(dims, "a" * 64),
            "initial": np.full(dims, "b" * 64),
        }
        external.check(case, i, data)
        for key in ("actions", "initial", "values", "seeds"):
            rows = {**data, key: np.array(data[key], copy=True)}
            rows[key].flat[0] = "c" * 64 if key in ("actions", "initial") else 1
            with self.assertRaises(ValueError):
                external.check(case, i, rows)
            if key != "seeds":
                with self.assertRaises(AssertionError):
                    external.compare(data, rows)
