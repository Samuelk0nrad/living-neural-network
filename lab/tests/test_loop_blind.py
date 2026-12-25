"""Use only toy dynamics to exercise the sealed evaluation interface."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from lab.continual import command_interval, proposal_sampling
from lab.continual.loop import blind, external, policy, streaming


class Toy:
    def __init__(self, index, seed):
        self.observation = np.array([index, seed % 7 / 7, 0.0])
        self.motors = 2
        self.crashes = 0
        self.received = []

    def step(self, action, *, ticks):
        if ticks != 2 or action.shape != (self.motors,):
            raise AssertionError("Expected one 40 ms packet")
        self.received.append(action.copy())
        self.observation[-1] = action[0]
        self.crashes += int(len(self.received) in (131, 500))
        return float(action[0])

    def expert(self):
        return np.array([-0.8 if len(self.received) < 250 else 0.6, 0.3])


class ToyMenu:
    def __init__(self):
        self.before = []
        self.issued = []
        self.after = []

    def connect(self, sensors, motors):
        self.shape = sensors, motors

    def choose(self, before, menu, *, horizon):
        if horizon != 2:
            raise AssertionError("Unexpected horizon")
        self.before.append(before.copy())
        return menu[1]

    def observe(self, action, change, *, before):
        self.issued.append(action.copy())
        self.after.append(before + change)


def weights():
    rng = np.random.default_rng(16)
    return policy.Weights(*(rng.normal(0, 0.2, shape).astype(np.float32) for shape in ((6, 17), 6, (8, 3), 8)))


class BlindTests(unittest.TestCase):
    def sample(self, case, net=None, *, seeds=(7, 4), delay=0, index=0):
        observed = {}

        def make(j, s):
            self.assertEqual(j, index)
            observed[s] = Toy(j, s)
            return observed[s]

        values, initial, actions = blind.score(make, index, case, net, iter(seeds), delay)
        self.assertEqual(list(observed), list(seeds))
        self.assertEqual(values.shape, (len(seeds), 4))
        self.assertEqual(values.dtype, np.float64)
        for field in (initial, actions):
            self.assertEqual(field.shape, (len(seeds),))
            self.assertEqual(field.dtype, np.dtype("U64"))
        np.testing.assert_array_equal(initial, [external.fingerprint(Toy(index, s).observation) for s in seeds])
        np.testing.assert_array_equal(values[:, 2], 2)
        return values, actions, [np.stack(v.received) for v in observed.values()]

    def test_reference_tapes_power_and_last_ten_seconds(self):
        self.assertEqual(blind.FIELDS, ("reward", "late", "events", "power"))
        for case in ("idle", "expert", "random"):
            for delay in (0, 40):
                values, actions, applied = self.sample(case, delay=delay, index=1)
                for j, seed in enumerate((7, 4)):
                    if case == "idle":
                        tape = np.zeros((500, 2))
                    elif case == "random":
                        tape = np.random.default_rng([seed, 1367]).uniform(-1, 1, (500, 2))
                    else:
                        tape = np.repeat([[-0.8, 0.3], [0.6, 0.3]], 250, axis=0)
                    actual = np.vstack((np.zeros(2), tape[:-1])) if delay else tape
                    np.testing.assert_array_equal(applied[j], actual)
                    self.assertEqual(actions[j], external.fingerprint(tape))
                    expected = [actual[:, 0].mean(), actual[250:, 0].mean(), 2, np.square(tape).mean()]
                    np.testing.assert_allclose(values[j], expected, atol=2e-14, rtol=0)

    def test_menu_holds_the_choice_and_receives_the_two_packet_mean(self):
        seed = 41
        proposals = command_interval.proposals(seed, 2, 4, "budget")
        chosen = np.stack([proposal_sampling.transform(p, "radius-square")[1] for p in proposals])
        tape = np.repeat(chosen, 2, axis=0)
        for case in ("rank", "fit460"):
            for delay in (0, 40):
                agent = ToyMenu()
                net = Mock()
                net.load.return_value = net.make_agent.return_value = agent
                _, actions, applied = self.sample(case, net, seeds=(seed,), delay=delay)
                if case == "rank":
                    net.make_agent.assert_called_once_with(seed)
                    net.load.assert_not_called()
                else:
                    net.load.assert_called_once_with("frozen", seed)
                    net.make_agent.assert_not_called()
                self.assertEqual(agent.shape, (4, 2))
                self.assertEqual(len(agent.before), 250)
                self.assertEqual(actions[0], external.fingerprint(tape))
                np.testing.assert_array_equal(agent.issued, chosen)
                actual = np.vstack((np.zeros(2), tape[:-1])) if delay else tape
                np.testing.assert_array_equal(applied[0], actual)
                after = np.stack(agent.after)
                np.testing.assert_allclose(after[:, -1], actual[:, 0].reshape(-1, 2).mean(1), atol=1e-15, rtol=0)
                np.testing.assert_allclose(after[:, -2], actual[1::2, 0], atol=1e-15, rtol=0)
                np.testing.assert_allclose(agent.before[1:], after[:-1], atol=1e-15, rtol=0)
                self.assertEqual(agent.before[0][-1], 0)

    def test_continuous_controller_matches_stream_at_every_step(self):
        net, seeds = weights(), (4, 3)
        for delay in (0, 40):
            bodies = {}

            def body(name, seed, bodies=bodies):
                bodies[seed] = Toy(0, seed)
                return bodies[seed]

            schedule = np.full((250, len(seeds)), 2, np.uint8)
            with patch.object(streaming.motion_check, "body", side_effect=body):
                expected, calls = streaming.rollout(net, "toy", seeds, delay, schedule=schedule)
            np.testing.assert_array_equal(calls, schedule)
            values, actions, applied = self.sample("parent", net, seeds=seeds, delay=delay)
            np.testing.assert_array_equal(values, expected[:, [0, 2, 3, 4]])
            for j, seed in enumerate(seeds):
                np.testing.assert_array_equal(applied[j], bodies[seed].received)
                if not delay:
                    self.assertEqual(actions[j], external.fingerprint(applied[j]))

    def test_mixed_sensor_and_motor_counts_do_not_change_pairing(self):
        def make(index, seed):
            v = Toy(index, seed)
            if seed % 2:
                v.observation = np.append(v.observation, 0.5)
                v.motors = 1
            return v

        net = weights()
        seeds = (3, 2, 1)
        combined = blind.score(make, 1, "lag", net, seeds, 40)
        for j, s in enumerate(seeds):
            single = blind.score(make, 1, "lag", net, [s], 40)
            np.testing.assert_allclose(single[0][0], combined[0][j], rtol=0, atol=2e-14)
            self.assertEqual((single[1][0], single[2][0]), (combined[1][j], combined[2][j]))

    def test_invalid_inputs_and_bad_simulator(self):
        for seeds in (None, (), (2, 2), (-1,), (1.1,), (True,), (np.array([3]),)):
            with self.assertRaises(ValueError):
                blind.score(Toy, 0, "idle", None, seeds, 0)
        for i, d, k, net in (
            (2, 0, "idle", None),
            (0, 20, "idle", None),
            (0, False, "idle", None),
            (0, 40, "random", weights()),
            (0, 40, "rank", None),
            (0, 40, "fit460", None),
            (0, 40, "other", None),
        ):
            with self.assertRaises(ValueError):
                blind.score(Toy, i, k, net, [2], d)
        v = Toy(0, 1)
        with self.assertRaisesRegex(ValueError, "fresh body"):
            blind.score(lambda i, s: v, 0, "idle", None, [1, 2], 0)
        for field, value in (
            ("observation", np.array([np.inf])),
            ("observation", np.zeros((2, 3))),
            ("expert", lambda: np.array([-1.01, 0.0])),
            ("expert", lambda: np.array([-128, 0], np.int8)),
            ("expert", lambda: np.array([0.0])),
            ("step", lambda action, ticks: np.nan),
            ("step", lambda action, ticks: 2.0),
        ):
            v = Toy(0, 1)
            setattr(v, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                blind.score(lambda i, s, v=v: v, 0, "expert", None, [1], 0)


if __name__ == "__main__":
    unittest.main()
