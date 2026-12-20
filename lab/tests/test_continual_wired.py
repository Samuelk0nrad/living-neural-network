import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.api import Brain
from lab.continual.wired import PUBLIC, Wired
from lab.life import Life, Phase, live
from lab.transfer import TICKS
from lab.worlds import DT, Tracker


class Replay(Brain):
    """Capture standard observations in attachment order, before the extra shuffle."""

    def __init__(self, commands):
        super().__init__()
        self.commands = iter(commands)
        self.sensors = []
        self.actuators = []
        self.frames = []

    def attach(self, port):
        if port.kind == "sensor":
            self.sensors.append(port.name)
        else:
            self.actuators.append(port)

    def step(self, senses, valence, dt):
        self.frames.append(np.concatenate([senses[alias] for alias in self.sensors]))
        command = next(self.commands)
        result = {}
        for port in self.actuators:
            result[port.name] = command[: port.size]
            command = command[port.size :]
        return result


class WiredTests(unittest.TestCase):
    def test_every_reading_and_mean_reward_matches_a_solo_life(self):
        sizes = {"arm": (8, 2), "raw_drone": (8, 2), "cartpole": (5, 1), "tracker": (4, 2), "quad": (38, 4)}
        self.assertCountEqual(PUBLIC, sizes)
        seed = 54
        for name, (sensors, motors) in sizes.items():
            with self.subTest(body=name):
                body = Wired(name, seed)
                self.assertEqual(body.motors, motors)
                self.assertEqual(body.observation.shape, (sensors,))
                sensor_order = np.random.default_rng([seed, 87]).permutation(sensors)
                motor_order = np.random.default_rng([seed, 88]).permutation(motors)
                script = np.random.default_rng(42).uniform(-1.5, 1.5, (25, motors))
                # One more lab tick exposes the final reading to the reference brain.
                sequence = np.vstack((script.repeat(TICKS, axis=0), np.zeros(motors)))
                probe = Replay(sequence)
                minutes = len(sequence) * DT / 60
                phase = Phase("drone", minutes, {"raw": True}) if name == "raw_drone" else Phase(name, minutes)
                record = live(Life("wired reference", (phase,)), seed, probe)
                self.assertFalse(record.error)
                self.assertEqual(record.faults, 0)

                readings = [body.observation]
                rewards = []
                for command in script:
                    rewards.append(body.step(command[motor_order]))
                    readings.append(body.observation)
                expected = np.array(probe.frames[::TICKS])[:, sensor_order]
                np.testing.assert_array_equal(readings, expected)
                native = record.valence[:-1].reshape(-1, TICKS).mean(axis=1, dtype=float)
                np.testing.assert_allclose(rewards, native, atol=1e-7)
                crashes = np.count_nonzero(np.diff(record.tags[:-1].astype(int), prepend=0) == 1)
                self.assertEqual(body.crashes, crashes)
                if name in ("raw_drone", "cartpole"):
                    self.assertGreater(body.crashes, 0)

    def test_cached_reads_and_deepcopy_do_not_resample(self):
        with patch.object(Tracker, "sense", autospec=True, side_effect=Tracker.sense) as sense:
            body = Wired("tracker", 55)
            self.assertEqual(sense.call_count, 1)
            body.step(np.ones(body.motors))
            fork = deepcopy(body)
            before = body.observation.copy()
            for view in (body.observation, fork.observation):
                with self.assertRaises(ValueError):
                    view[0] = 123
            self.assertEqual(sense.call_count, 1 + TICKS)
            reward = fork.step(np.array([0.3, -0.5]))
            np.testing.assert_array_equal(body.observation, before)
            self.assertEqual(reward, body.step(np.array([0.3, -0.5])))
            np.testing.assert_array_equal(body.observation, fork.observation)
            self.assertEqual(sense.call_count, 1 + 3 * TICKS)

    def test_invalid_inputs_cannot_advance_state_and_wiring_bounds_commands(self):
        with self.assertRaises(ValueError):
            Wired("unknown", 1)
        body = Wired("arm", 1)
        for command in ([0], [[0, 0]], [np.inf, 0], [1, np.nan]):
            with self.assertRaises(ValueError):
                body.step(command)
        reference = Wired("arm", 1)
        self.assertEqual(body.step([6, -2]), reference.step([1, -1]))
        np.testing.assert_array_equal(body.observation, reference.observation)
