import unittest

import numpy as np

from lab.api import Brain
from lab.life import Life, Phase, live
from lab.transfer import TICKS
from lab.transfer.heldout import SCENARIOS, Trial
from lab.worlds import DT


class Probe(Brain):
    """Replay the same commands through the standard 50 Hz lab loop."""

    def __init__(self, commands):
        super().__init__()
        self.commands = iter(commands)
        self.readings = []

    def attach(self, port):
        if port.kind == "actuator":
            self.motor = port.name
        elif port.size == 2:
            self.sensor = port.name

    def step(self, senses, valence, dt):
        self.readings.append(senses[self.sensor])
        return {self.motor: next(self.commands, np.zeros(2))}


class HeldOutTests(unittest.TestCase):
    def test_solo_life_matches_readings_rewards_and_crashes(self):
        self.assertEqual(TICKS, 5)
        commands = np.random.default_rng(42).uniform(-1.5, 1.5, (50, 2))
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                flight = scenario == "raw_drone"
                script = commands
                if scenario == "delayed_arm":
                    script = np.vstack([np.zeros(2), commands[:-1]])
                probe = Probe(np.repeat(script, TICKS, axis=0))
                # One more tick makes the final observation visible to the probe.
                length = (len(commands) * TICKS + 1) * DT / 60
                phase = Phase("drone", length, {"raw": True}) if flight else Phase("arm", length)
                record = live(Life("reference", (phase,)), 54, probe)
                self.assertFalse(record.error)
                self.assertEqual(record.faults, 0)

                trial = Trial(scenario, 54)
                readings = [trial.observation]
                rewards = []
                for command in commands:
                    rewards.append(trial.step(command))
                    readings.append(trial.observation)
                np.testing.assert_array_equal(readings, probe.readings[::TICKS])
                expected = record.valence[:-1].reshape(-1, TICKS).mean(axis=1, dtype=float)
                np.testing.assert_allclose(rewards, expected, atol=1e-7)
                crashes = np.count_nonzero(np.diff(record.tags[:-1].astype(int)) == 1)
                self.assertEqual(trial.crashes, crashes)
                if flight:
                    self.assertGreater(crashes, 0)

    def test_command_delay_is_the_only_difference_between_arm_conditions(self):
        standard = Trial("arm", 202)
        delayed = Trial("delayed_arm", 202)
        pending = np.zeros(2)
        for command in np.random.default_rng(1).uniform(-1, 1, (110, 2)):
            np.testing.assert_array_equal(standard.observation, delayed.observation)
            self.assertEqual(standard.step(pending), delayed.step(command))
            pending = command.copy()
            command[:] = 0  # Reusing a caller's buffer must leave the queued action intact.

    def test_invalid_inputs_do_not_advance_the_trial(self):
        with self.assertRaises(ValueError):
            Trial("unknown", 1)
        trial = Trial("delayed_arm", 1)
        with self.assertRaises(ValueError):
            trial.observation[0] = 100
        for command in ([0], [[0, 0]], [np.inf, 0], [1, np.nan]):
            with self.assertRaises(ValueError):
                trial.step(command)
        repeat = Trial("delayed_arm", 1)
        for command in ([1, 1], [1, -1], [0, 0]):
            self.assertEqual(trial.step(command), repeat.step(command))
            np.testing.assert_array_equal(trial.observation, repeat.observation)
