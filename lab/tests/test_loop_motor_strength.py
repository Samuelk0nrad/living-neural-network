"""Audit the archived motor commands without changing controller behavior."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import installed
from lab.continual.loop import motor_strength as m


class MotorResponseTest(TestCase):
    def test_native_actions_and_replayed_commands_match_the_viewer(self):
        for delay, b in ((0, "raw_drone"), (40, "cartpole")):
            k = "long_changing"
            net = m.MODELS[m.live.PRESETS[k]].load("frozen", 1120000).model
            row, sha, _ = installed.native(k, 1120000, b, delay, presets=m.live.PRESETS)
            stats, tape = m.trial(b, 1120000, delay, net=net)
            np.testing.assert_array_equal(stats[0], np.array(row)[[0, 3, 4]])
            self.assertEqual(stats[2].tobytes().hex(), sha)
            own, _ = m.trial(b, 1120000, delay, tape=tape)
            for x, y in zip(own, stats, strict=True):
                np.testing.assert_array_equal(x, y)
            _, half = m.trial(b, 1120000, delay, net=net, gain=0.5)
            np.testing.assert_array_equal(half[0], tape[0] / 2)
            self.assertFalse(np.array_equal(half[10:], tape[10:] / 2))

    def test_delayed_commands_start_neutral_and_end_pending(self):
        seen = []

        class Body:
            motors = 1
            crashes = 0

            def step(self, u, ticks):
                self_check.assertEqual(ticks, 2)
                seen.append(float(u[0]))
                return seen[-1]

        self_check = self
        tape = np.array([[0.25], [0.5], [0.75], [1.0]])
        with patch.object(m.live, "FRAMES", 2), patch.object(m, "make_body", return_value=Body()):
            stats, _ = m.trial("cartpole", 7, 40, tape=tape)
            self.assertEqual(seen, [0.0, 0.25, 0.5, 0.75])
            self.assertEqual(stats[0][0], 0.375)
            with self.assertRaises(ValueError):
                m.trial("cartpole", 7, 40, tape=tape[:-1])
            with self.assertRaises(ValueError):
                m.trial("cartpole", 7, 40, tape=tape, gain=0.5)

    def test_exchanged_and_zero_controls_and_common_failures(self):
        stats = np.zeros((*m.SHAPE, 3))
        events = np.zeros((*m.SHAPE, 250), dtype=np.uint8)
        commands = np.full((*m.SHAPE, 32), 1, dtype=np.uint8)
        outcomes = commands.copy()
        starts = np.arange(8, dtype=np.uint8)[None, :, None, None, None] + 1
        commands[:, 0] = starts
        commands[:, 3] = commands[:, 0][:, m.DONORS]
        full = np.zeros((*m.live.DIMENSIONS, 8, 5))
        marks = np.zeros((*m.live.DIMENSIONS, 8, 250), dtype=np.uint8)
        arrays = (stats, events, commands, outcomes)
        m.check(arrays, (full, marks))
        commands[0, 3, 0] = commands[0, 0, 0]
        with self.assertRaisesRegex(ValueError, "Control tapes"):
            m.check(arrays, (full, marks))
        commands[:, 3] = commands[:, 0][:, m.DONORS]
        outcomes[1, -1, 0] = 2
        with self.assertRaisesRegex(ValueError, "Zero response"):
            m.check(arrays, (full, marks))
        outcomes.fill(1)
        full[tuple(m.live.PRESETS).index("physics"), 0, 0, 0, 0, 0] = 0.1
        with self.assertRaisesRegex(ValueError, "differs from the viewer"):
            m.check(arrays, (full, marks))

    def test_pairing_and_censored_final_frame(self):
        np.testing.assert_array_equal(m.DONORS[m.DONORS], np.arange(8))
        self.assertTrue((m.DONORS != np.arange(8)).all())
        v = np.zeros((12, *m.SHAPE, 3))
        f = np.zeros((12, *m.SHAPE, 250), np.uint8)
        v[:, 1, 2, ..., 0] = 0.125
        f[:, 1, 2, :, m.live.BODIES.index("quad"), 1, -1] = 1
        result = m.describe(v, f)
        record = result["long_mixed"]["quarter"]
        self.assertEqual(record["change"]["blocks"], [0.125] * 12)
        self.assertEqual(record["failures"]["quad"], {"clear": 96, "seconds": 20.0, "events": 96})
        self.assertEqual(record["failures"]["raw_drone"]["clear"], 192)
        self.assertIn("Long Mixed", m.results(result))
