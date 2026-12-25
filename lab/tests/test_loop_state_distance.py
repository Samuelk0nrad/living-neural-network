"""Audit the one-command lag at a recorded change and the five-run persistence test."""

from unittest import TestCase

import numpy as np

from lab.continual.loop import state_distance as m
from lab.continual.loop.policy import Stream
from lab.tests.test_loop_rover_history import example


class Evidence(TestCase):
    def test_exact_inputs_and_previous_command_boundary(self):
        net = example(89904)
        seeds = tuple(range(77120901, 77120909))
        tape, commands = m.record(net, "tracker", seeds)
        n = len(seeds)
        self.assertEqual(len(tape), 400)
        for t, p in enumerate(tape):
            pair = m.double(p, t)
            for k, v in pair._asdict().items():
                if np.ndim(v):
                    sign = -1 if k == "u" and 1 <= t <= 250 else 1
                    np.testing.assert_array_equal(v[:n] * sign, v[n:])
            if t:
                np.testing.assert_array_equal(p.u, commands[t - 1])
        self.assertTrue(tape[250].u.any())
        full, proposals = m.replay(net, tape)
        null, untouched = m.replay(net, tape, identical=True)
        self.assertFalse(null.any())
        self.assertGreater(full[1].mean(), 0.0)
        np.testing.assert_array_equal(proposals[:, :n], commands)
        np.testing.assert_array_equal(untouched[:, n:], commands)

        # Independently consume the raw observations and signed commands
        # through two separate Stream histories, rebuilding all increments.
        agents = [Stream(net, 4, 2, seeds) for _ in range(2)]
        for t, p in enumerate(tape):
            for j, a in enumerate(agents):
                got = a.receive(p.x, p.reward, noise=p.noise, elapsed=1.0 if t == 0 else 0.5, price=0.25)
                np.testing.assert_array_equal(got, proposals[t, j * n : (j + 1) * n])
                a.issue(-commands[t] if j and t < 250 else commands[t])
            pair = agents[0].h - agents[1].h
            np.testing.assert_array_equal(full[t], np.sqrt((pair**2).mean((1, 2, 3))))

    def test_window_means_precede_division_and_no_unregistered_p_values(self):
        shape = (12, 2, len(m.CASES), 400, 8)
        d = np.zeros(shape, np.float32)
        d[..., 225:250, :] = np.arange(1, 9, dtype=np.float32) * 0.05
        d[..., 350:, :] = 0.25
        k = m.CASES.index("continuous")
        d[:7, 0, k, 350:, :] = 0.0001
        d[7:, 0, k, 350:, :] = 0.5000059
        s = m.summarize(d, np.zeros_like(d))
        self.assertTrue(s["check"]["passed"])
        self.assertEqual(s["check"]["p"], 0.03125)
        row = s["records"]["check"]["tracker"]["continuous"]
        self.assertAlmostEqual(row["mean"], float(np.float32(0.50001)) / float(np.float32(0.225)))
        self.assertGreater(row["mean"], 1)
        self.assertIn("prediction passed", m.results(s))
        d[10, 0, k, 350:, :] = 0.25
        s = m.summarize(d, np.zeros_like(d))
        self.assertFalse(s["check"]["passed"])
        self.assertEqual(s["check"]["positive"], 4)
        d[3, 1, 1, 225:250] = 0
        with self.assertRaises(ValueError):
            m.summarize(d, np.zeros_like(d))
