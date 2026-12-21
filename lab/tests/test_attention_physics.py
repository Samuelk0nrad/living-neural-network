"""Interventions must affect only randomized worlds and the right part of each trajectory."""

from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest import TestCase

import numpy as np

from lab.continual import latency_training
from lab.continual.attention import physics, physics_study, scale_data, streams
from lab.continual.data import SHAPES
from lab.continual.worlds import FAMILIES


class TrainingWorldTests(TestCase):
    def test_matched_visits_every_layout(self):
        for layout in range(len(SHAPES)):
            n = 64
            init = scale_data.block_seed(341, layout)
            keep = ~physics.mask(init, layout, n)
            delays = latency_training.delays(init, layout, n, "ends")
            for family, lag in zip(np.split(keep, 4), np.split(delays, 4), strict=True):
                for i in [0, 2]:
                    self.assertEqual(4, sum(family & (lag == i)))
            baseline = streams.labelled(init, layout, n)
            last = {}
            for case in physics.CASES:
                result = physics.labelled(init, layout, case, n)
                last[case] = result
                for a, b in zip(baseline, result, strict=True):
                    self.assertEqual(a[keep].tobytes(), b[keep].tobytes())
                    if case == "unchanged":
                        self.assertEqual(a.tobytes(), b.tobytes())
                self.assertEqual(baseline[1].tobytes(), result[1].tobytes())
                if case != "unchanged":
                    # The affected trajectories or their labels really change.
                    self.assertTrue(np.all(np.any(baseline[3][~keep] != result[3][~keep], axis=1)))
            for old, new in (("combined", "all"), ("unchanged", "feedback")):
                for a, b in zip(last[old][:3], last[new][:3], strict=True):
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_turning_and_both_forks_respect_pending_motor_commands(self):
        n = 16
        delay = np.tile([0, 2], n // 2)
        for family in FAMILIES:
            body = physics.HiddenDrive(
                np.random.default_rng(42),
                n,
                init=340,
                layout=0,
                case="all",
                family=family,
                sensors=4,
                motors=2,
                ticks=4,
                delay_ticks=delay,
            )
            command = np.random.default_rng(43).uniform(-1, 1, (n, 2))
            body.step(command)
            start = body.phase.copy()
            other = deepcopy(body)
            body.step(command)
            other.step(np.zeros_like(command))
            active = body.active[:, 0]
            lag = active & (delay == 2)
            self.assertTrue((start[lag] != 0).all())
            np.testing.assert_array_equal(body.frames[lag, :2], other.frames[lag, :2])
            self.assertTrue(np.all(np.any(body.frames[lag, 2:] != other.frames[lag, 2:], axis=(1, 2))))
            self.assertTrue(np.all(body.phase[active] != other.phase[active]))
            self.assertFalse(np.any(body.phase[~active]))
            self.assertTrue(np.all(other.phase[lag] != 0))
            np.testing.assert_array_equal(other.observation, other.frames[:, -1])

    def test_fork_ticks_preserve_the_main_path_and_match_independent_replay(self):
        init, layout, length, n = 340, 2, 8, 64
        factory = partial(physics.HiddenDrive, init=init, layout=layout, case="all")
        raw, commands, ticks = streams.trajectories(init, layout, n, length, factory=factory, log_ticks=True)
        sensors, motors = SHAPES[layout]
        delay = latency_training.delays(init, layout, n, "ends")
        for slot, family in enumerate(FAMILIES):
            rows = slice(slot * 16, (slot + 1) * 16)
            for fork in (4, 8):
                for zero in (False, True):
                    rng = np.random.default_rng([init, 30, layout, slot])
                    body = factory(
                        rng, 16, family=family, sensors=sensors, motors=motors, ticks=4, delay_ticks=delay[rows]
                    )
                    for r in range(fork - 1):
                        body.step(commands[rows, r])
                        np.testing.assert_array_equal(body.observation, raw[rows, r + 1])
                    chosen = commands[rows, fork - 1]
                    for cmd in range(2):
                        body.step(np.zeros_like(chosen) if zero else chosen)
                        j = length + fork - 4 + 2 * zero + cmd
                        np.testing.assert_array_equal(body.frames, ticks[rows, j])
                        np.testing.assert_array_equal(body.observation, raw[rows, j + 1])

    def test_unbalanced_or_unknown_delays_and_restoration(self):
        for delay in ([0, 0], [0, 2, 2], [0, 0, 2, 2, 1]):
            with self.assertRaises(ValueError):
                physics.selected(340, 0, "slide", np.asarray(delay))
        self.assertEqual(
            (Path("prior"), "small-signed"), physics_study.location("unchanged-signed", Path("new"), Path("prior"))
        )
        self.assertEqual(
            (Path("new/all"), "small-attention"), physics_study.location("all-attention", Path("new"), Path("prior"))
        )
