"""Verify public zero commands and independently run the privileged physical scripts."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import anchors, archive, policy, streaming
from lab.watch.experiment import make_body
from lab.worlds import WORLDS

SEED = 765432109


def physical_expert(name, seed, delay):
    """Direct world port commands without the public cable, one physics tick at a time."""
    if name == "raw_drone":
        world = WORLDS["drone"](seed=1000 * seed, raw=True)
    else:
        world = WORLDS[name](seed=1000 * seed)
    world.sense()
    tape = [{p.name: np.zeros(p.size) for p in world.ports() if p.kind == "actuator"}] * (delay // 20)
    rewards, failures = [], []
    for t in range(1000):
        if t % 2 == 0:
            tape.extend([world.expert()] * 2)
        rewards.append(world.step(tape[t]))
        world.sense()
        failures.append(getattr(world, "crashes", 0) + getattr(world, "falls", 0))
    first = next((t // 2 + 1 for t, n in enumerate(failures) if n), 500)
    means = np.array(rewards).reshape(250, 2, 2).mean(2).mean(1)
    return [np.repeat(means, 4).mean(), failures[-1], 0.04 * first]


class AnchorTests(TestCase):
    def test_existing_scripts_match_direct_physical_commands_with_and_without_delay(self):
        self.assertEqual(set(anchors.EXPERTS), {"arm", "raw_drone", "cartpole", "tracker", "quad"})
        for name in anchors.EXPERTS:
            for delay in archive.DELAYS:
                with self.subTest(name=name, delay=delay):
                    records = anchors.references(name, [SEED], delay)
                    self.assertEqual(set(records), {"zero", "expert"})
                    np.testing.assert_array_equal(records["expert"], [physical_expert(name, SEED, delay)])

    def test_zero_through_viewer_wiring_and_censoring(self):
        for name in streaming.MAIN:
            with self.subTest(name=name):
                result = anchors.references(name, [SEED], 40)
                if name in ("polar", "rover"):
                    self.assertEqual(set(result), {"zero"})
                world = make_body(name, SEED, False)
                zero = np.zeros(world.motors)
                scores, first = [], 1000
                for t in range(1, 1001):
                    scores.append(world.step(zero, ticks=1))
                    if world.crashes:
                        first = min(t, first)
                reward, events, seconds = result["zero"][0]
                self.assertAlmostEqual(reward, np.mean(scores), places=13)
                self.assertEqual(events, world.crashes)
                self.assertEqual(seconds, 0.04 * ((first + 1) // 2))
                if name in ("raw_drone", "cartpole", "quad"):
                    self.assertGreater(events, 1)

    def test_closed_loop_zero_uses_the_same_aggregation_and_preserves_input_order(self):
        seeds = np.array([SEED + 2, SEED, SEED + 1])
        # A zero motor readout forces the ordinary streaming driver to issue
        # zeros while still advancing the real bodies, cables and pending slot.
        net = policy.Weights(*(np.zeros(shape, np.float32) for shape in ((2, 11), 2, (8, 1), 8)))
        runs = [anchors.references("cartpole", iter(seeds), d)["zero"] for d in archive.DELAYS]
        self.assertEqual(runs[0].dtype, np.float64)
        self.assertEqual(runs[0].shape, (3, 3))
        np.testing.assert_array_equal(*runs)
        measured, _ = streaming.rollout(net, "cartpole", seeds, 40)
        np.testing.assert_array_equal(runs[1][:, :2], measured[:, [0, 3]])
        for seed, row in zip(seeds, runs[0], strict=True):
            single = anchors.references("cartpole", [int(seed)], 0)["zero"][0]
            np.testing.assert_allclose(row, single, rtol=0, atol=1e-14)

    def test_invalid_inputs(self):
        for starts in (None, SEED, (), (1, 1), (-1,), (1.0,), (True,), np.array([[SEED]])):
            with self.assertRaises(ValueError):
                anchors.references("arm", starts, 0)
        for delay in (False, 1, 20, -40, 40.0, None):
            with self.assertRaises(ValueError):
                anchors.references("cartpole", [SEED], delay)
        with self.assertRaises(ValueError):
            anchors.references("drone", [SEED], 0)

    def test_event_in_final_interval_is_counted_even_at_the_time_cap(self):
        class LateEvent:
            motors = 2
            crashes = 0
            ticks = 0

            def step(self, action, *, ticks):
                self.ticks += ticks
                self.crashes = int(self.ticks >= 1000)
                return 0.0

        with patch.object(anchors.motion_check, "body", return_value=LateEvent()):
            row = anchors.references("rover", [SEED], 0)["zero"]
        np.testing.assert_array_equal(row, [[0.0, 1, 20.0]])
