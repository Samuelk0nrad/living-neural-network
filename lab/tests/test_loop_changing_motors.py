"""Paired synthetic worlds for the motor-change study. No model or evaluation body."""

import json
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from lab.continual.loop import changing_motors as motors


class MotorSettings(TestCase):
    def test_metadata_round_trip(self):
        self.assertEqual(motors.CASES, ("rewire", "flips", "both_changes", "quiet"))
        for case in motors.CASES:
            data = motors.setting(case)
            self.assertEqual((data["case"], data["version"], data["windows"]), (case, 6, 4))
            self.assertEqual(json.loads(json.dumps(data)), data)
        with self.assertRaises(ValueError):
            motors.setting("lag")


@skipUnless(find_spec("torch"), "Training environment required")
class ChangingMotors(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop import coverage

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.cfg = replace(coverage.schedule("lag", 1240), stream=1_932_962, batch=128, steps=32, updates=16)

    def test_exact_paired_worlds_through_two_groups(self):
        import torch

        from lab.continual.loop.practice_order import windows

        for case in motors.CASES:
            reference = windows(None, self.cfg)
            changed = windows(None, self.cfg)
            for j, (original, candidate) in enumerate(zip(reference, changed, strict=True)):
                expected, _ = original.draw(j)
                expected_next = torch.rand(self.cfg.batch, 1)
                actual, _ = candidate.draw(j)
                rig = j % 8 < 4
                before = torch.get_rng_state()
                recipe = motors.modify(actual, candidate.cfg, case, j, rig=rig)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertTrue(torch.equal(expected_next, torch.rand(self.cfg.batch, 1)))
                if rig and case == "quiet":
                    self.assertEqual(recipe, replace(original.cfg, auxiliary=0.0))
                else:
                    self.assertEqual(recipe, original.cfg)
                self.assertEqual(candidate.cfg, original.cfg)

                seed = 919000000 + 100000 * (self.cfg.stream - 1290000) + j
                draws = torch.Generator(device="cpu").manual_seed(seed)
                sample = torch.rand(self.cfg.batch, 1, generator=draws)
                if rig and case in ("rewire", "both_changes"):
                    if j % 4 == 0:
                        changes = torch.zeros_like(expected.lag)
                    else:
                        changes += sample < 0.15
                    if j % 4 == 3:
                        self.assertTrue((changes >= 2).any())
                    # Reference persists between draws. Compare cumulative signs
                    # without ever feeding a reversal back into the reference.
                    expected = deepcopy(expected)
                    expected.flip[changes[:, 0] % 2 == 1] *= -1
                elif not rig and case in ("flips", "both_changes"):
                    extra = (sample < 0.255) & (expected.change < 0)
                    times = torch.rand(self.cfg.batch, 1, generator=draws)
                    expected.change[extra] = ((0.25 + 0.45 * times[extra]) * self.cfg.steps).floor()
                    expected.consequence[extra[:, 0]] = 0.0
                self.assertEqual(vars(expected).keys(), vars(actual).keys())
                for key, value in vars(expected).items():
                    observed = getattr(actual, key)
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(observed, value), (case, j, key))
                    else:
                        self.assertEqual(observed, value, (case, j, key))

    def test_rewire_preserves_queue_and_applies_new_sign_even_during_lag(self):
        import torch

        from lab.continual.loop.practice_order import windows

        batch = windows(None, self.cfg)[0]
        rig, _ = batch.draw(0)
        queued = rig.commands[-1].clone()
        state = (*rig.start()[:-1], queued)
        rig, _ = batch.draw(1)
        rig.lag.fill_(4)  # Only the previous command acts in this interval.
        original = deepcopy(rig)
        motors.modify(rig, batch.cfg, "rewire", 1, rig=True)
        changed = original.flip != rig.flip
        self.assertTrue(changed.any())
        self.assertTrue(torch.equal(original.observe(state), rig.observe(state)))
        command = rig.commands[0]
        world, reward = rig.step(state, command, 0)
        control, control_reward = original.step((*state[:-1], torch.where(changed, -queued, queued)), command, 0)
        self.assertTrue(torch.equal(reward, control_reward))
        for x, y in zip(world, control, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(world[-1], command))
        unchanged, _ = original.step(state, command, 0)
        self.assertFalse(torch.equal(unchanged[1], world[1]))

    def test_original_impulses_and_extra_reversals_in_actual_step(self):
        import torch

        from lab.continual.loop.practice_order import windows

        batch = windows(None, self.cfg)[4]
        original, _ = batch.draw(4)
        altered = deepcopy(original)
        motors.modify(altered, batch.cfg, "flips", 4, rig=False)
        native = original.change >= 0
        extra = (altered.change >= 0) & ~native
        self.assertTrue(native.any() and extra.any())
        self.assertTrue(torch.equal(original.observe(original.start()), altered.observe(altered.start())))
        # A fresh zero state on each step isolates the instantaneous velocity
        # impulse. Include nonzero commands separately to test the sign switch.
        state = tuple(torch.zeros_like(x) for x in original.start())
        zero = torch.zeros_like(original.u)
        command = original.commands[0]
        for t in range(self.cfg.steps):
            world, _ = altered.step(state, zero, t)
            base, _ = original.step(state, zero, t)
            self.assertTrue(torch.equal(world[1], base[1]))
            expected = original.gravity * original.impulse[t]
            expected += torch.where(original.change == t, original.consequence, 0.0)
            torch.testing.assert_close(world[1], expected, atol=1e-7, rtol=0)

            active = extra & (altered.change <= t)
            world, reward = altered.step(state, command, t)
            reference, expected_reward = original.step(state, torch.where(active, -command, command), t)
            self.assertTrue(torch.equal(world[3], command))
            self.assertTrue(torch.equal(reward, expected_reward))
            for k in (0, 1, 2, 4, 5):
                self.assertTrue(torch.equal(world[k], reference[k]), (t, k))

    def test_replay_is_independent_of_unrelated_draws(self):
        import torch

        from lab.continual.loop.practice_order import windows

        batch = windows(None, self.cfg)[4]
        env, _ = batch.draw(4)
        replay = deepcopy(env)
        motors.modify(env, batch.cfg, "flips", 4, rig=False)
        torch.rand(147)
        motors.modify(replay, batch.cfg, "both_changes", 4, rig=False)
        self.assertTrue(torch.equal(env.change, replay.change))
        self.assertTrue(torch.equal(env.consequence, replay.consequence))
