"""Physical hover, first-contact censoring and the ordinary public controller."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import hover_check as hover
from lab.continual.loop import policy, streaming
from lab.worlds import quad

SEED = 2265000


def level(ticks):
    return np.tile([*quad.LAUNCH, 0.0, 0.0, 0.0, 1.0], (ticks, 1))


class PhysicalTests(TestCase):
    def test_exact_limits_and_distinct_breaks(self):
        trace = level(250)
        trace[:, 2] += 0.2
        trace[:, 3] = 0.5
        trace[:, 6] = np.cos(np.deg2rad(15))
        self.assertTrue(hover._physical(trace, 250)["sustained"])
        trace[50, :3] = quad.LAUNCH + [0.4, 0, 0]  # radius is strict
        trace[100, 2] += 0.0001
        trace[150, 3] += 0.0001
        trace[200, 6] = np.cos(np.deg2rad(15.001))
        row = hover._physical(trace, 250)
        self.assertTrue(row["clear"])
        self.assertEqual(row["score"], 196 / 200)
        self.assertEqual(row["stable_s"], 246 / 50)
        self.assertEqual(row["stable_streak_s"], 1)
        self.assertTrue(row["stable_1s"])
        self.assertFalse(row["sustained"])

    def test_first_second_is_free_only_for_stability(self):
        trace = level(1000)
        trace[:50, 3] = 2
        row = hover._physical(trace, 1000)
        self.assertTrue(row["sustained"])
        self.assertEqual(row["stable_streak_s"], 19)
        self.assertEqual(row["score"], 1)
        # Impact exactly at the horizon shares a capped time with a clear visit.
        late = hover._physical(trace[:-1], 1000)
        self.assertEqual(late["first_s"], row["first_s"])
        self.assertFalse(late["clear"])
        self.assertFalse(late["sustained"])
        self.assertTrue(late["sustained_5s"])
        self.assertEqual(late["score"], 949 / 950)
        # Four settled seconds through t=5 are insufficient for a five-second streak.
        brief = hover._physical(trace[:250], 1000)
        self.assertEqual(brief["first_s"], 5.02)
        self.assertTrue(brief["sustained_5s"])
        self.assertFalse(brief["stable_5s"])
        self.assertEqual(brief["score"], 200 / 950)
        self.assertFalse(hover._physical(trace[:249], 1000)["clear_5s"])

    def test_first_tick_impact_excludes_resets_and_relaunches(self):
        body = hover._Hover(SEED)
        body._world.pos[2] = quad.RADIUS / 2
        with patch.object(hover, "_Hover", return_value=body):
            (row,) = hover.evaluate("zero", [SEED], seconds=5)
        self.assertGreater(row["crashes"], 1)
        self.assertEqual(row["first_s"], 0.02)
        self.assertEqual(row["score"], 0)
        self.assertEqual(row["stable_streak_s"], 0)
        self.assertFalse(row["sustained_5s"])
        self.assertIsNone(row["pre_peak_speed_mps"])
        self.assertIsNone(row["pre_mean_xy_m"])
        json.dumps(row, allow_nan=False)


class VisitTests(TestCase):
    def test_reference_outcomes_and_delay(self):
        for delay, first in ((0, 3.50), (40, 4.48)):
            (row,) = hover.evaluate("trim", [SEED], delay, seconds=5)
            self.assertEqual(row["first_s"], first)
            self.assertEqual(row["pre_peak_xy_m"], 0)
            self.assertEqual(row["pre_peak_tilt_deg"], 0)
            self.assertFalse(row["sustained"])
        (row,) = hover.evaluate("expert", [SEED], 40)
        self.assertTrue(row["sustained"])
        self.assertTrue(row["sustained_5s"])
        self.assertEqual(row["stable_streak_s"], 20)
        self.assertEqual(row["crashes"], 0)
        self.assertGreater(row["reward"], 0.99)

    def test_high_launch_reward_is_possible_even_with_zero_readout(self):
        net = policy.Weights(*(np.zeros(shape, np.float32) for shape in ((2, 11), 2, (8, 1), 8)))
        (row,) = hover.evaluate(net, [SEED], 40, seconds=5)
        self.assertEqual([row], hover.evaluate("zero", [SEED], 40, seconds=5))
        self.assertGreater(row["reward_1s"], 0.97)
        self.assertLess(row["reward"], 0.3)
        self.assertEqual(row["first_s"], 2)
        self.assertEqual(row["stable_streak_s"], 0.58)
        self.assertEqual(row["score"], 0)
        self.assertGreater(row["pre_peak_speed_mps"], 2.64)
        self.assertGreater(row["pre_peak_abs_z_m"], 2.25)

    def test_nonconstant_commands_match_streaming_through_odd_last_call(self):
        rng = np.random.default_rng(SEED)
        net = policy.Weights(*(rng.normal(0, 0.2, size=s).astype(np.float32) for s in ((4, 14), 4, (8, 2), 8)))
        seeds = [SEED + 1, SEED]
        rows = hover.evaluate(net, iter(seeds), 40, seconds=5)
        self.assertEqual([r["seed"] for r in rows], seeds)
        visits = {s: hover._Hover(s) for s in seeds}
        for body in visits.values():
            body.step = self._record(body)
        with patch.object(streaming.motion_check, "body", side_effect=lambda _, s: visits[s]):
            streaming.rollout(net, "quad", seeds, 40, schedule=np.full((63, 2), 2), length=63)
        for row, body in zip(rows, visits.values(), strict=True):
            self.assertEqual(len(body.rewards), 126)
            self.assertEqual(row["reward"], np.mean(body.rewards[:125]))
            self.assertEqual(row["reward_5s"], row["reward"])

    @staticmethod
    def _record(body):
        raw = body.step

        def step(u, *, ticks):
            reward = raw(u, ticks=ticks)
            body.rewards.append(reward)
            return reward

        return step

    def test_invalid_starts_delays_and_horizons(self):
        with self.assertRaises(TypeError):
            hover.evaluate(None, [SEED])
        for starts in ((), (SEED, SEED), (True,), (-1,), (1.0,), None):
            with self.assertRaises(ValueError):
                hover.evaluate("zero", starts)
        for delay in (False, 20, 40.0):
            with self.assertRaises(ValueError):
                hover.evaluate("trim", [SEED], delay)
        for seconds in (1, 5.0, 21):
            with self.assertRaises(ValueError):
                hover.evaluate("expert", [SEED], seconds=seconds)
