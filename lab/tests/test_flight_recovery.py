import json
import unittest

import numpy as np

from lab.brains import load
from lab.life import live
from lab.suite import LIVES
from research.tools.flight_launch import BACKUPS, CHOICES, SAVE, STEPS, failed, outcome, state
from research.tools.flight_recovery import recoveries


def film(ticks, impacts):
    return {
        "ticks": ticks, "dt": 1,
        "room": dict(room=[-5, -5, 0, 5, 5, 4], boxes=[], cylinders=[], radius=.1),
        "summary": dict(crashes=len(impacts), last_half_crashes=sum(t > ticks // 2 for t in impacts)),
        "frames": [dict(tick=t, pos=[0, 0, .05], down=t in impacts, crashes=sum(k <= t for k in impacts))
                   for t in range(1, ticks + 1)],
    }


class RecoveryTests(unittest.TestCase):
    def test_midpoint_does_not_invent_a_launch_or_cut_a_flight_short(self):
        counts = recoveries(film(20, [8, 11, 13, 16, 20]))
        self.assertEqual((counts["early"], counts["later"]), (3, 1))
        self.assertEqual((counts["relaunches"], counts["failed"], counts["survived"]), (3, 2, 1))
        self.assertEqual((counts["longest_chain"], counts["repeat_early"]), (2, 2))
        self.assertEqual((counts["early_floor"], counts["later_floor"]), (3, 1))
        self.assertEqual(recoveries(film(20, [11]))["later"], 1)

    def test_censor_only_unresolved_relaunches(self):
        self.assertEqual(recoveries(film(20, [19]))["censored"], 1)
        self.assertEqual(recoveries(film(20, [16]))["survived"], 1)
        self.assertEqual(recoveries(film(20, [20]))["relaunches"], 0)
        self.assertEqual(recoveries(film(20, [2, 4]), False)["failed"], 1)
        self.assertTrue(failed({"first_crash": STEPS - 1}))
        self.assertFalse(failed({"first_crash": STEPS}))

    def test_missing_transition_is_rejected(self):
        movie = film(20, [19])
        movie["frames"][18]["down"] = False
        with self.assertRaisesRegex(ValueError, "transition"):
            recoveries(movie)

    def test_copies_have_no_effect_on_natural_flight(self):
        seed = 0
        brain = load("reflex2:inner='tumble'")(seed)
        expected = []
        seen = []

        def watch(tick, world, senses, actions, valence):
            if tick == 0:
                pos, question = world.pos.copy(), brain.question
                for choice in CHOICES:
                    _, trace = outcome(brain, world, seed, valence, choice, STEPS)
                    expected.extend(trace)
                np.testing.assert_array_equal(world.pos, pos)
                self.assertEqual(brain.question, question)
            elif tick <= STEPS:
                seen.append(state(world, valence))

        record = live(LIVES["course"].scaled(.004), seed, brain, watch=watch)
        self.assertFalse(record.error)
        self.assertEqual(len(expected), STEPS)
        np.testing.assert_array_equal(seen, expected)

    def test_backup_copies_match_all_and_only_the_recorded_missing_models(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                initial = json.loads((SAVE / f"flight-launch-{seed}.json").read_text())
                repeat = json.loads((SAVE / f"flight-loop-{seed}.json").read_text())
                for key in ("seed", "dt", "steps", "recording"):
                    self.assertEqual(repeat[key], initial[key])
                expected = {r["tick"]: r for r in initial["launches"] if not r["has_model"]}
                self.assertEqual(repeat["checked_ticks"], len(expected) * STEPS)
                for record in repeat["launches"]:
                    self.assertLess(record["held_at"], record["tick"])
                    before = expected.pop(record["tick"])
                    self.assertEqual(set(record["outcomes"]), set(BACKUPS))
                    self.assertEqual(record["outcomes"]["unchanged"], before["outcomes"]["unchanged"])
                self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
