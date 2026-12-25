"""Verify the hidden-goal demonstration against the actual reward-only clock."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import ring, timed_goals
from lab.continual.loop import verify_live
from lab.watch.experiment import Experiment, menu


class HiddenViewer(TestCase):
    def test_controls_are_available_only_for_the_goal_study(self):
        routes = menu()
        models = routes["models"]
        keys = {
            "r12-" + suffix
            for suffix in (
                "parent",
                "visible",
                "fixed",
                "changing",
                "mixed",
                "long",
                "long-mixed",
                "long-changing",
                "changes-short",
                "changes-long",
                "action-long",
                "lag",
                "focus",
                "extended",
                "preserve",
                "varied",
                "flight-long",
            )
        }
        bodies = {"hidden-" + family for family in ring.FAMILIES}
        self.assertSetEqual({key for key, row in models.items() if "hiddenBodies" in row}, keys)
        for key in keys:
            row = models[key]
            self.assertCountEqual(row["hiddenBodies"], bodies)
            self.assertCountEqual(row["hiddenReferences"], (keys - {key}) | {"previous", "r10-rank"})
            self.assertNotIn("previous", row["frozen"])
        valid = {"model": "r12-changing", "reference": "previous", "body": "hidden-slide", "seed": 810023}
        for bad in (
            {"model": "r12-full"},
            {"method": "slow"},
            {"reference": "candidate"},
            {"body": "tracker"},
            {"body": "hidden-unknown"},
            {"delay": 40},
            {"delay": 60, "onset": 10},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Experiment(**(valid | bad))

    def test_every_command_and_displayed_reward_matches_the_independent_trial(self):
        # Use the guide's controller pairings on different simulator starts.
        examples = list(verify_live.presets(hidden=True))
        self.assertEqual({row["body"] for row in examples}, {"hidden-" + family for family in ring.FAMILIES})
        self.assertTrue({"r10-rank", "previous", "r12-visible"} <= {row["reference"] for row in examples})
        for j, example in enumerate(examples):
            with self.subTest(example=example):
                row = dict(example, seed=810011 + j)
                run = Experiment(**row)
                start = run.start()
                self.assertEqual((start["ticks"], start["sensors"], start["motors"]), (4, 5, 3))
                self.assertEqual(sorted(start["scene"]), ["passive", "puck", "springs", "target"])
                self.assertEqual(bool(start["scene"]["springs"]), row["body"] == "hidden-lattice")
                frames = [run.step() for _ in range(250)]
                with self.assertRaisesRegex(ValueError, "finished"):
                    run.step()
                self.assertIsNone(frames[124]["model"]["late"])
                self.assertIsNotNone(frames[125]["model"]["late"])
                self.assertEqual(frames[124]["model"]["poses"][-1]["target"], start["scene"]["target"])
                self.assertNotEqual(frames[125]["model"]["poses"][0]["target"], start["scene"]["target"])
                json.dumps([start, frames[-1]], allow_nan=False)
                # Capture the commands applied in preference.reversal_traces,
                # which independently runs both feedback conditions on each side.
                original, actions = timed_goals._Reversal.step, []

                def capture(instance, action, actions=actions, original=original):
                    actions.append(action.copy())
                    return original(instance, action)

                with patch.object(timed_goals._Reversal, "step", capture):
                    verify_live.check_hidden(row, frames)
                expected = np.asarray(actions).reshape(2, 2, 1000, 3)
                for i, side in enumerate(("model", "reference")):
                    commands = []
                    for f in frames:
                        step = f[side]
                        self.assertEqual(len(step["readings"]), 5)
                        self.assertEqual(len(step["poses"]), 4)
                        commands.extend([step.get("firstAction", step["action"])] * 2 + [step["action"]] * 2)
                    np.testing.assert_array_equal(commands, expected[i, int(row[side] == "previous")])

    def test_contact_examples_show_the_advertised_collisions(self):
        examples = [
            row
            for row in verify_live.presets(hidden=True)
            if row["body"] == "hidden-contact" and row["model"] == "r12-long-changing"
        ]
        self.assertEqual([row["seed"] for row in examples], [1120000, 1120005])
        for row, expected in zip(examples, [([], []), ([16], [17, 69])], strict=True):
            run = Experiment(**row)
            run.start()
            frames = [run.step() for _ in range(250)]
            for side, ticks in zip(("model", "reference"), expected, strict=True):
                poses = [pose for frame in frames for pose in frame[side]["poses"]]
                gaps = [np.linalg.norm(np.asarray(p["puck"]) - p["passive"][0]) for p in poses]
                contacts = 1 + np.flatnonzero(np.isclose(gaps, 0.30, atol=1e-10, rtol=0))
                np.testing.assert_array_equal(contacts, ticks)

    def test_identical_weights_cannot_see_the_changed_feedback_in_advance(self):
        run = Experiment(model="r12-changing", reference="previous", body="hidden-contact", seed=810021)
        for _ in range(125):
            frame = run.step()
            self.assertEqual(frame["model"], frame["reference"])
        first = run.step()
        correct, old = first["model"], first["reference"]
        for field in ("readings", "firstAction", "prediction", "winChance"):
            self.assertEqual(correct[field], old[field])
        self.assertEqual(correct["poses"][:2], old["poses"][:2])
        self.assertNotEqual(correct["firstReward"], old["firstReward"])
        self.assertNotEqual(correct["action"], old["action"])
        # Both are scored on the new target, regardless of what the ghost sees.
        self.assertEqual(correct["feedback"], run.primary.body.scores[-1])
        self.assertNotEqual(old["feedback"], run.reference.body.scores[-1])
