"""Check paired episode streams, both force directions and the saved development screen."""

import json
from copy import deepcopy
from functools import partial
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import latency_training, rank_training, reached_branches
from lab.continual import unstable_training as study
from lab.continual.data import SHAPES
from lab.continual.worlds import FAMILIES, Batch
from lab.worlds.base import DT


class UnstableTrainingTests(TestCase):
    def make(self, case, slot=0, layout=2, count=16):
        rng = np.random.default_rng([340, 30, layout, slot])
        sensors, motors = SHAPES[layout]
        delay = np.tile([0, 2], count // 2)
        factory = Batch if case is None else partial(study.FieldBatch, case=case)
        world = factory(
            rng,
            count,
            family=FAMILIES[slot],
            sensors=sensors,
            motors=motors,
            ticks=4,
            delay_ticks=delay,
        )
        return world, rng

    def test_stratified_draws_preserve_the_mechanism_and_command_stream(self):
        for slot in range(len(FAMILIES)):
            normal, rng = self.make(None, slot)
            commands = rng.uniform(-1, 1, (32, normal.count, normal.motors))
            half, _ = self.make("hill-half", slot)
            for case, (fraction, multiplier) in study.CASES.items():
                world, gen = self.make(case, slot)
                np.testing.assert_array_equal(gen.uniform(-1, 1, commands.shape), commands)
                for name in (
                    "_x",
                    "_v",
                    "_goal",
                    "_gain",
                    "_response",
                    "_drag",
                    "_bounce",
                    "_gravity",
                    "_inverse_mass",
                    "_axes",
                    "_channels",
                    "_sign",
                    "_extras",
                    "_delay",
                    "_pending",
                    "observation",
                ):
                    np.testing.assert_array_equal(getattr(world, name), getattr(normal, name))
                np.testing.assert_array_equal(world.axis, half.axis)
                np.testing.assert_array_equal(world.slope, half.slope)
                self.assertFalse(np.any(world.active & ~half.active))
                for delay in [0, 2]:
                    ids = world._delay[:, 0] == delay
                    self.assertEqual(world.active[ids].sum(), ids.sum() * fraction)
                np.testing.assert_array_equal(world.gradient, multiplier * world.slope * world.active[:, None])

    def test_local_force_is_bounded_directional_and_sign_reversed(self):
        hill, _ = self.make("hill-half")
        well, _ = self.make("well-half")
        steep, _ = self.make("steep-hill")
        orthogonal = hill.axis[:, ::-1] * [-1, 1]
        for body in (hill, well, steep):
            np.testing.assert_array_equal(body.acceleration(), 0)
            np.testing.assert_allclose(np.linalg.norm(body.axis, axis=1), 1.0)
            body._x[0] += 0.3 * orthogonal
            np.testing.assert_allclose(body.acceleration(), 0, atol=1e-13)
            body._x[0] += study.WIDTH * body.axis
        peak = hill.gradient * study.WIDTH * np.exp(-0.5)
        np.testing.assert_allclose(hill.acceleration(), peak * hill.axis, atol=1e-13)
        np.testing.assert_allclose(well.acceleration(), -hill.acceleration())
        np.testing.assert_allclose(steep.acceleration(), 3 * hill.acceleration())
        hill._x[0] += 5 * study.WIDTH * hill.axis
        self.assertLess(float(np.max(abs(hill.acceleration()))), 1e-5)

    def test_extra_kick_precedes_the_existing_damped_step(self):
        for j in range(len(FAMILIES)):
            world, _ = self.make("steep-hill", j)
            reference, _ = self.make(None, j)
            world._x[0] += 0.06 * world.axis
            reference._x[:] = world._x
            reference._v[0] += DT * world.acceleration()
            requested = np.full((world.count, 2), 0.25)
            world._tick(requested)
            reference._tick(requested)
            for attr in ("_x", "_v", "_drive"):
                np.testing.assert_array_equal(getattr(world, attr), getattr(reference, attr))

    def test_forks_share_fields_queued_commands_and_unchanged_ordinary_rows(self):
        for slot in range(len(FAMILIES)):
            body, _ = self.make("steep-hill", slot)
            opts = {"zero": True, "ticks": 4, "delay_ticks": body._delay[:, 0]}
            regular = rank_training.collect(340, 2, slot, body.count, **opts)
            factory = partial(study.FieldBatch, case="steep-hill")
            measured = rank_training.collect(340, 2, slot, body.count, batch_factory=factory, **opts)
            for a, b in zip(regular, measured, strict=True):
                np.testing.assert_array_equal(a[~body.active], b[~body.active])
            readings, commands, endpoints = measured
            np.testing.assert_array_equal(commands, regular[1])
            np.testing.assert_array_equal(readings[:, 0], regular[0][:, 0])
            self.assertFalse(np.array_equal(readings[body.active], regular[0][body.active]))
            for t, action in enumerate(commands.swapaxes(0, 1)):
                if t in rank_training.PREFIXES:
                    expected = []
                    for held in (action, np.zeros_like(action)):
                        branch = deepcopy(body)
                        for _ in range(2):
                            branch.step(held)
                            expected.append(branch.observation)
                    np.testing.assert_array_equal(
                        endpoints[:, t // rank_training.STRIDE],
                        np.stack(expected, axis=1),
                    )
                body.step(action)
                np.testing.assert_array_equal(body.observation, readings[:, t + 1])

    def test_reached_goal_sampling_preserves_the_unaffected_training_rows(self):
        delay = latency_training.delays(340, 2, 64, "ends")
        active = []

        def observe_draws(*args, **kwargs):
            body = study.FieldBatch(*args, **kwargs, case="hill-quarter")
            active.append(body.active)
            return body

        opts = {"variant": "future", "ticks": 4, "delay_ticks": delay}
        normal = reached_branches.labelled(340, 2, 64, 8, **opts)
        altered = reached_branches.labelled(340, 2, 64, 8, batch_factory=observe_draws, **opts)
        ordinary = ~np.concatenate(active)
        self.assertEqual(ordinary.sum(), 48)
        np.testing.assert_array_equal(normal[1], altered[1])
        for a, b in zip(normal, altered, strict=True):
            np.testing.assert_array_equal(a[ordinary], b[ordinary])

    def test_control_weights_and_updates_are_identical(self):
        opts = {"episodes": 128, "epochs": 1}
        reference, expected = latency_training.fit(340, "ends", ticks=4, **opts)
        fitted, updates = study.fit(340, "base", **opts)
        self.assertEqual(updates, expected)
        self.assertEqual(updates, 32)
        for actual, old in zip(fitted.weights, reference.weights, strict=True):
            self.assertEqual(actual.tobytes(), old.tobytes())
        with patch.object(latency_training, "fit", side_effect=AssertionError):
            for init, case in ((339, "base"), (346, "base"), (340, "missing")):
                with self.assertRaises(ValueError):
                    study.fit(init, case)

    def test_perturbation_preserves_the_field_and_the_in_flight_command(self):
        body, rng = self.make("hill-half", slot=1)
        body.step(rng.uniform(-1, 1, (body.count, body.motors)))
        shifted = study.displaced(body)
        np.testing.assert_array_equal(body.origin, shifted.origin)
        np.testing.assert_array_equal(body._v, shifted._v)
        np.testing.assert_array_equal(body._pending, shifted._pending)
        np.testing.assert_array_equal(body._drive, shifted._drive)
        np.testing.assert_allclose(study.separation(body, shifted), 1.0, atol=1e-10)
        for a, b in zip(body._edges, shifted._edges, strict=True):
            np.testing.assert_array_equal(a[2], b[2])
        self.assertFalse(np.array_equal(shifted.observation, body.observation))

    def test_nearby_world_diagnostic_and_saved_conditions(self):
        ordinary = study.mechanics(340, "base", episodes=128)
        steep = study.mechanics(340, "steep-hill", episodes=128)
        self.assertEqual(steep["changed"], 64)
        self.assertGreater(steep["growing"], ordinary["growing"])
        self.assertEqual(len(steep["fork_growth"]), len(rank_training.PREFIXES))
        self.assertGreater(sum(steep["fork_growth"]), sum(ordinary["fork_growth"]))
        self.assertGreater(sum(steep["inside"]), 0)
        self.assertEqual(sum(ordinary["inside"]), 0)
        data = json.loads(study.OUTPUT.read_text())
        stats = study.summarize(data)
        for scores in stats.values():
            self.assertEqual(len(scores["main"]), len(study.selection.INITS))
            self.assertEqual(len(scores["trials_failures"]), 3)
            np.testing.assert_allclose(scores["combined"], (scores["main"] + scores["delayed"]) / 2)
            for field in ("main", "delayed"):
                prefix = "delay_" if field == "delayed" else ""
                body_means = np.stack([scores[prefix + body] for body in study.screen.BODIES])
                np.testing.assert_allclose(body_means.mean(axis=0), scores[field])
        data["runs"][0]["delayed"][0]["proposals"] += 2
        with self.assertRaises(ValueError):
            study.summarize(data)
