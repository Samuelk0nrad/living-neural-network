import unittest

import numpy as np

from lab.api import Port
from lab.brains import load
from lab.brains.belief import Belief
from lab.brains.eyes import Eyes
from lab.brains.reflex2 import Reflex2
from lab.brains.steady import Steady
from lab.camera import check_camera
from lab.life import Life, Phase, live
from lab.watch.session import Session
from lab.worlds import DT


class CompositionTests(unittest.TestCase):
    def test_order_and_removal(self):
        stack = load("stack")(1)
        self.assertIsInstance(stack.inner, Eyes)
        reflex = stack.inner.inner.inner  # the connection guard sits below the encoder
        self.assertIsInstance(reflex, Reflex2)
        self.assertIsInstance(reflex.inner, Belief)
        self.assertIsInstance(reflex.inner.inner, Steady)
        bare = load("stack:vision=None,balance=None,estimate=None")(1)
        self.assertIsInstance(bare.inner, Steady)
        with self.assertRaises(ValueError):
            load("stack:core='stack'")(1)
        with self.assertRaisesRegex(ValueError, "vision"):
            load("stack:vision='missing'")(1)

    def test_ablating_every_layer_preserves_core_actions(self):
        def simulate(spec):
            return live(Life("small", (Phase("tracker", 0.02),)), 4, load(spec)(4))

        expected = simulate("steady")
        got = simulate("stack:vision=None,estimate=None,balance=None")
        self.assertFalse(got.error or expected.error)
        np.testing.assert_array_equal(got.valence, expected.valence)
        self.assertEqual(got.stats, expected.stats)

    def test_camera_guard_checks_the_order(self):
        for spec in ("eyes", "senses", "stack", "noise", "tumble", "stack:vision='senses'"):
            check_camera(load(spec)(0))
        for spec in ("planner", "steady", "stack:vision=None", "reflex2:inner='eyes'"):
            with self.assertRaisesRegex(ValueError, "49,152"):
                check_camera(load(spec)(0))

    def test_idle_birth_and_camera_before_any_other_device(self):
        stack = load("stack")(1)
        for _ in range(10):
            self.assertEqual(stack.step({}, 0, DT), {})
        for n in (64, 96, 64):
            stack.attach(Port("video", "sensor", n * n * 3, "image", (n, n, 3)))
            for value in (0, 0, 0.3, 0.6):
                image = np.full(n * n * 3, value)
                self.assertEqual(stack.step({"video": image}, .1, DT), {})
            stack.detach("video")
        self.assertEqual(len(stack.slots), 2)
        self.assertEqual(len(stack.inner.eyes), 2)
        self.assertEqual(sorted(eye.n for eye in stack.inner.eyes.values()), [2, 4])
        stack.attach(Port("motor", "actuator", 2))
        self.assertEqual(stack.step({}, .1, DT)["motor"].shape, (2,))

    def test_new_sensor_and_motor_on_the_same_socket(self):
        stack = load("stack")(2)
        for size in (2, 5, 2):
            stack.attach(Port("plug", "sensor", size))
            stack.step({"plug": np.ones(size)}, 0, DT)
            self.assertEqual(stack.prediction["plug"].shape, (size,))
            stack.attach(Port("plug", "actuator", size))
            self.assertEqual(stack.step({}, 0, DT)["plug"].shape, (size,))
            self.assertNotIn("plug", stack.prediction or {})
            stack.detach("plug")
            self.assertEqual(stack.step({}, 0, DT), {})
        self.assertEqual(len(stack.slots), 4)

    def test_bad_shape_does_not_detach_previous_device(self):
        stack = load("stack")(3)
        stack.attach(Port("wire", "actuator", 2))
        for port in (
            Port("wire", "sensor", 5, "image", (8, 8, 3)),
            Port("wire", "sensor", 49152, "image"),
            Port("wire", "sensor", 49152, "image", (49152,)),
            Port("wire", "sensor", 4096, "audio"),
        ):
            with self.subTest(port=port), self.assertRaises(ValueError):
                stack.attach(port)
        self.assertEqual(stack.step({}, 0, DT)["wire"].shape, (2,))
        bare = load("stack:vision=None")(0)
        with self.assertRaisesRegex(ValueError, "microphone has 4,096"):
            bare.attach(Port("sound", "sensor", 4096, "audio", (2, 2048)))

    def test_socket_names_preserve_actions_and_predictions(self):
        manual = Eyes(4, inner=Reflex2(4, inner=Belief(4, inner=Steady(4))))
        combined = load("stack")(4)
        rng = np.random.default_rng(42)
        ports = [
            Port("sensor", "sensor", 3),
            Port("thrust", "actuator", 2),
            Port("video", "sensor", 32 * 32 * 3, "image", (32, 32, 3)),
            Port("mic", "sensor", 64, "audio", (2, 32)),
        ]
        for count, port in enumerate(ports, 1):
            manual.attach(port)
            combined.attach(port)
            for _ in range(8):
                senses = {p.name: rng.random(p.size) for p in ports[:count] if p.kind == "sensor"}
                feeling = rng.normal()
                expected = manual.step(senses, feeling, DT)
                actual = combined.step(senses, feeling, DT)
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
                self.assertEqual(combined.prediction.keys(), manual.prediction.keys())
                for key in manual.prediction:
                    np.testing.assert_array_equal(combined.prediction[key], manual.prediction[key])

    def test_rejecting_an_oversized_input_preserves_live_brain(self):
        session = Session("steady", "tracker", 2)
        session.tick()
        brain = session.brain
        with self.assertRaisesRegex(ValueError, "camera"):
            session.enter("scene")
        with self.assertRaisesRegex(ValueError, "camera"):
            session.start("planner", 3, "scene")
        self.assertIs(session.brain, brain)
        self.assertEqual(session.body.key, "tracker")
        self.assertEqual(session.ticks, 1)
        session.tick()
        self.assertFalse(session.error)

    def test_switching_bodies_keeps_one_brain_and_restores_wiring(self):
        session = Session("stack", "tracker", 1)
        brain, first = session.brain, session.body
        initial = dict(session.attached)
        for key in ("tracker", "arm", "quad:course='mixed'", "scene", "tracker:ears=True", "tracker"):
            session.enter(key)
            for _ in range(10):
                session.tick()
                self.assertFalse(session.error)
                self.assertEqual(session.body.wiring.faults, 0)
                self.assertTrue(all(np.all(np.abs(x) <= 1) for x in session.actions.values()))
            self.assertIs(session.brain, brain)
        self.assertEqual(session.ticks, 60)
        self.assertIs(session.body, first)
        self.assertEqual(session.attached, initial)

    def test_viewer_replays_benchmark_actions_and_baselines(self):
        for key, phase in (
            ("tracker", Phase("tracker", 0.015)),
            ("quad:course='mixed'", Phase("quad", 0.015, {"course": "mixed"})),
            ("tracker:camera=False,ears=True", Phase("tracker", 0.015, {"camera": False, "ears": True})),
            ("tracker:junk=True", Phase("tracker", 0.015, {"junk": True})),
        ):
            with self.subTest(key=key):
                seed = 4
                viewer = Session("stack", key, seed)
                life = Life("match", (phase,))

                def compare_tick(tick, world, senses, actions, valence):
                    viewer.tick()
                    self.assertFalse(viewer.error)
                    self.assertEqual(viewer.actions.keys(), actions.keys())
                    for port, value in actions.items():
                        np.testing.assert_array_equal(viewer.actions[port], value)
                    self.assertEqual(viewer.valence, valence)

                result = live(life, seed, load("stack")(seed), watch=compare_tick)
                self.assertFalse(result.error)
                for col, policy in enumerate(("expert", "still", "random"), 1):
                    ref = live(life, seed, policy=policy)
                    seen = viewer.body.window[:viewer.ticks, col].astype(np.float32)
                    np.testing.assert_array_equal(seen, ref.valence)
