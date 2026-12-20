import unittest

import numpy as np

from lab.brains import load
from lab.brains.belief import Belief
from lab.brains.eyes import Eyes
from lab.brains.reflex2 import Reflex2
from lab.brains.steady import Steady
from lab.camera import check_camera
from lab.life import Life, Phase, live
from lab.watch.session import Session


class CompositionTests(unittest.TestCase):
    def test_order_and_removal(self):
        stack = load("stack")(1)
        for expected in [Eyes, Reflex2, Belief, Steady]:
            stack = stack.inner
            self.assertIsInstance(stack, expected)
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
