"""The lookahead is a training label. Acting still takes one physical step."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study, pulse, pulse_displacement, pulse_eval
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class Held(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2400003)
        self.net = pulse.Packed([Loop(5, attention=True, change=40)])
        self.lesson = pulse.Lesson("motion", effect=1, relative=1, twin=0.5, refresh=0.1)
        self.spec = pulse.LessonBatch([self.lesson], 3, "cpu")

    def test_paired_held_truth_is_detached_and_has_no_effect_on_actions(self):
        for shape in (*local_study.DEFAULT, local_study.ROTOR, local_study.MECHANISM, local_study.FAMILIES["station"]):
            env = pulse.generate(shape, 3, 15, "cpu")
            calls = []
            fork = pulse.consequence

            def check(source, state, command, t, horizon, calls=calls, fork=fork):
                self.assertFalse(command.requires_grad)
                result = fork(source, state, command, t, horizon)
                self.assertFalse(any(x.requires_grad for x in result))
                calls.append((id(state), t, horizon))
                return result

            original, first = pulse.control(self.net, env, self.spec, steps=8)
            with self.subTest(family=shape.family), patch.object(pulse, "consequence", side_effect=check):
                cost, second = pulse.control(self.net, env, self.spec, steps=8, refresh_horizon=8)
                self.assertEqual([(t, h) for _, t, h in calls], [(3, 8)] * 2 + [(7, 8)] * 2)
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(calls[2], calls[3])
                torch.testing.assert_close(first, second, rtol=0, atol=0)
                self.assertNotEqual(float(original.detach()), float(cost.detach()))
                cost.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters() if p.grad is not None))
                self.net.zero_grad()

    def test_matching_true_effects_and_query_timing(self):
        for shape in (local_study.LINKS, local_study.FLIGHT, pulse.Shape("thrust", 14, 4)):
            with self.subTest(family=shape.family):
                opts = {"batch": 3, "seed": 2400013, "history": 3, "horizon": 8, "tape_steps": 11}
                long = pulse_displacement.evaluate(self.net, (self.lesson,), shape=shape, fit=17, **opts)
                paired = pulse_eval.evaluate(self.net, (self.lesson,), shapes=(shape,), **opts)
                got = long["by_lesson"]["motion"]["all"]
                for key, value in paired["by_lesson"]["motion"]["single"].items():
                    self.assertEqual(got[key], value)
                self.assertEqual(long["protocol"]["horizon"], 8)
                short = pulse_displacement.evaluate(
                    self.net, (self.lesson,), shape=shape, fit=17, **(opts | {"horizon": 1})
                )
                early = short["by_lesson"]["motion"]["all"]
                self.assertEqual(early["predicted_rms"], got["predicted_rms"])
                self.assertNotEqual(early["actual_rms"], got["actual_rms"])

    def test_tape_limits_and_no_auxiliary_learning(self):
        env = pulse.generate(local_study.LINKS, 3, 11, "cpu")
        for value in (0, 9, 0.1, True):
            with self.assertRaises(ValueError):
                pulse.control(self.net, env, self.spec, steps=4, refresh_horizon=value)
        with self.assertRaises(ValueError):
            local_study.Study(seed=1, tape_extra=6, refresh_horizon=8)
        with self.assertRaises(ValueError):
            pulse_displacement.evaluate(
                self.net,
                (self.lesson,),
                shape=local_study.LINKS,
                seed=1,
                fit=3,
                batch=3,
                history=4,
                tape_steps=11,
                horizon=8,
            )
        control = pulse.LessonBatch([pulse.Lesson("ordinary")], 3, "cpu")
        early = pulse.control(self.net, env, control, steps=4)
        later = pulse.control(self.net, env, control, steps=4, refresh_horizon=8)
        torch.testing.assert_close(early, later, rtol=0, atol=0)
