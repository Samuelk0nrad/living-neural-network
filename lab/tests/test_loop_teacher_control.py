"""On-policy training targets must not become an action or a privileged model input."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse, teacher
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.factor_training import Factored


@skipUnless(TORCH, "Training checks require torch")
class OnPolicy(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5013280)
        self.model = Loop(8, attention=True, change=40)

    def test_validate_optional_settings(self):
        for bad in (-0.1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", teacher=bad)
        for option in ({"jitter": 1.01}, {"rotate_teacher": True}, {"teacher": 1, "center_teacher": 1}):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", **option)
        with self.assertRaises(ValueError):
            study.Study(seed=1, steps=20, lessons=(pulse.Lesson("short", teacher=1),))
        with self.assertRaises(ValueError):
            study.Study(seed=1, teacher_stride=False)
        for v in (0, 0.1, True):
            with self.assertRaises(ValueError):
                study.Study(seed=2, teacher_iterations=v)
        for weight, fade in ((0, 0.5), (1, -0.5), (1, 1.01)):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", teacher=weight, fade_teacher=fade)

    def test_teaching_taper_keeps_control_and_respects_the_untruncated_schedule(self):
        lessons = (
            pulse.Lesson("off"),
            pulse.Lesson("fixed", teacher=1),
            pulse.Lesson("early", teacher=2, fade_teacher=0.5),
        )
        cfg = study.Study(seed=1, steps=32, lessons=lessons, goals=24, schedule=64)
        self.assertEqual(study.coaching(cfg, 0), (0, 1, 2))
        self.assertEqual(study.coaching(cfg, 16), (0, 1, 1))
        self.assertEqual(study.coaching(replace(cfg, goals=64), 16), (0, 1, 1))
        self.assertEqual(study.coaching(replace(cfg, goals=64), 32), (0, 1, 0))

    def test_live_trajectories_and_untaught_gradients_are_untouched(self):
        for family in ("cold", "base", "arm", "flight"):
            source = pulse.generate(study.FAMILIES[family], 4, 12, "cpu")
            zero = pulse.Lesson("normal", prefix=0.25, refresh=0.05, effect=1)
            rng = torch.get_rng_state()

            def run(other, source=source, rng=rng, zero=zero):
                net = Factored([self.model, self.model])
                spec = pulse.LessonBatch([zero, other], 4, "cpu")
                loss, rows = pulse.control(net, source, spec, steps=12, teacher_stride=4, teacher_horizon=4)
                loss.backward()
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                return rows, [p.grad for p in net.parameters()]

            baseline, grads = run(replace(zero, name="base"))
            rows, new = run(replace(zero, name="plus", teacher=1))
            torch.testing.assert_close(rows, baseline, atol=0, rtol=0)
            for before, after in zip(grads, new, strict=True):
                torch.testing.assert_close(before[0], after[0], atol=0, rtol=0)
                self.assertTrue(torch.isfinite(after).all())
            self.assertTrue(any(not torch.equal(p[1], q[1]) for p, q in zip(grads, new, strict=True)))

    def test_joining_stationary_queries_respects_fits_and_time(self):
        source = pulse.generate(pulse.Shape("cold", 12, 4), 4, 20, "cpu")
        group = [
            pulse.Lesson("base", teacher=1),
            pulse.Lesson("swap", teacher=1, rotate_teacher=True),
            pulse.Lesson("center", teacher=1, center_teacher=True, jitter=0.25),
        ]
        spec = pulse.LessonBatch(group, 4, "cpu")

        def run():
            net = pulse.Packed([self.model] * len(group))
            loss, rows = pulse.control(
                net, source, spec, steps=20, teacher_stride=4, teacher_horizon=6, teacher_iterations=2
            )
            loss.backward()
            return loss.detach(), rows, [p.grad for p in net.parameters()]

        with patch.object(teacher, "target", wraps=teacher.target) as call:
            fast = run()
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[0].u.shape, (36, 4))
            self.assertEqual(call.call_args.kwargs["iterations"], 2)
            self.assertFalse(any(x.requires_grad for x in call.call_args.args[1]))
        with (
            patch.object(source, "stationary_steps", False),
            patch.object(teacher, "target", wraps=teacher.target) as call,
        ):
            slow = run()
            self.assertEqual([x.args[2] for x in call.call_args_list], [3, 7, 11])
        torch.testing.assert_close(fast, slow, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(fast[1][0], fast[1][1])
        self.assertFalse(torch.equal(fast[1][0], fast[1][2]))

    def test_teacher_cannot_reset_an_actuator_switch(self):
        from lab.continual.loop.actuator_lesson import apply_strength
        from lab.continual.loop.dense_lesson import apply_dense

        source = pulse.generate(pulse.Shape("cold", 12, 4), 4, 20, "cpu")
        changed = apply_strength(source, "reverse", at=4)
        for env in (changed, apply_dense(changed, (0, 0, 2), generator=torch.Generator().manual_seed(49))):
            self.assertFalse(env.stationary_steps)
            net = pulse.Packed([self.model])
            spec = pulse.LessonBatch([pulse.Lesson("check", teacher=0.1)], 4, "cpu")
            with patch.object(teacher, "target", wraps=teacher.target) as call:
                loss, _ = pulse.control(net, env, spec, steps=12, teacher_stride=4, teacher_horizon=4)
                loss.backward()
                # The two questions begin one packet before and three after the event.
                self.assertEqual([x.args[2] for x in call.call_args_list], [0])
                batch = call.call_args.args[0]
                self.assertEqual(batch._switch_at.flatten().tolist(), [1] * 4 + [-3] * 4)
                signal = torch.ones_like(batch.u)
                self.assertTrue(torch.equal(batch.transmit(signal, 0)[:4], signal[:4]))
                self.assertEqual((batch.transmit(signal, 0)[4:] < 0).sum().item(), 4)
                self.assertEqual((batch.transmit(signal, 1) < 0).sum().item(), 8)

    def test_rotation_and_centering_are_in_command_space(self):
        source = pulse.generate(study.LINKS, 2, 8, "cpu")
        env = pulse.replicate(source, 3)
        spec = pulse.LessonBatch(
            [
                pulse.Lesson("keep", teacher=1),
                pulse.Lesson("swap", teacher=1, rotate_teacher=True),
                pulse.Lesson("center", teacher=1, center_teacher=True),
            ],
            2,
            "cpu",
        )
        truth = torch.tensor([0.1, 0.2, -0.3, -0.4]).expand(6, -1)
        output = (truth + 0.25).requires_grad_()
        with patch.object(teacher, "target", return_value=truth):
            err = pulse._teach_commands(env, [(0, env.start(), output)], spec, 4)
        torch.testing.assert_close(err[0], torch.tensor(0.25**2))
        torch.testing.assert_close(err[1], (output - truth.roll(1, -1)).square().mean())
        torch.testing.assert_close(err[2], torch.tensor(0.0))
        err.sum().backward()
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_downtime_is_masked_in_training_only(self):
        source = pulse.generate(pulse.Shape("cold", 12, 4), 4, 8, "cpu")
        spec = pulse.LessonBatch([pulse.Lesson("yes", teacher=1)], 4, "cpu")
        w = source.start()
        p = torch.ones_like(source.u).requires_grad_()
        with (
            patch.object(teacher, "target", return_value=torch.zeros_like(p)),
            patch.object(source, "packet_active", return_value=torch.tensor([False, True, False, False])),
        ):
            error = pulse._teach_commands(source, [(0, w, p)], spec, 4)
        torch.testing.assert_close(error, torch.ones_like(error))
        error.backward()
        self.assertEqual(p.grad.abs().sum(-1).tolist(), [0.0, 2.0, 0.0, 0.0])
