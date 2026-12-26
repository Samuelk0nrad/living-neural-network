"""An optimizer boundary must not look like a new body or an extra 80 ms packet."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lab.continual.loop.screen_archive import course

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse, teacher
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.practice_stream import Visit


class Schedule(unittest.TestCase):
    def test_exact_order(self):
        def layout(windows, flags, **options):
            return course(
                ["base", "arm", "flight"],
                windows,
                flags,
                **({"steps": 16, "goals": 32, "augmented": False, "unrelated": False} | options),
            )

        order = layout([1, 2, 4], [False, True, False])
        self.assertEqual(order, ((0, 1, False), (1, 2, True), (2, 4, False)))
        self.assertEqual(layout([], []), tuple((i, 1, True) for i in range(3)))
        for windows in ((2, 2, 1), (1, 0, 4), (True, 1, 1), (1, 2), (1, 2, 4000000000)):
            with self.assertRaises(ValueError):
                layout(windows, [])
        for bad in ({"steps": 11}, {"augmented": True}, {"unrelated": True}):
            with self.assertRaises(ValueError):
                layout([1, 2, 4], [], **bad)
        with self.assertRaises(ValueError):
            layout([], [1, False, False])


@unittest.skipUnless(TORCH, "Optional training checks require PyTorch")
class Windows(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5014601)
        self.model = Loop(8, attention=True, change=40)
        self.shapes = (pulse.Shape("cold", 12, 4), pulse.Shape("cold_clutter", 38, 4), study.FLIGHT, study.LINKS)

    def test_seams_match_actual_full_tape_including_previous_packet_and_queue(self):
        for shape in self.shapes:
            with self.subTest(family=shape.family):
                self.compare(shape)

    def test_sudden_wiring_changes_keep_their_time_and_pending_command(self):
        for shape in self.shapes:
            for event in ("motor-reverse", "sensor-swap"):
                with self.subTest(family=shape.family, event=event):
                    self.compare(shape, event)

    def compare(self, shape, event="none"):
        n = 8
        lessons = (pulse.Lesson("ordinary"), pulse.Lesson("jitter", jitter=0.25))
        spec = pulse.LessonBatch(lessons, n, "cpu")
        cfg = study.Study(seed=1, batch=n, steps=8, event=event)
        full = study.training_world(cfg, shape, 24, "cpu", windows=3)
        if event != "none":
            full._switch_at[:, 0] = torch.tensor([7, 8, 9, 17] * 2)
        if shape.family == "flight":
            full.switch[:4, 0] = torch.tensor([7.0, 8.0, 9.0, 17.0])
        if shape.family == "arm":
            full.change[:4, 0] = torch.tensor([7.0, 8.0, 9.0, 17.0])
        rows = []

        def observe(net, packet, output):
            rows.append(tuple(x.detach().clone() for x in (*packet, *output)))

        net = pulse.Packed([self.model] * 2)
        visit = Visit(full, net, 8, 3)
        with net.register_forward_hook(observe):
            _, all_stats = pulse.control(net, full, spec, steps=24)
            expected = rows.copy()
            rows.clear()
            measured = []
            for j in range(3):
                drawn = full if not j else study.training_world(cfg, shape, 24, "cpu", windows=3)
                source = visit.window(drawn)
                loss, stats = pulse.control(net, source, spec, steps=8, visit=visit)
                measured.append(stats)
                # Replaying a second window after backward must have a detached history.
                net.zero_grad()
                loss.backward()
                self.assertTrue(all(not x.requires_grad for x in visit.carry))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertEqual(len(rows), 24)
            torch.testing.assert_close(rows, expected, rtol=0, atol=0)
            for column in (0, 2, 3):
                torch.testing.assert_close(torch.stack(measured).mean(0)[:, column], all_stats[:, column])
            rows.clear()
            pulse.control(net, visit.window(full), spec, steps=8, visit=visit)
            torch.testing.assert_close(rows, expected[:8], rtol=0, atol=0)
            visit.reset()
            self.assertEqual(visit.age.item(), 0)

    def test_changes_in_the_next_window_cannot_affect_this_update(self):
        full = pulse.generate(study.LINKS, 4, 19, "cpu")
        full.after.fill_(-1)
        spec = pulse.LessonBatch([pulse.Lesson("probe", refresh=0.1, twin=0.5, effect=1)], 4, "cpu")

        def gradients(switch, horizon, ticks, restart=False):
            full.change.fill_(switch)
            net = pulse.Packed([self.model])
            visit = Visit(full, net, 8, 2, restart=restart)
            loss, stats = pulse.control(
                net, visit.window(full), spec, steps=8, refresh_horizon=horizon, held_ticks=ticks, visit=visit
            )
            loss.backward()
            return (stats, visit.carry, tuple(p.grad for p in net.parameters()))

        for h, ticks in ((4, ()), (1, (1, 4))):
            torch.testing.assert_close(gradients(-1, h, ticks), gradients(9, h, ticks), rtol=0, atol=0)
            torch.testing.assert_close(gradients(-1, h, ticks, True), gradients(9, h, ticks, True), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            gradients(9, 6, ())

    def test_restart_control_keeps_the_goal_in_effect(self):
        full = pulse.generate(study.FLIGHT, 4, 24, "cpu")
        full.switch[:, 0] = torch.tensor([-1.0, 5.0, 8.0, 17.0])
        net = pulse.Packed([self.model])
        visit = Visit(full, net, 8, 3, restart=True)
        visit.window(full)
        visit.age.fill_(1)
        second = visit.window(full)
        self.assertEqual(second.switch.flatten().tolist(), [-9, -3, 0, 9])
        expected = full.goal.clone()
        expected[1] = full.other[1]
        torch.testing.assert_close(second.start()[5], expected)

    def test_bodies_share_weights_with_labels_only_on_selected_updates(self):
        cfg = study.Study(
            seed=5014602,
            pre=0,
            goals=8,
            batch=4,
            steps=8,
            width=8,
            factored=True,
            shapes=(study.BASIC, self.shapes[0], study.LINKS),
            windows=(1, 2, 1),
            coached=(False, True, False),
            teacher_horizon=4,
            teacher_stride=2,
            lessons=(pulse.Lesson("control"), pulse.Lesson("fade", teacher=1, fade_teacher=0.5, refresh=0.1)),
        )
        with TemporaryDirectory() as root:
            with patch.object(teacher, "target", wraps=teacher.target) as teach:
                study.run(cfg, root + "/sessions", report=4)
            self.assertEqual(teach.call_count, 4)
            study.load(root + "/sessions", "control")
        for bad in (
            {"windows": (2, 1, 1)},
            {"restart_windows": True, "event": "motor-swap"},
            {"windows": (), "restart_windows": True},
            {"extra_readings": (3, 1, 0)},
        ):
            with self.assertRaises(ValueError):
                replace(cfg, **bad)

    def test_cloned_teaching_queries_preserve_the_clock(self):
        cfg = study.Study(seed=1, batch=4, steps=8, event="motor-reverse")
        full = study.training_world(cfg, self.shapes[0], 24, "cpu", windows=3)
        self.assertTrue(((full._switch_at >= 6) & (full._switch_at <= 18)).all())
        full._switch_at[:, 0] = torch.tensor([5, 9, 5, 9])
        net = pulse.Packed([self.model])
        spec = pulse.LessonBatch([pulse.Lesson("test", teacher=1)], 4, "cpu")
        control = {"steps": 12, "teacher_stride": 3, "teacher_horizon": 4}
        with patch.object(teacher, "target", wraps=teacher.target) as teach:
            fast, _ = pulse.control(net, full, spec, **control)
            self.assertEqual(teach.call_count, 1)
            full.query_batch = None
            slow, _ = pulse.control(net, full, spec, **control)
            self.assertEqual(teach.call_count, 4)
        torch.testing.assert_close(fast, slow)
        torch.testing.assert_close(
            torch.autograd.grad(fast, tuple(net.parameters())), torch.autograd.grad(slow, tuple(net.parameters()))
        )

    def test_restart_control_advances_only_the_tape(self):
        cfg = study.Study(
            seed=6015400,
            pre=0,
            batch=4,
            goals=3,
            steps=8,
            width=8,
            shapes=(self.shapes[0],),
            windows=(3,),
            restart_windows=True,
            lessons=(pulse.Lesson("test"),),
        )
        net = pulse.Packed([self.model])
        spec = pulse.LessonBatch(cfg.lessons, cfg.batch, "cpu")
        update = study.Update(net, cfg, spec, cfg.shapes[0], False, False, windows=3)
        full = pulse.generate(cfg.shapes[0], cfg.batch, 24, "cpu")
        noise, history = [], []

        def watch(net, args, output):
            history.append(args[0].detach().clone())
            noise.append(args[6].detach().clone())

        with patch.object(study, "training_world", return_value=full), net.register_forward_hook(watch):
            for _ in range(4):
                update()
        for j in (0, 1, 2, 3):
            torch.testing.assert_close(history[8 * j], history[0], atol=0, rtol=0)
            torch.testing.assert_close(noise[8 * j], full.noise[8 * (j % 3)], atol=0, rtol=0)
