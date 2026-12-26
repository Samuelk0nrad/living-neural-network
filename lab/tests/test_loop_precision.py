"""The physical intervention stays hidden, and the score control stays out of the motor gradient."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class Precision(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(3661)

    def test_comparison_compresses_two_sides_independently_and_preserves_a_zero(self):
        def rnd():
            return torch.randn(15, 6, dtype=torch.float64)

        left, right, a, b = [rnd() for _ in range(4)]
        b[4] = a[4]
        left[4] = right[4]
        readings = [pulse.Lesson("base", effect=1)]
        for curve in (8, 32):
            readings.append(pulse.Lesson(f"curve_{curve}", effect=1, compress=curve, exchange=curve == 32))
        spec = pulse.LessonBatch(readings, 5, "cpu")
        a.requires_grad_(True)
        y = pulse.signed_error(a, b, left, right, spec.exchange, spec.relative, 3, spec.curve)
        reference = []
        for i, lesson in enumerate(readings):
            rows = slice(i * 5, i * 5 + 5)
            predicted = (a - b)[rows]
            observed = 5 * (left - right)[rows]
            if lesson.exchange:
                observed = observed.roll(1, 0)
            if lesson.compress:
                predicted = (predicted * lesson.compress).asinh() / 8
                observed = (observed * lesson.compress).asinh() / 8
            reference.append((predicted - observed).square().mean())
        torch.testing.assert_close(y, torch.stack(reference))
        y.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(torch.count_nonzero(a.grad[4]).item(), 0)
        fair = pulse.signed_error(
            5 * left, 5 * right, left, right, torch.zeros_like(spec.exchange), spec.relative, 3, spec.curve
        )
        torch.testing.assert_close(fair, torch.zeros_like(fair), atol=1e-22, rtol=0)

    def test_read_control_changes_only_forecast_gradients_before_clipping(self):
        for couple in (True, False):
            with self.subTest(coupled=couple):
                baseline = replace(study.PRECISION[3], couple=couple)
                lessons = (
                    replace(baseline, name="base", refresh=0),
                    replace(baseline, name="probe", read_only=True),
                    baseline,
                )
                env = pulse.generate(study.LINKS, 5, 8, "cpu")
                net = pulse.Packed([Loop(13, attention=True, change=40)] * 3)
                spec = pulse.LessonBatch(lessons, 5, "cpu")
                loss, rows = pulse.control(net, env, spec, steps=8)
                loss.backward()
                torch.testing.assert_close(rows, rows[:1].expand_as(rows))
                for p in (net.mix_weight, net.mix_bias):
                    torch.testing.assert_close(p.grad[0], p.grad[1])
                    self.assertGreater(torch.linalg.vector_norm(p.grad[2] - p.grad[0]).item(), 1e-6)
                for p in (net.read_weight, net.read_bias):
                    torch.testing.assert_close(p.grad[0, [0, 4, 5, 6, 7]], p.grad[1, [0, 4, 5, 6, 7]])
                    torch.testing.assert_close(p.grad[1, 1:4], p.grad[2, 1:4])
                self.assertGreater(torch.linalg.vector_norm(net.read_weight.grad[1, 1]).item(), 1e-6)

    def test_changes_share_a_tape_and_twin_regardless_of_condition(self):
        cfg = study.Study(seed=1755, batch=6, steps=8)
        for family in ("sensor", "motor"):
            for body in study.FAMILIES.values():
                checks = []
                for event in study.EVENTS:
                    if not event.startswith(family + "-"):
                        continue
                    torch.random.default_generator.manual_seed(2196)
                    world = study.training_world(replace(cfg, event=event), body, 11, "cpu")
                    stamp = torch.rand(3)
                    self.assertEqual(len(world.u), 6)
                    self.assertTrue(torch.equal(world.commands[:, :3], world.commands[:, 3:]))
                    state = world.start()
                    samples = []
                    for t in range(8):
                        state, reward = world.step(state, world.commands[t], t)
                        samples.append(torch.cat((world.observe(state, t + 1), reward), 1)[3:])
                    checks.append((stamp, torch.stack(samples)))
                for pair in checks[1:]:
                    torch.testing.assert_close(pair, checks[0], atol=0, rtol=0)

    def test_unknown_events_and_ambiguous_controls_fail(self):
        for kw in ({"event": "visible"}, {"event": "motor-swap", "batch": 3}):
            with self.assertRaises(ValueError):
                study.Study(seed=456, **kw)
        for kw in ({"read_only": True}, {"compress": 8}, {"compress": -1, "effect": 1}):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", **kw)

    def test_partial_run_preserves_the_full_learning_schedule(self):
        full = study.Study(seed=19144, goals=1024)
        warm = replace(full, ramp=64)
        early = replace(warm, goals=64, schedule=1024)
        for j in range(64):
            self.assertEqual(study.goal_rate(warm, j), study.goal_rate(early, j))
            self.assertAlmostEqual(study.goal_rate(early, j) / study.goal_rate(full, j), 0.1 + 0.9 * j / 63)
        for j in (63, 64, 1023):
            self.assertEqual(study.goal_rate(warm, j), study.goal_rate(full, j))
        for kw in ({"schedule": 64}, {"ramp": 1}, {"ramp": 1025}, {"ramp": -2}, {"ramp": False}):
            with self.assertRaises(ValueError):
                replace(full, **kw)

    def test_twin_pretraining_matches_alternate_proposals_and_random_patterns(self):
        for pattern in ("white", "mixed", "balanced", "renew"):
            cfg = study.Study(seed=2475, batch=6, steps=8, event="motor-steady", pattern=pattern)
            env = study.training_world(cfg, study.LINKS, 10, "cpu")
            net = pulse.Packed([Loop(5, attention=True, change=40)])
            spec = pulse.LessonBatch((pulse.LESSONS[4],), 6, "cpu")
            with patch.object(pulse, "shared_queries", wraps=pulse.shared_queries) as calls:
                pulse.pretrain(net, env, spec, steps=8, twins=True, pattern=pattern)
            self.assertEqual(len(calls.call_args_list), 2)
            for call in calls.call_args_list:
                for t in (call.args[6], call.args[7]):
                    self.assertTrue(torch.equal(t[:3], t[3:]))
