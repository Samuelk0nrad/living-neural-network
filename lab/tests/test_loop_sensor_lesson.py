"""A hidden sensor change affects only readings, starting at its own packet."""

from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.sensor_lesson import apply_sensor

    BODIES = (
        pulse.Shape("base", 12, 1),
        pulse.Shape("hidden", 7, 3),
        pulse.Shape("mechanism", 9, 4),
        pulse.Shape("arm", 17, 3),
        pulse.Shape("flight", 8, 2),
        pulse.Shape("thrust", 15, 5),
        pulse.Shape("cold", 38, 4),
        pulse.Shape("cold_clutter", 38, 4),
    )


@skipUnless(find_spec("torch"), "Torch training only")
class SensorLesson(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2249000)

    def test_matched_lives_change_only_the_drawn_ports_and_route_their_gradients(self):
        source = pulse.generate(BODIES[2], 33, 21, "cpu")
        initial = torch.get_rng_state()
        x = torch.arange(1, 10).float().repeat(66, 1).requires_grad_()
        clocks = following = None
        for kind in ("reverse", "gain", "swap", "steady"):
            rng = torch.Generator().manual_seed(2249001)
            env = apply_sensor(source, kind, gain=1.5, steps=12, paired=True, generator=rng)
            if clocks is None:
                clocks, following = env._switch_at, rng.get_state()
                self.assertTrue(torch.equal(clocks[:33], clocks[33:]))
                self.assertTrue(((3 <= clocks) & (clocks <= 9)).all())
                self.assertGreater(clocks.unique().numel(), 1)
            self.assertTrue(torch.equal(env._switch_at, clocks))
            self.assertTrue(torch.equal(rng.get_state(), following))
            after = env.sense(x, 21)
            self.assertTrue(torch.equal(after[33:], x[33:]))
            if kind == "reverse":
                selected = after != x
                self.assertTrue((selected[:33].sum(1) == 1).all())
                self.assertGreater(selected.any(0).sum(), 1)
                self.assertTrue(torch.equal(after, torch.where(selected, -x, x)))
            elif kind == "gain":
                self.assertTrue(torch.equal(after, torch.where(selected, 1.5 * x, x)))
            elif kind == "swap":
                self.assertTrue(((after[:33] != x[:33]).sum(1) == 2).all())
                self.assertTrue((after[selected] != x[selected]).all())
                self.assertTrue(torch.equal(env.sense(after, 21), x))
            else:
                self.assertTrue(torch.equal(after, x))
            for t in range(22):
                self.assertTrue(torch.equal(env.sense(x, t), torch.where(t < clocks, x, after)))
            # A transposition and a diagonal scaling are each their own transpose.
            weights = x.detach().square()
            (grad,) = torch.autograd.grad(env.sense(x, 6), x, weights)
            self.assertTrue(torch.equal(grad, env.sense(weights, 6)))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_replicated_twins_and_counterfactuals_use_the_observation_time(self):
        for shape in BODIES:
            source = pulse.generate(shape, 3, 7, "cpu")
            for kind in ("swap", "reverse", "gain"):
                with self.subTest(family=shape.family, kind=kind):
                    lesson = apply_sensor(source, kind, at=3, paired=True)
                    initial = torch.get_rng_state()
                    env, ref = pulse.replicate(lesson, 2), pulse.replicate(source, 4)
                    state = env.start()
                    torch.testing.assert_close(state, ref.start(), atol=0, rtol=0)
                    for t in range(7):
                        raw = ref.observe(state, t)
                        expected = lesson.sense(raw[:6], t).repeat(2, 1)
                        self.assertTrue(torch.equal(env.observe(state, t), expected))
                        self.assertTrue(torch.equal(expected[3:6], raw[3:6]))
                        u = env.commands[t]
                        if t == 1:
                            past = tuple(v.clone() for v in state)
                            for branch, horizon in ((u, 1), (-u, 2), (u, 4)):
                                x, r = pulse.consequence(ref, state, branch, t, horizon)
                                truth = pulse.consequence(env, state, branch, t, horizon)
                                torch.testing.assert_close(truth, (env.sense(x, t + horizon), r), atol=0, rtol=0)
                            torch.testing.assert_close(state, past, atol=0, rtol=0)
                        step = env.step(state, u, t)
                        torch.testing.assert_close(step, ref.step(state, u, t), atol=0, rtol=0)
                        state = step[0]
                    self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_clone_reads_its_own_wiring_and_preserves_clean_observation_semantics(self):
        source = pulse.generate(BODIES[0], 5, 6, "cpu")
        source.occlusion.zero_()
        env = apply_sensor(source, "reverse", at=2, paired=True)
        clone = deepcopy(env)
        clone._switch_at.fill_(4)
        self.assertFalse(torch.equal(source.observe(source.start(), 2), source.observe(source.start(), 2, clean=True)))
        for clean in (False, True):
            raw = source.observe(source.start(), 2, clean=clean).repeat(2, 1)
            self.assertTrue(torch.equal(clone.observe(clone.start(), 2, clean=clean), raw))
            self.assertTrue(torch.equal(env.observe(env.start(), 2, clean=clean), raw * env._scale))
        self.assertTrue((env._switch_at == 2).all())

    def test_only_reading_and_delta_change_in_the_boundary_packet(self):
        source = pulse.generate(BODIES[2], 4, 6, "cpu")
        env = apply_sensor(source, "swap", at=3, paired=True)
        net = pulse.Packed([Loop(5)])
        spec = pulse.LessonBatch([pulse.Lesson("plain")], len(env.u), "cpu")
        calls = []
        with net.register_forward_pre_hook(lambda model, packet: calls.append(packet)):
            loss, _ = pulse.control(net, env, spec, steps=6)
        self.assertEqual(len(calls), 6)
        for t, packet in enumerate(calls[:4]):
            self.assertEqual(len(packet), 9)
            for i, value in enumerate(packet):
                if t != 3 or i not in (1, 2):
                    self.assertTrue(torch.equal(value[:4], value[4:]))
        x, dx = calls[3][1:3]
        self.assertFalse(torch.equal(x[:4], x[4:]))
        self.assertTrue(torch.equal(x, env.sense(x[4:].repeat(2, 1), 3)))
        self.assertTrue(torch.equal(dx, x - calls[2][1]))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertGreater(net.mix_weight.grad.abs().sum(), 0)

    def test_one_sensor_swap_is_identity_and_invalid_lessons_do_not_consume_draws(self):
        source = pulse.generate(pulse.Shape("base", 1, 2), 3, 6, "cpu")
        env = apply_sensor(source, "swap")
        x = torch.randn(3, 1)
        self.assertTrue(torch.equal(env.sense(x, 6), x))
        initial = torch.get_rng_state()
        for options in (
            {"kind": "typo"},
            {"gain": -1},
            {"gain": float("nan")},
            {"at": 0},
            {"at": 3, "steps": 3},
            {"steps": 1},
            {"steps": 7},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                apply_sensor(source, **options)
        with self.assertRaises(ValueError):
            apply_sensor(env)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
