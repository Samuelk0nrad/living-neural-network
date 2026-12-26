"""Training-only signal changes preserve the original integrators and packet interface."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop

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
class ActuatorLesson(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2235000)

    def test_matched_clocks_and_balanced_gains_even_when_lookahead_extends_the_tape(self):
        source = pulse.generate(BODIES[2], 64, 21, "cpu")
        initial = torch.get_rng_state()
        next_states = []

        def lesson(kind, scope="single"):
            rng = torch.Generator().manual_seed(2235001)
            env = apply_strength(source, kind, generator=rng, steps=12, paired=True, scope=scope)
            next_states.append(rng.get_state())
            return env

        balanced, fixed = lesson("balanced"), lesson("fixed")
        self.assertEqual(len(balanced.u), 128)
        u = torch.ones_like(balanced.u)
        before, after = balanced.transmit(u, 0), balanced.transmit(u, 20)
        self.assertTrue(torch.equal(before[:64], after[64:]))
        self.assertTrue(torch.equal(before[64:], after[:64]))
        self.assertTrue(torch.equal(before[64:], u[64:]))
        self.assertTrue(((before[:64] == 0.25).sum(1) == 1).all())
        clocks = balanced._switch_at
        self.assertTrue(torch.equal(clocks[:64], clocks[64:]))
        self.assertTrue(((3 <= clocks) & (clocks <= 9)).all())
        self.assertGreater(len(clocks.unique()), 1)
        for t in range(21):
            self.assertTrue(torch.equal(balanced.transmit(u, t), torch.where(t < clocks, before, after)))
            self.assertTrue(torch.equal(fixed.transmit(u, t), before))

        for kind in ("steady", "strength", "reverse", "swap"):
            for scope in ("single", "mixed", "all"):
                env = lesson(kind, scope)
                self.assertTrue(torch.equal(env._switch_at, clocks))
                signal = env.transmit(u, 20)
                self.assertTrue(torch.equal(signal[64:], u[64:]))
                if kind in ("strength", "reverse"):
                    impact = signal[:64] != 1
                    counts = impact.sum(1).unique().tolist()
                    self.assertEqual(counts, {"single": [1], "mixed": [1, 4], "all": [4]}[scope])
                    self.assertTrue((signal[:64][impact] == (0.25 if kind == "strength" else -1)).all())
        self.assertTrue(all(torch.equal(next_states[0], state) for state in next_states))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_swaps_are_involutions_and_leave_one_motor_bodies_unchanged(self):
        for shape in BODIES:
            source = pulse.generate(shape, 5, 6, "cpu")
            env = apply_strength(source, "swap", at=3, paired=True)
            u = torch.arange(shape.motors).expand_as(env.u).float()
            self.assertTrue(torch.equal(env.transmit(u, 2), u))
            v = env.transmit(u, 3)
            self.assertTrue(torch.equal(env.transmit(v, 4), u))
            self.assertTrue(torch.equal(v[5:], u[5:]))
            self.assertTrue(((v[:5] != u[:5]).sum(1) == (2 if shape.motors > 1 else 0)).all())

    def test_replication_and_counterfactual_steps_match_manual_signals_with_full_queues(self):
        for shape in BODIES:
            source = pulse.generate(shape, 4, 7, "cpu")
            if hasattr(source, "lag"):
                source.lag.fill_(4 if shape.family == "flight" else 0.04)
            else:
                source.delay.fill_(2 if shape.family == "mechanism" else 0.5)
            for kind in ("strength", "reverse", "swap", "balanced"):
                with self.subTest(family=shape.family, kind=kind):
                    wrapped = apply_strength(source, kind, at=2)
                    initial = torch.get_rng_state()
                    env, ref = pulse.replicate(wrapped, 3), pulse.replicate(source, 3)
                    state = env.start()
                    torch.testing.assert_close(state, ref.start(), atol=0, rtol=0)
                    for t in range(7):
                        u = env.commands[t]
                        self.assertTrue(torch.equal(env.issued(u, t), ref.commands[t]))
                        actual = env.transmit(u, t)
                        self.assertTrue(torch.equal(actual, wrapped.transmit(source.commands[t], t).repeat(3, 1)))
                        expected = ref.step(state, actual, t)
                        step = env.step(state, u, t)
                        torch.testing.assert_close(step, expected, atol=0, rtol=0)
                        if t == 2:
                            # The pending signal still owns this interval.
                            raw, score = ref.step(state, u, t)
                            torch.testing.assert_close(score, step[1], atol=0, rtol=0)
                            torch.testing.assert_close(env.observe(step[0], 3), ref.observe(raw, 3), atol=0, rtol=0)
                        if t == 1:
                            # Query across the boundary twice from the same
                            # physical state. Neither query can consume a draw.
                            past = tuple(v.clone() for v in state)
                            for branch in (u, -u):
                                fork = state
                                for k in range(t, t + 4):
                                    fork, score = ref.step(fork, env.transmit(branch, k), k)
                                truth = pulse.consequence(env, state, branch, t, 4)
                                torch.testing.assert_close(truth, (ref.observe(fork, t + 4), score), atol=0, rtol=0)
                            torch.testing.assert_close(state, past, atol=0, rtol=0)
                        state = step[0]
                    self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_paired_controller_sees_only_its_issued_command_and_no_switch_cue(self):
        source = pulse.generate(BODIES[2], 4, 7, "cpu")
        source.delay.zero_()
        env = apply_strength(source, "strength", at=3, high=0.75, low=0.125, paired=True)
        net = pulse.Packed([Loop(5)])
        spec = pulse.LessonBatch([pulse.Lesson("plain")], len(env.u), "cpu")
        calls = []

        def record(model, packet, output):
            calls.append((packet, model.motor(output[1])))

        with torch.no_grad(), net.register_forward_hook(record):
            pulse.control(net, env, spec, steps=7)
        self.assertEqual(len(calls), 7)
        for t, (packet, command) in enumerate(calls):
            self.assertEqual(len(packet), 9)
            self.assertTrue(torch.equal(packet[5], calls[t - 1][1] if t else env.u))
            if t <= 3:
                for value in (*packet, command):
                    self.assertTrue(torch.equal(value[:4], value[4:]))
        self.assertFalse(torch.equal(calls[4][0][5], env.transmit(calls[3][1], 3)))
        self.assertFalse(torch.equal(calls[4][0][1][:4], calls[4][0][1][4:]))

    def test_packed_training_and_rehearsal_give_each_controller_a_finite_gradient(self):
        lessons = (pulse.Lesson("plain"), pulse.Lesson("rehearse", twin=0.5, effect=1, refresh=0.3))
        for shape in BODIES:
            with self.subTest(family=shape.family):
                source = pulse.generate(shape, 3, 8, "cpu")
                env = apply_strength(source, "balanced", steps=6, paired=True)
                net = pulse.Packed([Loop(5), Loop(5)])
                spec = pulse.LessonBatch(lessons, 6, "cpu")
                for run, options in ((pulse.pretrain, {"horizon": 3, "stride": 2}), (pulse.control, {})):
                    net.zero_grad()
                    loss, metrics = run(net, env, spec, steps=6, **options)
                    loss.backward()
                    self.assertTrue(torch.isfinite(metrics).all())
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                    self.assertTrue((net.mix_weight.grad.abs().flatten(1).sum(1) > 0).all())

    def test_invalid_changes_are_rejected_before_sampling(self):
        source = pulse.generate(BODIES[0], 3, 6, "cpu")
        initial = torch.get_rng_state()
        for options in (
            {"kind": "typo"},
            {"scope": "typo"},
            {"low": -1},
            {"low": 0.5, "high": 0.5},
            {"high": 1.1},
            {"steps": 1},
            {"steps": 7},
            {"at": 0},
            {"at": 3, "steps": 3},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                apply_strength(source, **options)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
