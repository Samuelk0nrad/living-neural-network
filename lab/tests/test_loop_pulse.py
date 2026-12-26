"""CPU checks for paired physics lessons and independent, packet-only goal practice."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.link_world import LinkWorld
    from lab.continual.loop.mechanics import Mechanism
    from lab.continual.loop.practice import Practice
    from lab.continual.loop.rigs import Rig
    from lab.continual.loop.thrust_world import ThrustWorld

    BODIES = (
        (pulse.Shape("base", 12, 1), Practice),
        (pulse.Shape("hidden", 7, 3), Practice),
        (pulse.Shape("mechanism", 9, 4), Mechanism),
        (pulse.Shape("arm", 17, 3), LinkWorld),
        (pulse.Shape("flight", 8, 2), Rig),
        (pulse.Shape("thrust", 15, 5), ThrustWorld),
    )


@skipUnless(find_spec("torch"), "Torch training only")
class Pulse(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(31987)

    def test_incompatible_groups_cannot_silently_mix_trials_or_change_normalization(self):
        source = pulse.generate(pulse.Shape("base", 6, 2), 4, 4, "cpu")
        net = pulse.Packed([Loop(5), Loop(5)])
        # Divisible sizes let both accidental reshapes succeed.
        for groups, batch in ((1, 4), (2, 2)):
            spec = pulse.LessonBatch(pulse.LESSONS[:groups], batch, "cpu")
            for run in (pulse.pretrain, pulse.control):
                with self.subTest(run=run.__name__, groups=groups, batch=batch), self.assertRaises(ValueError):
                    run(net, source, spec, steps=4)

    def test_require_compatible_cells_and_equal_numbers_of_lives(self):
        for models in ([], [Loop(4), Loop(5)], [Loop(4), Loop(4, attention=True)], [Loop(4), Loop(4, change=2)]):
            with self.assertRaises(ValueError):
                pulse.Packed(models)
        net = pulse.Packed([Loop(5), Loop(5)])
        with self.assertRaises(ValueError):
            net.read(torch.zeros(3, 2, 4, 5))
        with self.assertRaises(ValueError):
            pulse.LessonBatch(pulse.LESSONS, 1, "cpu")
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                net.unpack(i)

    def test_packed_projection_forward_backward_and_clipping_match_ordinary_cells(self):
        for attention in (False, True):
            models = [Loop(6, attention=attention, time_feature=attention, change=2.5).double() for _ in range(3)]
            net = pulse.Packed(models)
            rng = torch.get_rng_state()
            unpacked = net.unpack(1)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertIs(type(unpacked), Loop)
            torch.testing.assert_close(unpacked.state_dict(), models[1].state_dict(), rtol=0, atol=0)
            with torch.no_grad():
                unpacked.read.bias.zero_()
            self.assertTrue(torch.equal(net.read_bias[1], models[1].read.bias))

            def forward(model, packet):
                h, out = model(*packet)
                return h, out, model.motor(out)

            h = torch.randn(12, 5, 3, 6, dtype=torch.float64, requires_grad=True)
            packet = [h, *(torch.randn(12, n, dtype=h.dtype) for n in (5, 5, 1, 1, 3, 3, 1, 1))]
            packet[-2][::2] = 0
            actual = forward(net, packet)
            separate = h.detach().clone().requires_grad_()
            outputs = []
            for i, model in enumerate(models):
                row = slice(4 * i, 4 * (i + 1))
                outputs.append(forward(model, [separate[row], *(v[row] for v in packet[1:])]))
            expected = tuple(torch.cat(values) for values in zip(*outputs, strict=True))
            torch.testing.assert_close(actual, expected)
            # One tiny and one very large derivative make a global clip observable.
            weights = h.new_tensor([0.001, 1, 1000])
            for tensors in (actual, expected):
                sum((v.reshape(3, -1).square().mean(1) * weights).sum() for v in tensors).backward()
            torch.testing.assert_close(h.grad, separate.grad)

            def compare_gradients(net=net, models=models):
                for name, p in net.named_parameters():
                    refs = [m.get_parameter(name.replace("_", ".")).grad for m in models]
                    torch.testing.assert_close(p.grad, torch.stack(refs))

            compare_gradients()
            norms = torch.stack([torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5) for m in models])
            self.assertLess(float(norms[0]), 0.5)
            self.assertGreater(float(norms[2]), 0.5)
            torch.testing.assert_close(net.limit(0.5), norms)
            compare_gradients()

    def test_replication_preserves_initial_conditions_and_each_exogenous_draw(self):
        for shape, kind in BODIES:
            with self.subTest(family=shape.family):
                source = pulse.generate(shape, 4, 7, "cpu")
                self.assertIsInstance(source, kind)
                if kind is Practice:
                    self.assertEqual(source.utility is not None, shape.family == "hidden")
                rng = torch.get_rng_state()
                env = pulse.replicate(source, 3)
                self.assertEqual(len(env.u), 12)
                for name, value in vars(source).items():
                    if torch.is_tensor(value):
                        # The time dimensions (7 and 3) differ from the batch size (4).
                        axis = 0 if len(value) == 4 else 1
                        expected = torch.cat([value] * 3, axis)
                        self.assertTrue(torch.equal(getattr(env, name), expected), name)
                state, repeated = source.start(), env.start()
                for t in range(7):
                    state, reward = source.step(state, source.commands[t], t)
                    repeated, scores = env.step(repeated, env.commands[t], t)
                    original = (*state, reward, source.observe(state, t + 1))
                    copies = (*repeated, scores, env.observe(repeated, t + 1))
                    for x, y in zip(original, copies, strict=True):
                        torch.testing.assert_close(y, torch.cat([x] * 3))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_pretraining_and_control_match_independent_fits_for_all_families(self):
        post = (
            pulse.Lesson("plain"),
            pulse.Lesson("regularized", power=0.1, smooth=0.3, late=0.4),
            pulse.Lesson("refresh", refresh=0.2, twin=0.5, effect=2, relative=0.5, couple=True),
        )
        for shape, _ in BODIES:
            source = pulse.generate(shape, 3, 8, "cpu")
            for run, lessons, options in (
                (pulse.pretrain, pulse.LESSONS, {"horizon": 3, "stride": 2, "pattern": "mixed"}),
                (pulse.control, post, {"bound": 0.04}),
            ):
                with self.subTest(family=shape.family, phase=run.__name__):
                    models = [Loop(6, attention=True, change=2.5, time_feature=True) for _ in lessons]

                    def fit(cells, group, run=run, source=source, options=options):
                        net = pulse.Packed(cells)
                        spec = pulse.LessonBatch(group, 3, "cpu")
                        with torch.random.fork_rng(devices=[]):
                            loss, metrics = run(net, source, spec, steps=6, **options)
                        self.assertFalse(metrics.requires_grad)
                        self.assertTrue(torch.isfinite(metrics).all())
                        loss.backward()
                        return loss.detach(), metrics, [p.grad for p in net.parameters()]

                    total, rows, gradients = fit(models, lessons)
                    losses = []
                    for i, (model, lesson) in enumerate(zip(models, lessons, strict=True)):
                        loss, row, refs = fit([model], [lesson])
                        losses.append(loss)
                        torch.testing.assert_close(rows[i], row[0], rtol=3e-5, atol=2e-6)
                        for grad, ref in zip(gradients, refs, strict=True):
                            torch.testing.assert_close(grad[i], ref[0], rtol=3e-5, atol=2e-6)
                        if lesson.name == "cold":
                            self.assertGreater(float(rows[i, 0]), 0)
                            self.assertEqual(float(loss), 0)
                            self.assertTrue(all(torch.count_nonzero(g[i]) == 0 for g in gradients))
                        else:
                            self.assertGreater(sum(float(g[i].abs().sum()) for g in gradients), 0)
                    torch.testing.assert_close(total, torch.stack(losses).sum())

    def test_wrong_history_uses_detached_terminal_states_within_each_fit(self):
        from lab.continual.loop.local_study import FAMILIES

        lessons = (pulse.Lesson("zero"), pulse.Lesson("full", wrong_history=1), pulse.Lesson("half", wrong_history=0.5))
        spec = pulse.LessonBatch(lessons, 8, "cpu")
        model = Loop(5, attention=True, change=40)
        net = pulse.Packed([model, model, Loop(5, attention=True, change=40)])
        with self.assertRaisesRegex(ValueError, "four lives"):
            source = pulse.generate(FAMILIES["base"], 6, 4, "cpu")
            pulse.control(net, source, pulse.LessonBatch(lessons, 6, "cpu"), steps=4)
        for shape in FAMILIES.values():
            source = pulse.generate(shape, 8, 4, "cpu")
            rng, calls = torch.get_rng_state(), []
            with (
                self.subTest(shape=shape),
                net.register_forward_hook(lambda _, a, y, calls=calls: calls.append((a[0], *y))),
            ):
                loss, _ = pulse.control(net, source, spec, steps=4)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                start, first, out = calls[-4]
                self.assertFalse(start.requires_grad)
                expected = torch.zeros_like(start)
                # Compare to actual full-length, cold-started donors in the scored batch.
                expected[8:16:4] = calls[-1][1].detach()[9:16:4]
                expected[16::4] = calls[-1][1].detach()[17::4] * 0.5
                torch.testing.assert_close(start, expected)
                action = net.motor(out)
                changed = (action[:8] != action[8:16]).any(1)
                self.assertEqual(changed.nonzero().flatten().tolist(), [0, 4])
                grad = torch.autograd.grad(net.motor(calls[-1][2])[8].sum(), first, retain_graph=True)[0]
                self.assertEqual(grad.flatten(1).any(1).nonzero().flatten().tolist(), [8])
                net.zero_grad()
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_control_normalizes_per_life_and_refresh_cannot_train_through_selected_commands(self):
        source = pulse.generate(pulse.Shape("arm", 10, 4), 4, 9, "cpu")
        model = Loop(6, attention=True)
        plain = pulse.Lesson("plain")
        lessons = [pulse.Lesson("regularized", power=0.1, smooth=0.3, late=0.4), plain]
        net = pulse.Packed([model, model])

        def practice(env, group, bound):
            net.zero_grad()
            spec = pulse.LessonBatch(group, len(env.u), "cpu")
            loss, metrics = pulse.control(net, env, spec, steps=9, bound=bound)
            loss.backward()
            return loss.detach(), metrics, tuple(p.grad.clone() for p in net.parameters())

        bounded = practice(source, lessons, 0.01)
        repeated = practice(pulse.replicate(source, 3), lessons, 0.01)
        torch.testing.assert_close(repeated, bounded, rtol=3e-5, atol=1e-6)
        free = practice(source, lessons, 0)
        torch.testing.assert_close(bounded[:2], free[:2])
        self.assertFalse(torch.allclose(bounded[2][0], free[2][0]))
        with torch.no_grad():
            path = list(self.history(model, source, 9, replay=False))
            u = torch.stack([packet[-1] for packet in path])
            scores = torch.stack([source.step(packet[0], u[t], t)[1] for t, packet in enumerate(path)])
            mean, late = scores.mean(), scores[4:].mean()
            power = u.square().mean()
            variation = torch.diff(u, dim=0, prepend=source.u[None]).square().mean()
            expected = torch.stack((mean, late, power, variation))
            torch.testing.assert_close(bounded[1], expected.expand(2, 4))
            torch.testing.assert_close(bounded[0], -1.6 * mean - 0.4 * late + 0.1 * power + 0.3 * variation)

        # Compare identical controllers with only the auxiliary weight changed.
        _, rows, _ = practice(source, [plain, pulse.Lesson("refresh", refresh=0.5)], 0)
        torch.testing.assert_close(rows[0], rows[1], rtol=0, atol=0)
        for grad in (net.read_weight.grad, net.read_bias.grad):
            torch.testing.assert_close(grad[0, 0], grad[1, 0], rtol=0, atol=0)
            self.assertGreater(float(grad[0, 0].abs().sum()), 0)
            self.assertEqual(int(grad[0, 1:4].count_nonzero()), 0)
            self.assertGreater(float(grad[1, 1:4].abs().sum()), 0)

    def test_pulses_start_with_the_actual_queue_and_score_the_last_interval(self):
        for shape, _ in BODIES:
            with self.subTest(family=shape.family):
                env = pulse.generate(shape, 4, 6, "cpu")
                delay = 2 if shape.family == "mechanism" else 1
                if shape.family in ("flight", "thrust"):
                    env.lag.fill_(4 if shape.family == "flight" else 0.04)
                else:
                    env.delay.fill_(2 if delay == 2 else 0.5)
                state, _ = env.step(env.start(), env.commands[0], 0)
                state, _ = env.step(state, env.commands[1], 1)
                original = tuple(v.clone() for v in state)
                positive = torch.full_like(env.u, 0.7, requires_grad=True)
                a, b = state, state
                for n in range(1, delay + 2):
                    a, ra = env.step(a, positive.detach(), n + 1)
                    b, rb = env.step(b, -positive.detach(), n + 1)
                    left = pulse.consequence(env, state, positive, 2, n)
                    right = pulse.consequence(env, state, -positive, 2, n)
                    self.assertFalse(any(v.requires_grad for v in (*left, *right)))
                    torch.testing.assert_close(left, (env.observe(a, 2 + n), ra))
                    torch.testing.assert_close(right, (env.observe(b, 2 + n), rb))
                    if n <= delay:
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    else:
                        self.assertGreater(float((left[0] - right[0]).abs().max()), 1e-6)
                torch.testing.assert_close(state, original, rtol=0, atol=0)

    @staticmethod
    def history(model, env, steps, *, replay):
        """One ordinary cell, observing only actual packets. No queries or trial axis."""
        state = env.start()
        x = env.observe(state)
        r = torch.zeros_like(env.elapsed)
        last_x, last_r, u = x, r, env.u
        h = model.start(x, u)
        fee = torch.full_like(r, 0.25)
        for t in range(steps):
            elapsed = env.elapsed if t == 0 else torch.full_like(r, 0.5)
            noise = env.noise[2 * (t // 2)]
            h, out = model(h, x, x - last_x, r, r - last_r, u, noise, elapsed, fee)
            u = env.commands[t] if replay else model.motor(out)
            yield state, h, x, r, noise, fee, u
            last_x, last_r = x, r
            state, score = env.step(state, u, t)
            x, r = env.observe(state, t + 1), env.feedback(score, t + 1)

    def test_private_queries_share_real_history_and_forecast_the_same_physical_horizon(self):
        env = pulse.generate(pulse.Shape("thrust", 15, 4), 3, 8, "cpu")
        models = [Loop(6, attention=True, time_feature=True) for _ in range(2)]
        net = pulse.Packed(models)
        spec = pulse.LessonBatch([pulse.Lesson("one"), pulse.Lesson("two", couple=True)], 3, "cpu")
        with (
            torch.no_grad(),
            patch.object(pulse, "shared_queries", wraps=pulse.shared_queries) as query,
            patch.object(spec, "terms", wraps=spec.terms) as terms,
        ):
            pulse.pretrain(net, env, spec, steps=6, stride=2, horizon=3)
            self.assertEqual((query.call_count, terms.call_count), (3, 3))
            for i, model in enumerate(models):
                row = slice(i * 3, i * 3 + 3)
                for t, (state, h, x, r, noise, fee, u) in enumerate(self.history(model, env, 6, replay=True)):
                    if t % 2 == 0:
                        continue
                    _, past, *_inputs, a, b, _joint = query.call_args_list[t // 2].args
                    pred, targets, origin, reward = terms.call_args_list[t // 2].args
                    torch.testing.assert_close((past[row], origin[row], reward[row], a[row]), (h, x, r, u))
                    self.assertTrue(torch.equal(b[:3], b[3:]))
                    self.assertTrue(torch.equal(b[row].abs(), u.abs()))
                    changed = (b[row] != u).sum(1)
                    self.assertTrue(((changed == 1) | (changed == u.shape[1])).all())
                    for branch, response, truth in zip((a, b), pred, targets, strict=True):
                        command = branch[row]
                        blank = torch.zeros_like(r)
                        packet = x, torch.zeros_like(x), r, blank, command, noise, blank, fee
                        private = h
                        for _ in range(i + 1):
                            private, out = model(private, *packet)
                        expected = out[..., 1].mean(2), out[..., 2:4].mean((1, 2))
                        actual = response[0][row], torch.cat(response[1:], 1)[row]
                        torch.testing.assert_close(actual, expected)
                        fork = state
                        for k in range(t, t + 3):
                            fork, score = env.step(fork, command, k)
                        torch.testing.assert_close((truth[0][row], truth[1][row]), (env.observe(fork, t + 3), score))
        for kwargs in ({"steps": 3}, {"steps": 8, "horizon": 2}, {"steps": 4, "horizon": 0}, {"steps": 4, "stride": 0}):
            with self.assertRaises(ValueError):
                pulse.pretrain(net, env, spec, **kwargs)

    def test_execution_uses_only_real_motor_outputs_even_when_private_scores_are_reversed(self):
        models = [Loop(5, attention=True) for _ in range(2)]
        with torch.no_grad():
            models[0].read.bias[0] = -1
            models[1].read.bias[0] = 1
        net = pulse.Packed(models)
        lessons = [pulse.Lesson("plain"), pulse.Lesson("rehearse", refresh=1, twin=0.5, couple=True)]
        spec = pulse.LessonBatch(lessons, 3, "cpu")
        for shape, _ in BODIES:
            with self.subTest(family=shape.family), torch.no_grad():
                source = pulse.generate(shape, 3, 8, "cpu")
                expected = [list(self.history(m, source, 8, replay=False)) for m in models]
                losses = []
                for sign in (-1, 1):
                    source.commands.fill_(sign)
                    env = pulse.replicate(source, 2)
                    fake = env.observe(env.start()), torch.full_like(env.elapsed, sign * 20)
                    with (
                        patch.object(pulse, "replicate", return_value=env),
                        patch.object(pulse, "consequence", return_value=fake) as alternate,
                        patch.object(env, "step", wraps=env.step) as step,
                    ):
                        loss, _ = pulse.control(net, source, spec, steps=8)
                    losses.append(loss)
                    self.assertEqual((step.call_count, alternate.call_count), (8, 2))
                    for t, call in enumerate(step.call_args_list):
                        state, command, tick = call.args
                        self.assertEqual(tick, t)
                        self.assertFalse(torch.equal(command[:3], command[3:]))
                        for i, trajectory in enumerate(expected):
                            row = slice(3 * i, 3 * i + 3)
                            torch.testing.assert_close(command[row], trajectory[t][-1], atol=2e-6, rtol=1e-5)
                            torch.testing.assert_close(tuple(v[row] for v in state), trajectory[t][0])
                self.assertNotEqual(float(losses[0]), float(losses[1]))

    def test_lesson_terms_scale_effects_and_shuffle_whole_lives_within_each_fit(self):
        lessons = (
            pulse.Lesson("raw", twin=0.25, effect=2),
            pulse.Lesson("scaled", twin=0.5, effect=0.3, relative=1, feedback=0.2),
            pulse.Lesson("shuffled", twin=1, effect=1, relative=0.4, exchange=True),
            pulse.Lesson("queued", effect=1, relative=1, feedback=0),
        )
        spec = pulse.LessonBatch(lessons, 3, "cpu")
        x, r = torch.randn(12, 2), torch.randn(12, 1)
        a, b = [(torch.randn_like(x), torch.randn_like(r), torch.randn_like(r)) for _ in range(2)]
        left = x + torch.randn_like(x), r + torch.randn_like(r)
        right = x + torch.randn_like(x), r + torch.randn_like(r)
        for u, v in zip(left, right, strict=True):
            v[3:6] = u[3:6] + 0.001  # Much smaller effects than the adjacent fit.
            v[-3:] = u[-3:]  # Fully queued. Relative weight stays finite at 10.
        actual = spec.terms((a, b), (left, right), x, r)
        for i, lesson in enumerate(lessons):
            row = slice(3 * i, 3 * i + 3)

            def single(pred, target, row=row, lesson=lesson):
                dx = pred[0][row] - 5 * (target[0][row] - x[row])
                dr = pred[1][row] - 5 * (target[1][row] - r[row])
                surprise = torch.nn.functional.softplus(pred[2][row]) - dr.abs()
                return dx.square().mean() + lesson.feedback * (dr.square() + 0.3 * surprise.square()).mean()

            def effect(k, row=row, lesson=lesson):
                target = 5 * (left[k][row] - right[k][row])
                if lesson.exchange:
                    target = target[[2, 0, 1]]
                scale = 0.1 / (0.01 + target.square().mean())
                residual = a[k][row] - b[k][row] - target
                return residual.square().mean() * (1 - lesson.relative + lesson.relative * scale)

            first, second = single(a, left), single(b, right)
            motion, gain = effect(0), effect(1)
            total = (1 - lesson.twin) * first + lesson.twin * second + lesson.effect * (motion + lesson.feedback * gain)
            torch.testing.assert_close(tuple(value[i] for value in actual), (total, first, motion, gain))

    def test_balanced_inputs_are_orthogonal_centered_and_mixed_per_life(self):
        for motors, period in ((1, 2), (2, 4), (3, 4), (4, 8), (5, 8), (6, 8), (8, 16)):
            with self.subTest(motors=motors):
                commands = torch.rand(2 * period + 1, 32, motors) * 2 - 1
                original = commands.clone()
                with torch.random.fork_rng(devices=[]):
                    balanced = pulse.signals(commands, "balanced")
                mixed = pulse.signals(commands, "mixed")
                self.assertTrue(torch.equal(commands, original))
                self.assertTrue(torch.equal(balanced[period:], balanced[:-period]))
                scale = balanced[0, :, :1].abs()
                self.assertTrue(((0.35 <= scale) & (scale <= 0.9)).all())
                self.assertTrue(torch.equal(balanced.abs(), scale.expand_as(balanced)))
                signs = balanced[:period].sign().transpose(0, 1)
                self.assertEqual(int(torch.count_nonzero(signs.sum(1))), 0)
                gram = signs.transpose(1, 2) @ signs
                torch.testing.assert_close(gram, (period * torch.eye(motors)).expand_as(gram))
                white = (mixed == commands).all((0, 2))
                structured = (mixed == balanced).all((0, 2))
                self.assertTrue(white.any() and structured.any() and (white ^ structured).all())

    def test_white_hold_and_smooth_histories_are_causal(self):
        commands = torch.randn(11, 3, 2)
        torch.testing.assert_close(pulse.signals(commands, "white"), commands)
        held = pulse.signals(commands, "hold")
        smooth = pulse.signals(commands, "smooth")
        previous = torch.zeros_like(commands[0])
        for i, current in enumerate(commands):
            torch.testing.assert_close(held[i], commands[4 * (i // 4)])
            previous = 0.7 * previous + 0.3 * current
            torch.testing.assert_close(smooth[i], previous)
        with self.assertRaises(ValueError):
            pulse.signals(commands, "unknown")
