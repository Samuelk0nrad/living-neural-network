"""Training-only motor changes across the generated families."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.motor_changes import KINDS, apply_changes
    from lab.continual.loop.practice_stream import Visit


def equal(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def seed():
    return torch.Generator(device="cpu").manual_seed(6020500)


@unittest.skipUnless(find_spec("torch"), "Torch training only")
class MotorChanges(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(6020501)

    def test_study_roundtrip_and_command_copy_guard(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from lab.continual.loop import local_study, screen_archive

        root = Path(self.enterContext(TemporaryDirectory())) / "mixed"
        cfg = local_study.Study(
            seed=6020510,
            lessons=(pulse.Lesson("plain"),),
            shapes=(pulse.Shape("cold", 12, 4),),
            width=7,
            steps=8,
            pre=1,
            goals=4,
            windows=(2,),
            batch=8,
            factored=True,
            event="change-mixed",
        )
        with redirect_stdout(StringIO()):
            local_study.run(cfg, root, report=1)
        manifest = json.loads((root / "manifest.json").read_text())
        for kind in KINDS:
            manifest["study"]["event"] = "change-" + kind
            restored = local_study.Study.from_dict(manifest["study"])
            self.assertEqual(restored.event, "change-" + kind)
            self.assertEqual(screen_archive._study(manifest)[0], ["physics", "control"])
        manifest["study"]["lessons"][0]["imitate"] = 1
        with self.assertRaises(ValueError):
            local_study.Study.from_dict(manifest["study"])
        with self.assertRaises(ValueError):
            screen_archive._study(manifest)

    def test_draw_budget_paired_masks_and_distribution(self):
        n = 12288
        source = pulse.generate(pulse.Shape("mechanism", 8, 4), n, 8, "cpu")
        before = torch.get_rng_state()
        gen = seed()
        steady = apply_strength(source, "steady", paired=True, generator=gen, steps=6)
        next_state = gen.get_state()
        mixed = apply_changes(source, generator=seed(), steps=6)
        for kind in KINDS:
            gen = seed()
            env = apply_changes(source, kind, generator=gen, steps=6)
            equal(gen.get_state(), next_state)
            equal(env._switch_at, steady._switch_at)
            equal(env._scope, mixed._scope)
            equal(env._scope[:n], env._scope[n:])
            equal(env.noise, steady.noise)
            equal(env.commands, steady.commands)
            equal(env.delay, steady.delay)
            equal(env._factor[n:], torch.ones_like(source.u))
            self.assertFalse(env._extra_delay[n:].any())
            mask = (env._factor != 1) | env._extra_delay
            equal(mask[:n], env._scope[:n] if kind != "steady" else torch.zeros_like(mask[:n]))
        equal(before, torch.get_rng_state())
        # All singleton, pair and triple choices occur among each event type.
        scope = mixed._scope[:n]
        bitmask = (scope.long() << torch.arange(4)).sum(1)
        mode = (mixed._factor[:n] < 0).any(1).long() + 2 * mixed._extra_delay[:n].any(1).long()
        frequencies = torch.bincount(bitmask + 16 * mode, minlength=48).view(3, 16)
        for bits in range(1, 15):
            expected = n / (9 * (6 if bits.bit_count() == 2 else 4))
            self.assertLess(float((frequencies[:, bits] - expected).abs().max()), expected * 0.3)
        gain = mixed._factor[:n][(mode == 0)[:, None] & scope]
        self.assertTrue(((0.25 <= gain) & (gain <= 0.75)).all())
        self.assertLess(abs(float(gain.mean()) - 0.5), 0.02)

    def test_nonempty_scopes_and_packing(self):
        for motors in range(1, 7):
            source = pulse.generate(pulse.Shape("mechanism", 8, motors), 128, 6, "cpu")
            env = apply_changes(source, "reverse", at=2)
            sizes = env._scope[:128].sum(1).unique().tolist()
            self.assertEqual(sizes, list(range(1, max(motors, 2))))
            packed = pulse.replicate(env, 3)
            for key in ("_scope", "_switch_at", "_factor", "_extra_delay"):
                equal(getattr(packed, key), getattr(env, key).repeat(3, 1))
            self.assertTrue(((env._factor[:128] == -1) == env._scope[:128]).all())

    def test_device_only_schedule_and_invalid_inputs(self):
        # Meta tensors cannot be copied to the host or read as Python scalars.
        source = pulse.generate(pulse.Shape("mechanism", 8, 3), 2, 8, "meta")
        for kind in KINDS:
            env = pulse.replicate(apply_changes(source, kind), 2)
            state, reward = env.step(env.start(), env.u, 0)
            for x in (*state, reward, env._switch_at, env._scope, env._factor, env._extra_delay):
                self.assertEqual(x.device.type, "meta")
        source = pulse.generate(pulse.Shape("mechanism", 8, 2), 3, 7, "cpu")
        before = torch.get_rng_state()
        for opts in (
            {"steps": 1},
            {"steps": 8},
            {"at": 0},
            {"at": 4, "steps": 4},
            {"at": torch.tensor(2)},
            {"kind": "other"},
        ):
            with self.assertRaises(ValueError):
                apply_changes(source, **opts)
        equal(torch.get_rng_state(), before)

    def test_manual_delivery_forks_and_dynamics(self):
        for family, sensors, motors in (
            ("base", 6, 1),
            ("hidden", 6, 2),
            ("mechanism", 8, 3),
            ("arm", 8, 4),
            ("flight", 8, 2),
            ("thrust", 12, 4),
            ("rotor", 12, 4),
            ("ranges", 20, 4),
            ("station", 38, 4),
            ("cold", 12, 4),
            ("cold_clutter", 38, 4),
        ):
            with self.subTest(family=family):
                source = pulse.generate(pulse.Shape(family, sensors, motors), 6, 8, "cpu")
                env = pulse.replicate(apply_changes(source, at=2), 2)
                ref = pulse.replicate(source, 4)
                state, manual = env.start(), ref.start()
                previous = env.u
                equal(env.observe(state), ref.observe(manual))
                tape = torch.rand_like(env.commands) - 0.5

                def delivered(u, old, t, *, env=env):
                    return u if t < 2 else torch.where(env._extra_delay, old, env._factor * u)

                for t, u in enumerate(tape):
                    if t == 1:
                        frozen = tuple(x.clone() for x in state)
                        for branch in (u, -u):
                            fork, old = manual, previous
                            for k in range(t, t + 5):
                                fork, reward = ref.step(fork, delivered(branch, old, k), k)
                                old = branch
                            equal(pulse.consequence(env, state, branch, t, 5), (ref.observe(fork, t + 5), reward))
                            equal(state, frozen)
                    equal(env.issued(u, t), u)
                    manual, expected = ref.step(manual, delivered(u, previous, t), t)
                    state, actual = env.step(state, u, t)
                    equal(state[:-1], manual)
                    equal(state[-1], u)
                    equal(actual, expected)
                    equal(env.observe(state, t + 1), ref.observe(manual, t + 1))
                    previous = u

    def test_native_queue_and_exact_command_gradients(self):
        source = pulse.generate(pulse.Shape("mechanism", 8, 4), 8, 8, "cpu")
        source.delay.fill_(1)
        source.response.fill_(1)
        source.sign_change.fill_(-1)
        for kind in KINDS:
            env = apply_changes(source, kind, at=3, generator=seed())
            commands = env.commands.clone().requires_grad_()
            state = env.start()
            for t, u in enumerate(commands.unbind()):
                state, _ = env.step(state, u, t)
                if t == 3:
                    equal(state[2], commands[2])  # Native queue predates the event.
                if t == 5:
                    expected = torch.zeros_like(commands)
                    expected[3] = env._extra_delay
                    expected[4] = torch.where(env._extra_delay, 0.0, env._factor)
                    equal(torch.autograd.grad(state[2].sum(), commands)[0], expected)
                    break

    def test_visible_history_and_gradients(self):
        source = pulse.generate(pulse.Shape("mechanism", 8, 4), 8, 10, "cpu")
        source.delay.fill_(1)
        env = apply_changes(source, at=3, generator=seed())
        steady = apply_changes(source, "steady", at=3, generator=seed())
        net = pulse.Packed([Loop(5), Loop(5)])
        spec = pulse.LessonBatch([pulse.Lesson("plain"), pulse.Lesson("other")], 16, "cpu")
        calls = []

        def observe(model, packet, output):
            calls.append((packet, model.motor(output[1])))

        with net.register_forward_hook(observe):
            loss, stats = pulse.control(net, env, spec, steps=8)
            with torch.no_grad():
                pulse.control(net, steady, spec, steps=8)
        self.assertEqual(len(calls), 16)
        for t, (packet, command) in enumerate(calls[:8]):
            self.assertEqual(len(packet), 9)  # Ordinary private state and eight inputs.
            equal(packet[5], calls[t - 1][1] if t else env.u.repeat(2, 1))
            if t <= 4:  # Compare identical row positions to avoid SIMD rounding differences.
                equal(calls[t], calls[t + 8])
            sham, sham_command = calls[t + 8]
            for field, base in zip((*packet, command), (*sham, sham_command), strict=True):
                equal(field.unflatten(0, (2, 16))[:, 8:], base.unflatten(0, (2, 16))[:, 8:])
        self.assertFalse(torch.equal(calls[5][0][1][:8], calls[5][0][1][8:16]))
        self.check_gradients(net, loss, stats)
        net.zero_grad()
        self.check_gradients(net, *pulse.pretrain(net, env, spec, steps=8, horizon=3, stride=2, twins=True))

    def test_exact_legacy_steady_control(self):
        source = pulse.generate(pulse.Shape("cold", 12, 4), 4, 8, "cpu")
        legacy = apply_strength(source, "steady", paired=True, generator=seed())
        sham = apply_changes(source, "steady", generator=seed())
        net = pulse.Packed([Loop(5), Loop(5)])
        spec = pulse.LessonBatch([pulse.Lesson("plain"), pulse.Lesson("other")], 8, "cpu")

        def result(env):
            loss, stats = pulse.control(net, env, spec, steps=8)
            return loss, stats, torch.autograd.grad(loss, tuple(net.parameters()))

        equal(result(legacy), result(sham))

    def check_gradients(self, net, loss, stats):
        loss.backward()
        self.assertTrue(torch.isfinite(stats).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertTrue((net.mix_weight.grad.abs().flatten(1).sum(1) > 0).all())

    def test_continuous_visits_and_rebased_queries(self):
        source = pulse.generate(pulse.Shape("cold", 12, 4), 4, 12, "cpu")
        source.lag.fill_(0.04)
        env = apply_changes(source, "delay", at=4)
        net = pulse.Packed([Loop(5)])
        visit = Visit(env, net, 4, 3)
        spec = pulse.LessonBatch([pulse.Lesson("plain")], 8, "cpu")
        calls = []

        def record(model, packet, output):
            calls.append(tuple(x.detach().clone() for x in packet))

        with net.register_forward_hook(record):
            pulse.control(net, env, spec, steps=12)
            for j in range(3):
                new = env if j == 0 else apply_changes(source, "reverse", at=2)
                local = visit.window(new)
                equal(local._switch_at, env._switch_at - 4 * j)
                equal(local._extra_delay, env._extra_delay)
                self.check_gradients(net, *pulse.control(net, local, spec, steps=4, visit=visit))
                net.zero_grad()
        equal(calls[:12], calls[12:])
        # Multiple cold query times can share one physical rollout.
        times = (2, 4, 6)
        batch = env.query_batch(times)
        state = env.start()
        states, results = [], []
        for t in range(7):
            if t in times:
                states.append(state)
                results.append(env.step(state, env.commands[t], t))
            state, _ = env.step(state, env.commands[t], t)
        joined = tuple(torch.cat(blocks) for blocks in zip(*states, strict=True))
        actual, reward = batch.step(joined, torch.cat([env.commands[t] for t in times]), 0)
        expected = tuple(torch.cat(blocks) for blocks in zip(*(s for s, _ in results), strict=True))
        equal(actual, expected)
        equal(reward, torch.cat([r for _, r in results]))
