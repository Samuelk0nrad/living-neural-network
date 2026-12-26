"""Generated distractions must leave physical causes and rewards intact."""

import contextlib
import io
import tempfile
import unittest
from importlib.util import find_spec
from math import tau
from pathlib import Path

SEED = 5010300
COUNTS = (7, 5, 6, 9)
TORCH = find_spec("torch") is not None
if TORCH:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from lab.continual.loop import local_study, pulse
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.dense_lesson import apply_dense
    from lab.continual.loop.sensor_lesson import apply_sensor

    FAMILIES = tuple(dict.fromkeys(local_study.FAMILIES.values()))
else:
    TorchDispatchMode = object


def generator():
    return torch.Generator(device="cpu").manual_seed(SEED + 99)


def unpack(env, state, t):
    x = env.observe(state, t) * env._dense_sign
    return x.gather(1, env._dense_order.argsort(1))


class NoScalar(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default):
            raise AssertionError(f"Data-dependent shape or scalar extraction in {func}")
        return func(*args, **(kwargs or {}))


@unittest.skipUnless(TORCH, "Training checks require torch")
class Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(SEED)

    def test_exact_physical_parity(self):
        transitions = 0
        for shape in FAMILIES:
            for event in ("none", "twins", "motor-reverse", "sensor-swap"):
                with self.subTest(shape=shape, event=event):
                    if event == "twins":
                        source = pulse.replicate(pulse.generate(shape, 4, 10, "cpu"), 2)
                    else:
                        study = local_study.Study(SEED, event=event, batch=8, steps=8)
                        source = local_study.training_world(study, shape, 10, "cpu")
                    initial = torch.get_rng_state().clone()
                    with NoScalar():
                        env = apply_dense(source, COUNTS, generator=generator(), paired=event != "none")
                        world, reference = env.start(), source.start()
                    self.assertTrue(torch.equal(torch.get_rng_state(), initial))
                    self.assertEqual(env._dense_order.shape, (8, shape.sensors + sum(COUNTS)))
                    signs, order = env._dense_sign.clone(), env._dense_order.clone()
                    self.assertTrue((signs.abs() == 1).all())
                    self.assertTrue(torch.equal(order.sort(1).values, torch.arange(order.size(1)).expand_as(order)))
                    if event != "none":
                        for x in (signs, order, env._foreign, env._rate_echo, env._port_echo, env._constant, env._sine):
                            self.assertTrue(torch.equal(x[:4], x[4:]))
                    for t in range(11):
                        with NoScalar():
                            raw = source.observe(reference, t)
                            seen = unpack(env, world, t)
                        self.assertTrue(torch.equal(seen[:, : shape.sensors], raw))
                        self.assertTrue(torch.equal(seen[:, -15:-9], env._constant))
                        self.assertTrue(torch.equal(seen[:, -9:], env._sine[:, t]))
                        self.assertTrue(torch.equal(signs, env._dense_sign) and torch.equal(order, env._dense_order))
                        if t == 10:
                            break
                        command = source.commands[t]
                        with NoScalar():
                            reference, reward = source.step(reference, command, t)
                            world, result = env.step(world, command, t)
                        self.assertTrue(torch.equal(result, reward))
                        self.assertTrue(torch.equal(source.feedback(reward, t + 1), env.feedback(result, t + 1)))
                        for actual, expected in zip(world[:-1], reference, strict=True):
                            self.assertTrue(torch.equal(actual, expected))
                        if hasattr(env, "packet_active"):
                            self.assertTrue(torch.equal(env.packet_active(world), source.packet_active(reference)))
                        transitions += len(command)
                    self.assertTrue(torch.equal(torch.get_rng_state(), initial))
        self.assertGreater(transitions, 4000)

    def test_donors_are_whole_trajectories_from_other_lives(self):
        source = pulse.generate(local_study.MECHANISM, 8, 8, "cpu")
        env = apply_dense(source, (19, 0, 0), generator=generator())
        state = source.start()
        xs = [source.observe(state)]
        for t, u in enumerate(source.commands):
            state, _ = source.step(state, u, t)
            xs.append(source.observe(state, t + 1))
        actual = torch.stack(xs, 1)
        for i, foreign in enumerate(env._foreign):
            # For every destination column, compare all nine samples jointly
            # against every raw column of every source body.
            matches = (foreign.T[:, None, :, None] == actual[None]).all(2).any(-1)
            self.assertTrue(matches.any(1).all())
            self.assertFalse(matches[:, i].any())
        self.assertFalse(env._foreign.requires_grad)

    def test_branch_local_filter_and_gradients(self):
        source = pulse.generate(local_study.BASIC, 8, 8, "cpu")
        env = apply_dense(source, COUNTS, generator=generator())
        state = env.start()
        x0 = unpack(env, state, 0).clone()
        u = torch.ones_like(env.u, requires_grad=True)
        a, _ = env.step(state, u, 0)
        b, _ = env.step(state, -u, 0)
        again, _ = env.step(state, u, 0)
        self.assertTrue(torch.equal(x0, unpack(env, state, 0)))
        self.assertTrue(torch.equal(env.observe(again, 1), env.observe(a, 1)))
        left, right = unpack(env, a, 1), unpack(env, b, 1)
        self.assertTrue(torch.equal(left[:, 6:13], right[:, 6:13]))
        self.assertTrue(torch.equal(left[:, 13:18], -right[:, 13:18]))
        torch.testing.assert_close(left[:, 13:18], env._rate_echo)
        later, _ = env.step(a, torch.zeros_like(u), 1)
        torch.testing.assert_close(later[-1], env._rate_echo * (1 - env._rate_echo))
        grad = torch.autograd.grad(left[0, 13:18].sum(), u)[0]
        self.assertGreater(float(grad[0].sum()), 0)
        self.assertEqual(float(grad[1:].abs().sum()), 0)

    def test_sine_frequency_amplitude_and_phase(self):
        source = pulse.generate(local_study.BASIC, 8, 200, "cpu")
        env = apply_dense(source, (0, 0, 0, 13), generator=generator())
        tape = env._sine.double()
        # Infer each frequency from the sinusoid recurrence, independently
        # of both the random stream and the implementation's time base.
        center = tape[:, 4:-4]
        cosine = ((tape[:, :-8] + tape[:, 8:]) * center).sum(1) / (2 * center.square().sum(1))
        angle = cosine.acos()
        hz = angle / (tau * 0.16)
        sin0 = tape[:, 0]
        cos0 = (tape[:, 4] - sin0 * cosine) / angle.sin()
        phase = torch.atan2(sin0, cos0)
        amplitude = torch.hypot(sin0, cos0)
        self.assertTrue(((hz >= 0.1) & (hz <= 1)).all())
        self.assertTrue(((amplitude >= 0.05) & (amplitude <= 0.9)).all())
        self.assertTrue((phase.std(1) > 0.5).all())
        clock = torch.arange(201, dtype=torch.float64)[None, :, None] * 0.04
        recovered = amplitude[:, None] * (phase[:, None] + tau * hz[:, None] * clock).sin()
        torch.testing.assert_close(tape, recovered, rtol=0, atol=2e-5)
        self.assertFalse(env._sine.requires_grad)

    def test_packed_query_labels(self):
        for shape in FAMILIES:
            with self.subTest(shape=shape):
                source = pulse.generate(shape, 4, 6, "cpu")
                env = apply_dense(source, COUNTS, generator=generator())
                packed = pulse.replicate(env, 2)
                state = packed.start()
                a = torch.ones_like(env.u)
                x, r = pulse.consequence(env, env.start(), a, 0, 3)
                y, s = pulse.consequence(env, env.start(), -a, 0, 3)
                seen, scores = pulse.consequence(packed, state, torch.cat((a, -a)), 0, 3)
                torch.testing.assert_close(seen, torch.cat((x, y)))
                torch.testing.assert_close(scores, torch.cat((r, s)))

                def decode(v, env=env):
                    return (v * env._dense_sign).gather(1, env._dense_order.argsort(1))

                left, right = decode(x), decode(y)
                self.assertTrue(torch.equal(left[:, -27:-20], right[:, -27:-20]))
                self.assertTrue(torch.equal(left[:, -15:], right[:, -15:]))
                self.assertTrue(torch.equal(left[:, -9:], env._sine[:, 3]))
                self.assertTrue(torch.equal(left[:, -20:-15], -right[:, -20:-15]))
                self.assertTrue(torch.equal(packed.observe(state), pulse.copies(env.observe(env.start()), 2)))

    def test_isolated_replicas_and_slices(self):
        source = pulse.generate(local_study.FLIGHT, 8, 8, "cpu")
        env = apply_dense(source, COUNTS, generator=generator())
        copy = pulse.replicate(env, 2)
        subset = pulse.replicate(copy, 1, lives=slice(1, None, 4))
        state, small = copy.start(), subset.start()
        for t in range(8):
            full = copy.observe(state, t)
            torch.testing.assert_close(subset.observe(small, t), full[1::4], rtol=0, atol=0)
            commands = torch.cat((env.commands[t], -env.commands[t]))
            state, _ = copy.step(state, commands, t)
            small, _ = subset.step(small, commands[1::4], t)
        self.assertTrue(torch.equal(state[-1][:8], -state[-1][8:]))

    def test_two_stage_training(self):
        first = Loop(8, attention=True, change=40)
        net = pulse.Packed([first, first])
        spec = pulse.LessonBatch(
            (pulse.Lesson("a", refresh=0.1, packet=0.02, wrong_history=0.2), pulse.Lesson("b", refresh=0.1, effect=1)),
            8,
            "cpu",
        )
        for shape in FAMILIES:
            for physics in (True, False):
                with self.subTest(shape=shape, physics=physics):
                    net.zero_grad()
                    source = pulse.generate(shape, 4, 6, "cpu")
                    source = (apply_strength if physics else apply_sensor)(source, paired=True, at=2)
                    env = apply_dense(source, COUNTS, generator=generator(), paired=True)
                    stage = pulse.pretrain if physics else pulse.control
                    loss, stats = stage(
                        net, env, spec, steps=4, held_ticks=(1, 3), **({"twins": True} if physics else {})
                    )
                    loss.backward()
                    self.assertTrue(torch.isfinite(stats).all())
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in net.parameters()), 0)

    def test_disable_and_validation(self):
        env = pulse.generate(local_study.BASIC, 2, 8, "cpu")
        self.assertIs(apply_dense(env), env)
        for counts in ((1, -1, 0), (False, 1, 1), (2, 4), (0, 0, 1.0), (1, 1, 1, -2), (1,) * 5):
            with self.assertRaises(ValueError):
                apply_dense(env, counts, generator=generator())
        with self.assertRaises(ValueError):
            apply_dense(env, COUNTS)
        with self.assertRaises(ValueError):
            apply_dense(env, COUNTS, paired=True, generator=generator())
        for counts in ((0, 7, 0), (0, 0, 5), (1, 0, 0)):
            a = apply_dense(env, counts, generator=generator())
            b = apply_dense(env, counts, generator=generator())
            self.assertTrue(torch.equal(a.observe(a.start()), b.observe(b.start())))
            self.assertEqual(a.observe(a.start()).shape[1], 6 + sum(counts))
            with self.assertRaises(ValueError):
                apply_dense(a, counts, generator=generator())

    def test_round_trip_and_default_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            module = local_study
            kw = {
                "lessons": (pulse.Lesson("one"),),
                "shapes": (module.BASIC, module.FLIGHT),
                "steps": 4,
                "batch": 4,
                "width": 8,
                "pre": 2,
                "goals": 2,
                "event": "motor-swap",
            }
            original = local_study.run(local_study.Study(SEED, **kw), root / "original")
            expected = torch.get_rng_state().clone()
            control = module.run(module.Study(SEED, extra_readings=(0, 0, 0, 0), **kw), root / "control")
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original.parameters(), control.parameters())))
            dense = module.run(module.Study(SEED, extra_readings=COUNTS, **kw), root / "dense")
            self.assertTrue(torch.equal(torch.get_rng_state(), expected))
            restored, config = module.load(root / "dense", "control")
            self.assertEqual(config.extra_readings, COUNTS)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(dense.parameters(), restored.parameters())))
