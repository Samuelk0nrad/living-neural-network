"""Generated range readings preserve state, reward, branches, and derivatives."""

import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

TORCH = find_spec("torch") is not None
if TORCH:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from lab.continual.loop import dense_lesson as dense
    from lab.continual.loop import local_study, pulse
    from lab.continual.loop.cell import Loop

    FLIGHT = pulse.Shape("flight", 8, 2)
else:
    TorchDispatchMode = object

SEED = 5010900
COUNTS = (3, 2, 1, 4)


def gen():
    return torch.Generator(device="cpu").manual_seed(SEED + 1)


def decode(env, state, t=0):
    return (env.observe(state, t) * env._dense_sign).gather(1, env._dense_order.argsort(1))


class Static(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default):
            raise AssertionError(str(func))
        return func(*args, **(kwargs or {}))


@unittest.skipUnless(TORCH, "Training checks require torch")
class Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(SEED)

    def test_geometry(self):
        # Independent scalar intersections against all four wall planes.
        source = pulse.generate(FLIGHT, 16, 8, "cpu")
        box = source.region.double()
        p = box * (torch.rand_like(box) * 2 - 1)
        a = torch.rand_like(p[:, :1]) * 6 - 3
        offsets = torch.rand(16, 26, dtype=torch.double) * math.tau
        expected = torch.empty_like(offsets)
        for row, ((x, y), (w, h), (tilt,), bearings) in enumerate(
            zip(p.tolist(), box.tolist(), a.tolist(), offsets.tolist(), strict=True)
        ):
            for col, bearing in enumerate(bearings):
                tx, ty = math.sin(tilt + bearing), math.cos(tilt + bearing)
                hits = [
                    (sign * (size + 0.2) - start) / speed
                    for size, start, speed in ((w, x, tx), (h, y, ty))
                    if speed
                    for sign in (-1, 1)
                    if sign * speed > 0
                ]
                expected[row, col] = max(0.0, 1 - (min(hits) - 0.2) / 4)
        torch.testing.assert_close(dense.planar_ranges(p, a, box, offsets), expected, atol=1e-12, rtol=0)

    def test_parallel_contact_and_overshoot(self):
        p = torch.tensor([[2.0, 0.0], [2.002, 0.0], [2.0, 1.0], [-2.0, -1.0]], requires_grad=True)
        a = torch.zeros(4, 1, requires_grad=True)
        box = torch.tensor([[2.0, 1.0]]).expand(4, -1)
        b = torch.tensor([[0.0, 1e-14, -1e-14, math.pi / 2, -math.pi / 2, math.pi, math.pi / 4]])
        ranges = dense.planar_ranges(p, a, box, b)
        torch.testing.assert_close(ranges[0, :6], torch.tensor([0.75, 0.75, 0.75, 1.0, 0.0, 0.75]))
        torch.testing.assert_close(ranges[1], ranges[0])
        self.assertTrue(((0 <= ranges) & (ranges <= 1)).all())
        for grad in torch.autograd.grad(ranges.sum(), (p, a)):
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() < 10)

    def test_physical_chain(self):
        source = pulse.generate(FLIGHT, 4, 4, "cpu")
        for key, x in vars(source).items():
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                setattr(source, key, x.double())
        source.lag.zero_()
        env = dense.apply_dense(source, (0, 0, 0, 0, 12), generator=gen())
        u = env.commands[0].clone().requires_grad_()
        before = env.start()

        def value(command):
            state, _ = env.step(before, command, 0)
            return decode(env, state, 1)[:, 8:]

        with Static():
            state, _ = env.step(before, u, 0)
            x = decode(env, state, 1)[0, 8:]
            grad, dp, da = torch.autograd.grad(x.square().sum(), (u, state[0], state[2]))
        self.assertTrue((grad[0].abs() > 1e-7).all())
        self.assertGreater(dp[0].abs().sum().item(), 1e-6)
        self.assertGreater(da[0].abs().sum().item(), 1e-6)
        self.assertTrue((grad[1:] == 0).all())
        self.assertTrue(torch.autograd.gradcheck(value, (u,), fast_mode=False))
        # A queued command must not directly change rays on the first tick.
        env.lag.fill_(4)
        left, _ = env.step(before, u, 0)
        right, _ = env.step(before, -u, 0)
        self.assertTrue(torch.equal(decode(env, left, 1), decode(env, right, 1)))
        left, _ = env.step(left, env.u, 1)
        right, _ = env.step(right, env.u, 1)
        self.assertFalse(torch.equal(decode(env, left, 2)[:, 8:], decode(env, right, 2)[:, 8:]))

    def test_matched_tapes_and_branches(self):
        transitions = 0
        streams = {n: gen() for n in (0, 4, 12, 26)}
        for event in ("none", "motor-reverse", "sensor-swap"):
            cfg = local_study.Study(SEED, event=event, batch=8, steps=8)
            source = local_study.training_world(cfg, FLIGHT, 48, "cpu")
            initial = torch.get_rng_state().clone()
            with Static():
                envs = {
                    n: dense.apply_dense(source, COUNTS + (n,), generator=g, paired=event != "none")
                    for n, g in streams.items()
                }
            base = envs[0]
            for n, env in envs.items():
                self.assertTrue(torch.equal(streams[n].get_state(), streams[0].get_state()))
                if not n:
                    continue
                self.assertEqual(env._bearing.shape, (8, n))
                self.assertTrue(((0.6 <= env._ray_gain) & (env._ray_gain < 1.5)).all())
                self.assertGreater(env._ray_gain.std().item(), 0.1)
                if event != "none":
                    for x in (env._bearing, env._ray_gain, env._dense_order, env._dense_sign):
                        self.assertTrue(torch.equal(x[:4], x[4:]))
                for key in ("_foreign", "_sine", "_constant", "_rate_echo", "_port_echo"):
                    self.assertTrue(torch.equal(getattr(base, key), getattr(env, key)))
                reference, world = source.start(), env.start()
                self.assertEqual(env.observe(world).shape, (8, 8 + sum(COUNTS) + n))
                seen = env._dense_order < 8 + sum(COUNTS)
                self.assertTrue(torch.equal(env._dense_order[seen].view(8, -1), base._dense_order))
                self.assertTrue(torch.equal(env._dense_sign[seen].view(8, -1), base._dense_sign))
                for t, u in enumerate(source.commands):
                    with Static():
                        reference, r = source.step(reference, u, t)
                        world, result = env.step(world, u, t)
                        x = decode(env, world, t + 1)
                    self.assertTrue(torch.equal(result, r))
                    self.assertTrue(torch.equal(env.feedback(result, t + 1), source.feedback(r, t + 1)))
                    self.assertTrue(torch.equal(env.packet_active(world), source.packet_active(reference)))
                    self.assertTrue(torch.equal(x[:, :8], source.observe(reference, t + 1)))
                    self.assertTrue(torch.equal(x[:, :-n], decode(base, world, t + 1)))
                    for a, b in zip(world[:-1], reference, strict=True):
                        self.assertTrue(torch.equal(a, b))
                    transitions += len(u)
                packed = pulse.replicate(env, 2)
                small = pulse.replicate(packed, 1, lives=slice(1, None, 4))
                full, part = packed.start(), small.start()
                for t, u in enumerate(source.commands[:6]):
                    paired = torch.cat((u, -u))
                    full, _ = packed.step(full, paired, t)
                    part, _ = small.step(part, paired[1::4], t)
                    x = decode(packed, full, t + 1)
                    torch.testing.assert_close(x[1::4], decode(small, part, t + 1))
                    self.assertTrue(torch.equal(x[:8, 8:11], x[8:, 8:11]))
                    self.assertTrue(torch.equal(x[:8, 13:18], x[8:, 13:18]))
                    self.assertTrue(torch.equal(x[:8, 11:13], -x[8:, 11:13]))
                self.assertFalse(torch.equal(x[:8, 18:], x[8:, 18:]))
                # Corrupt only the tape and the physical trajectory must stay put.
                old = packed.start()
                frozen, r = packed.step(old, paired, 0)
                packed._foreign.zero_()
                packed._sine.zero_()
                after, q = packed.step(old, paired, 0)
                self.assertTrue(torch.equal(r, q))
                self.assertTrue(torch.equal(decode(packed, frozen, 1)[:, 18:], decode(packed, after, 1)[:, 18:]))
                for a, b in zip(frozen, after, strict=True):
                    self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(torch.get_rng_state(), initial))
        self.assertGreater(transitions, 3000)

    def test_training(self):
        net = pulse.Packed([Loop(8, attention=True, change=40) for _ in range(2)])
        spec = pulse.LessonBatch(
            (pulse.Lesson("a", refresh=0.1, packet=0.02, wrong_history=0.2), pulse.Lesson("b", refresh=0.1, effect=1)),
            8,
            "cpu",
        )
        for n in (4, 12, 26):
            for stage in (pulse.pretrain, pulse.control):
                net.zero_grad()
                source = pulse.generate(FLIGHT, 8, 6, "cpu")
                env = dense.apply_dense(source, COUNTS + (n,), generator=gen())
                loss, stats = stage(net, env, spec, steps=4, held_ticks=(1, 3))
                loss.backward()
                self.assertTrue(torch.isfinite(stats).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertGreater(sum(p.grad.abs().sum().item() for p in net.parameters()), 0)

    def test_disable_and_mixed(self):
        env = pulse.generate(local_study.BASIC, 4, 6, "cpu")
        self.assertIs(dense.apply_dense(env, (0, 0, 0, 0, 26)), env)
        a = dense.apply_dense(env, COUNTS, generator=gen())
        b = dense.apply_dense(env, COUNTS + (26,), generator=gen())
        self.assertTrue(torch.equal(a.observe(a.start()), b.observe(b.start())))
        env = pulse.generate(FLIGHT, 4, 6, "cpu")
        self.assertIs(dense.apply_dense(env, (0,) * 5), env)
        for n in (4, 12, 26):
            rays = dense.apply_dense(env, (0, 0, 0, 0, n), generator=gen())
            raw = rays.observe(rays.start())[rays._dense_order < 8].view(4, 8)
            self.assertTrue(torch.equal(raw, env.observe(env.start())))
        for n in (True, -1, 5, 12.0, 27):
            with self.assertRaises(ValueError):
                dense.apply_dense(env, COUNTS + (n,), generator=gen())

    def test_study_roundtrip(self):
        # Exercise the integrated study against the candidate module in memory.
        with TemporaryDirectory() as folder:
            cfg = local_study.Study(
                SEED,
                lessons=(pulse.Lesson("one"),),
                shapes=(FLIGHT, local_study.BASIC),
                steps=4,
                batch=4,
                width=8,
                event="motor-swap",
                pre=2,
                goals=2,
                extra_readings=COUNTS + (26,),
            )
            path = Path(folder) / "study"
            model = local_study.run(cfg, path)
            restored, config = local_study.load(path, "control")
            self.assertEqual(config, cfg)
            for x, y in zip(model.parameters(), restored.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
