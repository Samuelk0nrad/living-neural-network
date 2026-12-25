"""The learned trajectory uses only deployable information and a single parameter set."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import drive, policy


def recurrent(seed=19, width=16, attention=False, change=0.0):
    rng = np.random.default_rng(seed)
    arrays = [
        rng.normal(0, 0.18, shape).astype(np.float32)
        for shape in ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
    ]
    return policy.Weights(*arrays, attention=attention, change=change)


class Shared(TestCase):
    def test_archived_projection_preserves_the_original_life_and_wire_layout(self):
        rng = np.random.default_rng(152)
        net = recurrent(width=128)
        for sensors, motors in ((38, 4), (5, 2), (3, 1)):
            packet = rng.standard_normal((3, sensors, motors, net.mix.shape[1]), dtype=np.float32)
            expected = packet.reshape(len(packet), -1, packet.shape[-1]) @ net.mix.T + net.mix_bias
            np.testing.assert_array_equal(net.project_inputs(packet), expected.reshape(3, sensors, motors, 256))

    def test_sensor_and_motor_order_commute_including_deliberation(self):
        for attention in (True, False):
            rng = np.random.default_rng(52)
            net = recurrent(attention=attention, change=40.0)
            a = policy.Stream(net, 7, 5, range(3))
            b = policy.Stream(net, 7, 5, range(3))
            p, q = rng.permutation(7), rng.permutation(5)
            for _ in range(12):
                x, z = rng.normal(size=(3, 7)), rng.normal(size=(3, 5))
                r = rng.uniform(-1, 1, 3)
                u = a.step(x, r, depth=2, noise=z)
                v = b.step(x[:, p], r, depth=2, noise=z[:, q])
                np.testing.assert_allclose(v, u[:, q], atol=2e-6)
                np.testing.assert_allclose(b.h, a.h[:, p][:, :, q], atol=2e-6)
                ds, reward, error = a.forecast(u)
                ds2, reward2, error2 = b.forecast(v)
                np.testing.assert_allclose(ds[:, p], ds2, atol=2e-6)
                np.testing.assert_allclose(reward, reward2, atol=2e-6)
                np.testing.assert_allclose(error, error2, atol=2e-6)

    def test_identical_motor_histories_are_symmetric_without_independent_experience(self):
        a = policy.Stream(recurrent(), 2, 4, [123])
        for _ in range(8):
            u = a.step([[1, 0]], [0.1], depth=3, noise=np.zeros_like(a.u))
            np.testing.assert_array_equal(u, np.full_like(u, u[0, 0]))
        self.assertGreater(np.ptp(a.step([[1, 0]], [0.1])), 0.0)

    def test_intermediate_commands_are_optional_and_receiving_a_real_reading_is_always_possible(self):
        c = policy.Stream(recurrent(), 3, 2, [12])
        first = c.receive([[0.0, 0.5, 1.0]], [0.0])
        np.testing.assert_array_equal(c.u, [[0.0, 0.0]])
        sent = c.issue()
        np.testing.assert_array_equal(sent, first)
        correction = c.revise()
        self.assertGreater(np.linalg.norm(first - correction), 1e-6)
        np.testing.assert_array_equal(c.u, sent)
        before = c.h.copy()
        x = np.array([[0.0, 0.5, 0.7]], np.float32)
        r = np.array([-0.075], np.float32)
        next_x, next_r = x.copy(), r.copy()
        expected, _ = c.net.advance(before, x, x - c.x, r, r - c.r, sent, np.zeros_like(sent), 0.25, 0.0)
        new = c.receive(next_x, next_r, elapsed=0.25, noise=np.zeros_like(sent))
        # Callers may reuse the sensor buffers before the next observation.
        next_x.fill(32)
        next_r.fill(109)
        np.testing.assert_array_equal(c.x, x)
        np.testing.assert_array_equal(c.r, r)
        np.testing.assert_array_equal(c.h, expected)
        np.testing.assert_array_equal(c.u, sent)
        np.testing.assert_array_equal(c.issue(), new)
        self.assertEqual(c.calls.tolist(), [1])

    def test_forecast_does_not_change_action_memory_or_rng(self):
        net = recurrent()
        a, b = [policy.Stream(net, 2, 3, [0, 1]) for _ in range(2)]
        for t in range(10):
            x = np.array([[0.1 * t, -0.3], [0.2, 0.5]])
            r = np.array([0.3, 0.1])
            u = a.step(x, r, depth=4, adaptive=True)
            a.forecast(-u)
            a.forecast(u)
            v = b.step(x, r, depth=4, adaptive=True)
            np.testing.assert_array_equal(a.calls, b.calls)
            np.testing.assert_array_equal(a.h, b.h)
            np.testing.assert_array_equal(u, v)
        for array in net.arrays:
            self.assertFalse(array.flags.writeable)

    def test_ragged_budgets_execute_only_requested_rows(self):
        net = recurrent(attention=True)
        a = policy.Stream(net, 3, 2, range(7))
        singles = [policy.Stream(net, 3, 2, [seed]) for seed in range(7)]
        x = np.random.default_rng(9).normal(size=(7, 3))
        r = np.arange(7) / 9
        counts = set()
        for _ in range(12):
            u = a.step(x, r, depth=5, adaptive=True, price=0.4)
            counts.update(a.calls)
            for i, b in enumerate(singles):
                v = b.step(x[i : i + 1], r[i : i + 1], depth=5, adaptive=True, price=0.4)
                self.assertEqual(b.calls[0], a.calls[i])
                np.testing.assert_array_equal(u[i], v[0])
        self.assertGreaterEqual(len(counts), 3)
        self.assertLessEqual(max(counts), 5)

    def test_full_visit_matches_individual_traces(self):
        net = recurrent(width=32)
        seeds = [300001, 300005, 300006]
        for body in ("raw_drone", "cartpole", "quad"):
            group = drive.group(net, body, seeds, 40)
            solo = np.concatenate([drive.group(net, body, [s], 40) for s in seeds])
            np.testing.assert_allclose(solo, group, rtol=0.0, atol=2e-14)
            np.testing.assert_array_equal(solo[:, 3], group[:, 3])

    def test_rejects_bad_packets_and_uninitialized_output(self):
        a = policy.Stream(recurrent(), 2, 2, [20])
        for action in (a.revise, a.issue):
            with self.assertRaises(RuntimeError):
                action()
        for x, r, kwargs in [
            ([[1.0, np.nan]], [0.0], {}),
            ([[1.0, 0.0]], [0.0], {"depth": 0}),
            ([[1.0, 0.0]], [0.0], {"elapsed": 0}),
            ([[1.0, 1.0]], [np.inf], {}),
        ]:
            with self.assertRaises(ValueError):
                a.step(x, r, **kwargs)
        a.receive([[1.0, 0.0]], [0.0])
        with self.assertRaises(ValueError):
            a.issue([[1.1, 0.0]])


@skipUnless(find_spec("torch"), "Needs the optional training environment")
class Learning(TestCase):
    def test_training_matches_deployed_outputs_on_ragged_layouts(self):
        import torch

        from lab.continual.loop import train

        for attention in (0, 1):
            recipe = train.Recipe(
                seed=3001,
                width=16,
                batch=4,
                steps=6,
                updates=5,
                pretrain=2,
                variety=3,
                layouts="2x2,5x1,8x3",
                clock="learned",
                depth=3,
                auxiliary=0.03,
                replay=1,
                compare=1,
                attention=attention,
                change=40.0,
                bound=4.0,
            )
            with TemporaryDirectory() as tmp:
                net, _ = train.fit(recipe, Path(tmp), device="cpu", report=5)
                weights, info = policy.load(Path(tmp) / "step-7.npz")
            self.assertEqual(info["step"], 7)
            self.assertEqual(
                {name for name, _ in net.named_parameters()}, {"mix.weight", "mix.bias", "read.weight", "read.bias"}
            )
            self.assertEqual(weights.count, sum(p.numel() for p in net.parameters()))
            for s, m in ((1, 1), (4, 2), (14, 7)):
                rng = np.random.default_rng([s, m])
                h = torch.zeros(4, s, m, 16)
                stream = policy.Stream(weights, s, m, range(4))
                x0, r0, u = None, torch.zeros(4, 1), torch.zeros(4, m)
                for _ in range(9):
                    x, r, z = [torch.tensor(rng.uniform(-1, 1, (4, k)), dtype=torch.float32) for k in (s, 1, m)]
                    dx = x - x0 if x0 is not None else torch.zeros_like(x)
                    with torch.no_grad():
                        h, out = net(h, x, dx, r, r - r0, u, z, torch.ones_like(r), torch.full_like(r, 0.43))
                        u = net.motor(out)
                    v = stream.step(x.numpy(), r.numpy()[:, 0], noise=z.numpy(), price=0.43)
                    np.testing.assert_allclose(stream.h, h.numpy(), atol=2e-6)
                    np.testing.assert_allclose(stream.out, out.numpy(), atol=2e-6)
                    np.testing.assert_allclose(u.numpy(), v, atol=2e-6)
                    x0, r0 = x, r

    def test_detached_replay_preserves_all_physical_gradients(self):
        import torch

        from lab.continual.loop import train

        class Record(train.Practice):
            def step(self, world, action, t, **kwargs):
                if torch.is_grad_enabled():
                    self.actions.append(action)
                    action.retain_grad()
                return super().step(world, action, t, **kwargs)

        def run(auxiliary, replay):
            torch.manual_seed(31)
            net = train.Loop(16)
            env = Record(7, 6, 4, 2, "cpu", variety=2)
            env.actions = []
            cfg = train.Recipe(batch=7, steps=6, auxiliary=auxiliary, compare=1, replay=replay)
            loss, stats = train.teach(net, env, cfg, pretrain=False)
            loss.backward()
            return torch.stack([x.grad for x in env.actions]), net.mix.weight.grad, stats[0]

        base, w, val = run(0.0, 0)
        replay, shared, val2 = run(0.3, 1)
        full, _, val3 = run(0.3, 0)
        self.assertTrue(val == val2 == val3)
        torch.testing.assert_close(base, replay, atol=0.0, rtol=0.0)
        self.assertGreater((base - full).abs().max().item(), 1e-6)
        self.assertGreater((w - shared).abs().max().item(), 1e-6)

    def test_interrupted_optimization_replays_to_the_identical_file(self):
        from contextlib import redirect_stdout
        from dataclasses import replace
        from io import StringIO

        from lab.continual.loop import train

        cfg = train.Recipe(width=12, batch=10, steps=6, pretrain=4, updates=6, stream=17, layouts="4x2,2x2", variety=2)
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            target = Path(work) / "exact"
            train.fit(cfg, target, device="cpu", report=2)
            for stop in (2, 4, 8):
                here = Path(work) / str(stop)
                train.fit(cfg, here, device="cpu", report=2, stop=stop, resume=True)
                if stop == 4:
                    (here / "progress.pt").unlink()
                with self.assertRaisesRegex(ValueError, "Incompatible training history"):
                    train.fit(replace(cfg, stream=25), here, device="cpu", report=2, resume=True)
                train.fit(cfg, here, device="cpu", report=2, resume=True)
                for file in target.glob("step-*.npz"):
                    self.assertEqual(file.read_bytes(), (here / file.name).read_bytes())
            with (here / "step-10.npz").open("ab") as stream:
                stream.write(b"change")
            with self.assertRaisesRegex(ValueError, "Mismatched continuation"):
                train.fit(cfg, here, device="cpu", report=2, resume=True)
