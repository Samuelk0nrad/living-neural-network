"""Copies preserve votes and independent gradients still agree with the tied model."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SEED = 5010400
TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import (
        cell,
        imagine,
        local_study,
        policy,
        pulse,
        screen_archive,
        train,
    )
    from lab.continual.loop.factor_training import Factored
    from lab.continual.loop.lifetime_group import GroupLoop


def draw(d, batch=4, sensors=5, motors=3, dtype=None):
    if dtype is None:
        dtype = torch.float32

    def normal(*shape):
        return torch.randn(*shape, dtype=dtype)

    state = normal(batch, sensors, motors, d)
    packet = [normal(batch, n) for n in (sensors, sensors, 1, 1, motors, motors, 1, 1)]
    packet[-2][::2] = 0
    return state, *packet


def result(net, packet):
    state, out = net(*packet)
    return state, out, net.motor(out)


def forward_np(w, packet):
    h, x, dx, r, dr, u, noise, elapsed, price = (x.detach().numpy() for x in packet)
    state, out = w.advance(h, x, dx, r[:, 0], dr[:, 0], u, noise, elapsed[..., None], price[..., None])
    return state, out, w.motor(out)


@unittest.skipUnless(TORCH, "Training checks require torch")
class SeparateAttention(unittest.TestCase):
    def save(self, name, net, cfg):
        f = self.folder / (name + ".npz")
        train.save(f, net, cfg, 1, [[1]])
        return f

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(SEED)
        self.cfg = train.Recipe(seed=SEED, width=13, change=40, attention=1)
        self.split = replace(self.cfg, attention=2)

    def test_parent_fresh_legacy_and_initial_equality(self):
        for d in (13, 128):
            for mode in (0, 1):
                cfg = replace(self.cfg, width=d, attention=mode)
                torch.random.default_generator.manual_seed(SEED)
                original = cell.Loop(d, attention=bool(mode), change=40)
                rng = torch.get_rng_state()
                current, _ = train._initialize(cfg, None, "cpu")
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(original.state_dict(), current.state_dict(), atol=0, rtol=0)
                if mode:
                    fresh, _ = train._initialize(replace(cfg, attention=2), None, "cpu")
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertTrue(torch.equal(fresh.read.weight[7], fresh.read.weight[8]))
                    torch.testing.assert_close(fresh.read.weight[:8], original.read.weight, atol=0, rtol=0)
                # Ensure the parent row differs from the seed's initial draw.
                with torch.no_grad():
                    original.read.weight[7].mul_(-3)
                f = self.save("parent", original, cfg)
                parent_np = policy.load(f)[0]
                parent, _ = train._initialize(cfg, f, "cpu")
                candidate, _ = train._initialize(replace(cfg, attention=2 if mode else 0), f, "cpu")
                candidate_np = policy.load(
                    self.save("candidate", candidate, replace(cfg, attention=candidate.attention))
                )[0]
                self.assertEqual(candidate_np.count, parent_np.count + mode * d)
                self.assertEqual(len(candidate_np.arrays), 4)
                self.assertTrue(all(not a.flags.writeable for a in candidate_np.arrays))
                for sensors, motors in ((1, 1), (6, 2), (14, 4), (38, 6)):
                    packet = draw(d, sensors=sensors, motors=motors)
                    for model in (candidate, parent):
                        torch.testing.assert_close(result(model, packet), result(original, packet), atol=0, rtol=0)
                    for w in (parent_np, candidate_np):
                        for a, b in zip(forward_np(w, packet), forward_np(parent_np, packet), strict=True):
                            np.testing.assert_array_equal(a, b)

    def test_direct_and_recurrent_gradients(self):
        tied = cell.Loop(13, attention=True).double()
        split = cell.Loop(13, attention=2).double()
        split.load_state_dict({**tied.state_dict(), "read.weight": tied.read.weight.detach()[list(range(8)) + [7]]})
        packet = draw(13, dtype=torch.float64)
        h = packet[0]
        vote = split.motor(split.read(h))
        g = torch.autograd.grad(vote.square().sum(), split.read.weight)[0]
        self.assertGreater(float(g[7].abs().max()), 1e-8)
        self.assertEqual(int(g[8].count_nonzero()), 0)
        state, _out = split(*packet)
        g = torch.autograd.grad(state.square().sum(), split.read.weight)[0]
        self.assertGreater(float(g[8].abs().max()), 1e-8)
        self.assertEqual(int(g[7].count_nonzero()), 0)
        for net in (tied, split):
            state, _, command = result(net, packet)
            (command.square().sum() + state.square().mean()).backward()
        torch.testing.assert_close(split.read.weight.grad[7:9].sum(0), tied.read.weight.grad[7], rtol=1e-12, atol=1e-12)
        for a, b in zip(split.mix.parameters(), tied.mix.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)
        with torch.no_grad():
            split.read.weight[8].add_(2)
            self.assertTrue(torch.equal(vote, split.motor(split.read(h))))
            state2, _ = split(*packet)
            self.assertFalse(torch.equal(state, state2))
            split.read.weight[7].sub_(2)
            self.assertTrue(torch.equal(state2, split(*packet)[0]))
            self.assertFalse(torch.equal(vote, split.motor(split.read(h))))

    def test_packed_factored_grouped_unpacked(self):
        for cls in (pulse.Packed, Factored, GroupLoop):
            models = [cell.Loop(13, attention=2, change=40, time_feature=True).double() for _ in range(2)]
            with torch.no_grad():
                for m in models:
                    m.read.weight[8].add_(torch.randn_like(m.read.weight[8]))
            net = cls(models)
            packet = draw(13, dtype=torch.float64)
            actual = result(net, packet)
            separate = [result(m, [v[2 * i : 2 * i + 2] for v in packet]) for i, m in enumerate(models)]
            expected = tuple(torch.cat(t) for t in zip(*separate, strict=True))
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            if cls is GroupLoop:
                continue
            for values in (actual, expected):
                sum(t.square().mean() for t in values).backward()
            for name, p in net.named_parameters():
                ref = torch.stack([m.get_parameter(name.replace("_", ".")).grad for m in models])
                torch.testing.assert_close(p.grad, ref, rtol=1e-12, atol=1e-12)
            self.assertTrue(torch.isfinite(net.limit(0.5)).all())
            before = torch.get_rng_state()
            for i, m in enumerate(models):
                torch.testing.assert_close(net.unpack(i).state_dict(), m.state_dict(), atol=0, rtol=0)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_numpy_after_divergence_and_reload(self):
        worst = 0
        for cfg in (self.split, replace(self.split, clock="marked")):
            net, _ = train._initialize(cfg, None, "cpu")
            with torch.no_grad():
                net.read.weight[8].normal_()
            f = self.save("diverged", net, cfg)
            np_net, _ = policy.load(f)
            loaded, _ = train._initialize(cfg, f, "cpu")
            torch.testing.assert_close(net.state_dict(), loaded.state_dict(), atol=0, rtol=0)
            for sensors, motors in ((6, 2), (9, 3), (38, 4)):
                packet = draw(13, sensors=sensors, motors=motors)
                for a, b in zip(forward_np(np_net, packet), result(loaded, packet), strict=True):
                    b = b.detach().numpy()
                    np.testing.assert_allclose(a, b, atol=2e-6, rtol=3e-6)
                    worst = max(worst, float(np.max(np.abs(a - b))))
            # Active paths use a pooled summary over all paths, including inactive ones.
            agent = imagine.Futures(np_net, 3, 2, [SEED], paths=2)
            agent.receive([[0.2, -0.4, 0.9]], [0.5], noise=[[[0.2, 0.4], [-0.8, 0.2]]])
            old_h = agent.h.copy()
            old_y = agent.out.copy()
            cond = agent.candidates()[:, 0]
            dx = old_y[:, :3, :, 1].mean(-1) / 5
            dr = old_y[:, :3, :, 2].mean((1, 2)) / 5
            expected = np_net.advance(
                old_h,
                agent.x + np.tile(dx, (1, 2)),
                np.tile(dx, (1, 2)),
                agent.r + dr,
                dr,
                cond,
                agent.noise[:, 0],
                0.0,
                agent.price,
            )[0]
            agent.project(np.array([[True, False]]))
            np.testing.assert_allclose(agent.h[:, :3], expected[:, :3], atol=1e-7, rtol=1e-6)
            np.testing.assert_array_equal(agent.h[:, 3:], old_h[:, 3:])
        self.assertLess(worst, 1e-5)

    def test_private_forecasts_and_detached_gradients(self):
        net, _ = train._initialize(self.split, None, "cpu")
        with torch.no_grad():
            net.read.weight[8].normal_()
        w, _ = policy.load(self.save("private", net, self.split))
        packed = pulse.Packed([net])
        h, x, _, r, _, u, noise, _, _ = draw(13)
        price = torch.full_like(r, 0.25)
        command = u.tanh()
        for joint in (False, True):
            stream = policy.Stream(replace(w, query="joint" if joint else "single"), 5, 3, range(SEED, SEED + 4))
            stream.receive(x.numpy(), r[:, 0].numpy(), price=0.25, noise=noise.numpy())
            stream.h[:] = h.numpy()
            before = stream.h.copy(), stream.u.copy(), stream.proposal.copy()
            coupled = torch.ones(8, dtype=torch.bool) if joint else None
            args = packed, h, x, r, noise, price, command, -command, coupled
            results = pulse.shared_queries(*args)
            for (dx, dr, chance), action in zip(results, (command, -command), strict=True):
                expected = dx / 5, (r + dr / 5)[:, 0], torch.nn.functional.softplus(chance[:, 0]) / 5
                for a, b in zip(stream.forecast(action.numpy()), expected, strict=True):
                    np.testing.assert_allclose(a, b.detach().numpy(), atol=2e-6, rtol=3e-6)
            for old, new in zip(before, (stream.h, stream.u, stream.proposal), strict=True):
                np.testing.assert_array_equal(old, new)
            for detached in (False, True):
                read_only = torch.full((8,), detached, dtype=torch.bool)
                queries = pulse.shared_queries(*args, read_only=read_only)
                loss = sum(a.square().sum() for query in queries for a in query)
                g = torch.autograd.grad(loss, packed.read_weight)[0][0]
                self.assertEqual(int(g[7].count_nonzero()), 0)
                self.assertEqual(bool(g[8].count_nonzero()), not detached)
                self.assertGreater(int(g[1:4].count_nonzero()), 0)

    def test_invalid_shapes_modes_and_reverse_transfer(self):
        net, _ = train._initialize(self.split, None, "cpu")
        f = self.save("split", net, self.split)
        w, _ = policy.load(f)
        for kw in (
            {"attention": 1},
            {"attention": 3},
            {"attention": 2.0},
            {"read": w.read[:8]},
            {"read_bias": np.zeros(9, np.float32)},
        ):
            with self.assertRaises(ValueError):
                replace(w, **kw)
        with self.assertRaises(ValueError):
            train._initialize(self.cfg, f, "cpu")
        with self.assertRaises(ValueError):
            pulse.Packed([net, cell.Loop(13, change=40, attention=True)])
        with self.assertRaises(ValueError):
            cell.Loop(13, attention=3)
        with self.assertRaises(ValueError):
            replace(self.cfg, attention=3).shapes()

    def test_study_physics_control_and_reload(self):
        shapes = tuple(local_study.FAMILIES[k] for k in ("cold", "cold_clutter"))
        cfg = local_study.Study(
            SEED,
            lessons=(pulse.LESSONS[1], pulse.LESSONS[2]),
            shapes=shapes,
            width=13,
            batch=4,
            steps=8,
            pre=2,
            goals=2,
            factored=True,
            attention=2,
        )
        tied, _ = train._initialize(self.cfg, None, "cpu")
        f = self.save("fixed", tied, self.cfg)
        net = local_study.run(cfg, self.folder / "study", initial=f, report=2)
        loaded, saved_cfg = local_study.load(self.folder / "study", "control")
        self.assertEqual(cfg, saved_cfg)
        manifest = json.loads((self.folder / "study" / "manifest.json").read_text())
        stages, names = screen_archive._study(manifest)
        screen_archive._endpoints(self.folder / "study", manifest, stages, names)
        for bad in (0, 3, "2", 2.0, False):
            with self.assertRaises(ValueError):
                screen_archive._study(manifest | {"study": manifest["study"] | {"attention": bad}})
        legacy_cfg = dict(manifest["study"])
        del legacy_cfg["attention"]
        self.assertEqual(local_study.Study.from_dict(legacy_cfg).attention, 1)
        self.assertEqual(screen_archive._study(manifest | {"study": legacy_cfg}), (stages, names))
        torch.testing.assert_close(net.state_dict(), loaded.state_dict(), atol=0, rtol=0)
        self.assertTrue(((net.read_weight[:, 7] - net.read_weight[:, 8]).abs().sum(1) > 0).all())
