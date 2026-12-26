"""Recurrent network morphism, anonymous wire symmetries and fresh AdamW on CPU."""

import hashlib
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study, policy, pulse, train
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.widen import widen, widen_checkpoint


def _packet(h, *, private=False, internal=False):
    b, s, m = h.shape[:3]
    x = h.new_empty(b, s).normal_()
    r = h.new_empty((b, s, 1) if private else (b, 1)).normal_()
    u = h.new_empty((b, s, m) if private else (b, m)).uniform_(-1, 1)
    elapsed = h.new_full((b, 1, 1) if private else (b, 1), 0.0 if internal else 0.5)
    return x, torch.randn_like(x), r, torch.randn_like(r), u, torch.randn_like(u), elapsed, h.new_full((b, 1), 0.25)


@skipUnless(find_spec("torch"), "Torch training only")
class WidenTests(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(173)

    def test_histories_candidate_gate_and_attention(self):
        with torch.no_grad():
            for d, width, sensors, motors, attention in ((1, 2, 1, 1, 0), (5, 8, 7, 3, 1), (3, 11, 12, 4, 2)):
                with self.subTest(width=width):
                    net = Loop(d, attention=attention, change=40, time_feature=True).double()
                    if attention == 2:
                        net.read.weight[-1].normal_()  # The two attention rows must remain distinct.
                    wide = widen(net, width, seed=37)
                    index = torch.arange(width) % d
                    h = torch.randn(2, sensors, motors, d, dtype=torch.float64)
                    v = h[..., index]
                    for t in range(16):
                        args = _packet(h, private=t % 3 == 1, internal=t % 2 == 1)
                        pool = torch.randn_like(h) if t % 4 == 1 else None
                        h, out = net(h, *args, motor_pool=pool)
                        v, other = wide(v, *args, motor_pool=None if pool is None else pool[..., index])
                        for a, b in ((v, h[..., index]), (other, out), (wide.motor(other), net.motor(out))):
                            torch.testing.assert_close(a, b, atol=2e-14, rtol=0)

    def test_port_permutations_and_full_width(self):
        net = Loop(128, attention=1, change=40)
        wide = widen(net, 256)
        self.assertEqual(sum(p.numel() for p in wide.parameters()), 399880)
        with torch.no_grad():
            h = torch.zeros(2, 38, 4, 128)
            v = h.repeat(1, 1, 1, 2)
            shuffled = v.clone()
            s, m = torch.randperm(38), torch.randperm(4)
            for t in range(12):
                x, dx, r, dr, u, noise, elapsed, price = args = _packet(h, internal=t % 2 == 0)
                h, out = net(h, *args)
                v, other = wide(v, *args)
                shuffled, votes = wide(shuffled, x[:, s], dx[:, s], r, dr, u[:, m], noise[:, m], elapsed, price)
                for a, b in (
                    (v, h.repeat(1, 1, 1, 2)),
                    (other, out),
                    (wide.motor(other), net.motor(out)),
                    (shuffled, v[:, s][:, :, m]),
                    (votes, other[:, s][:, :, m]),
                    (wide.motor(votes), net.motor(out)[:, m]),
                ):
                    torch.testing.assert_close(a, b, atol=3e-6, rtol=0)

    def test_adam_separates_copies_only_with_asymmetric_split(self):
        net = Loop(12, attention=2, change=40).double()
        h = torch.zeros(2, 6, 3, 24, dtype=torch.float64)
        packets = [_packet(h) for _ in range(8)]
        for spread in (0, 0.5):
            wide = widen(net, 24, seed=173, spread=spread)
            opt = torch.optim.AdamW(wide.parameters(), lr=1e-4, weight_decay=0)
            v = h
            for args in packets:
                v, out = wide(v, *args)
            wide.motor(out).square().mean().backward()
            first, second = wide.mix.weight.grad.reshape(2, 2, 12, -1).unbind(1)
            opt.step()
            with torch.no_grad():
                v, _ = wide(h, *packets[0])
            if spread:
                self.assertGreater((first * second < 0).double().mean().item(), 0.01)
                self.assertGreater((v[..., :12] - v[..., 12:]).abs().max().item(), 1e-6)
            else:
                torch.testing.assert_close(first, second, atol=1e-14, rtol=0)
                torch.testing.assert_close(v[..., :12], v[..., 12:], atol=1e-12, rtol=0)

    def test_portable_checkpoint_stream_and_initialization(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        cfg = local_study.Study(seed=173, width=7, attention=2, pre=0, goals=3)
        net, _ = train._initialize(cfg.recipe(), None, "cpu")
        source = root / "narrow.npz"
        train.save(source, net, cfg.recipe(), 3, [[3, 1.0]])
        path = widen_checkpoint(source, root / "wide.npz", 16, seed=5)
        original, _ = policy.load(source)
        wider, meta = policy.load(path)
        self.assertEqual((meta["step"], meta["history"]), (0, []))
        self.assertEqual(meta["source"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(meta["source"]["widen"], {"from": 7, "to": 16, "seed": 5, "spread": 0.5})
        loaded, _ = train._initialize(replace(cfg, width=16).recipe(), path, "cpu")
        recovered = pulse.Packed([loaded]).unpack(0)
        for k, v in widen(net, 16, seed=5).state_dict().items():
            torch.testing.assert_close(v, recovered.state_dict()[k], atol=0, rtol=0)
        rng = np.random.default_rng(501)
        a, b = [policy.Stream(w, 6, 2, [13, 14]) for w in (original, wider)]
        for _ in range(24):
            x, r, command = (rng.uniform(-1, 1, shape) for shape in ((2, 6), (2,), (2, 2)))
            for stream in (a, b):
                stream.receive(x, r)
                stream.revise()
                stream.issue()
            np.testing.assert_allclose(a.h[..., np.arange(16) % 7], b.h, atol=3e-6, rtol=0)
            np.testing.assert_allclose(a.u, b.u, atol=3e-6, rtol=0)
            for first, second in zip(a.forecast(command), b.forecast(command), strict=True):
                np.testing.assert_allclose(first, second, atol=3e-6, rtol=0)
        with self.assertRaises(ValueError):
            widen_checkpoint(source, source, 16)

    def test_local_study_warm_start_and_reload(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        cfg = local_study.Study(
            seed=173,
            lessons=(pulse.LESSONS[0],),
            shapes=(local_study.BASIC,),
            width=8,
            batch=2,
            steps=4,
            pre=0,
            goals=1,
        )
        source = root / "narrow.npz"
        net, _ = train._initialize(cfg.recipe(), None, "cpu")
        train.save(source, net, cfg.recipe(), 0, [])
        path = widen_checkpoint(source, root / "wide.npz", 16, seed=173)
        wide = widen(net, 16, seed=173)
        for factored in (False, True):
            folder = root / str(factored)
            settings = replace(cfg, width=16, factored=factored)
            with redirect_stdout(StringIO()):
                local_study.run(settings, folder, initial=path)
            loaded, schedule = local_study.load(folder, "control")
            self.assertEqual(schedule, settings)
            self.assertFalse(torch.equal(loaded.unpack(0).read.weight, wide.read.weight))

    def test_source_rng_and_validation(self):
        net = Loop(5, attention=1).eval()
        net.mix.bias.requires_grad_(False)
        state = torch.get_rng_state()
        wide = widen(net, 10)
        other = widen(net, 10)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(wide.training)
        self.assertFalse(wide.mix.bias.requires_grad)
        self.assertFalse(torch.equal(wide.read.weight, widen(net, 10, seed=1).read.weight))
        for p, q, src in zip(wide.parameters(), other.parameters(), net.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
            self.assertNotEqual(p.data_ptr(), src.data_ptr())
        for width in (4, 5, 6.5, True):
            with self.assertRaises(ValueError):
                widen(net, width)
        for kw in ({"seed": -2}, {"spread": 1.5}, {"spread": float("nan")}):
            with self.assertRaises(ValueError):
                widen(net, 10, **kw)
        with self.assertRaises(TypeError):
            widen(pulse.Packed([net]), 10)
