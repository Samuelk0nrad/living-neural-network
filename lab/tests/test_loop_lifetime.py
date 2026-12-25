"""Continuous physical and recurrent state, paired timing and long visit verification."""

from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, capacity, cohort, policy
from lab.continual.loop import lifetime as study
from lab.continual.loop import lifetime_eval as ev
from lab.continual.loop import lifetime_transfer as transfer


class Lengths(TestCase):
    def test_equal_bodies_ticks_and_updates(self):
        for i in study.FITS:
            parent = capacity.schedule("expanded", i, "online")
            for k in study.TRAIN:
                cfg = study.schedule(k, i)
                self.assertEqual(cfg, replace(parent, batch=16, steps=64, updates=240, lr=0.000175, stream=1220000 + i))
                self.assertEqual(cfg.batch * cfg.steps * cfg.updates * study.PARTS, 15728640)
                self.assertEqual(cfg.batches(), parent.batches())
            self.assertEqual(study.initial(i), capacity.path("expanded", i, "online"))
        fields = [
            (100000 * study.schedule("varied", i).stream + j) % 2**32
            for i, j in product(study.FITS, range(study.UPDATES))
        ]
        self.assertEqual(len(fields), len(set(fields)))
        with self.assertRaises(ValueError):
            study.schedule("s64", 1248)
        with self.assertRaises(ValueError):
            study.setting("longer")

    def test_exact_time_balance_and_mixed_permutations(self):
        for case, n in zip(study.TRAIN, (1024, 256, 64, 16, 340), strict=True):
            for seed in range(12):
                mask = study.restarts(case, 16, seed)
                self.assertEqual(mask.dtype, bool)
                self.assertEqual(mask.shape, (64, 16))
                self.assertEqual(mask.sum(), n)
                self.assertTrue(mask[0].all())
                lengths = np.concatenate([np.diff(np.r_[np.flatnonzero(row), 64]) for row in mask.T])
                values, counts = np.unique(lengths, return_counts=True)
                if case == "varied":
                    np.testing.assert_array_equal(values, [1, 4, 16, 64])
                    np.testing.assert_array_equal(values * counts, [256] * 4)
                else:
                    np.testing.assert_array_equal(values, [study.FIXED[case]])
        self.assertFalse(np.array_equal(study.restarts("varied", 16, 1), study.restarts("varied", 16, 2)))
        with self.assertRaises(ValueError):
            study.restarts("varied", 6, 1)

    def test_independent_held_out_starts(self):
        groups = [ev.starts(i) for i in study.FITS] + [
            transfer.starts(s, i) for s, i in product(transfer.SUITES, study.FITS)
        ]
        self.assertEqual(len({n for g in groups for n in g}), 3 * 8 * 8)
        self.assertEqual(len(study.CASES), 7)
        self.assertEqual(ev.LENGTH, 4 * study.STEPS * study.PARTS // 2)
        self.assertEqual(ev.WINDOWS, (32, 128, 250, 512, 2048, 4096, 8192))
        self.assertEqual(ev.PRIMARY, study.TRAIN[1:])


class Measurements(TestCase):
    def setUp(self):
        dims = (len(archive.BODIES), len(archive.DELAYS))
        r = np.random.default_rng(9283)
        requests = r.integers(0, 2, size=(*dims, ev.LENGTH, cohort.LIVES), dtype=np.uint8)
        self.packed = np.packbits(requests, axis=2, bitorder="little")
        self.hashes = r.integers(0, 256, size=(*dims, 32), dtype=np.uint8)
        self.v = np.zeros((*dims, len(ev.WINDOWS), cohort.LIVES, len(ev.FIELDS)))
        for j, n in enumerate(ev.WINDOWS):
            self.v[:, :, j, :, 5] = 1 + requests[:, :, :n].mean(2)
            self.v[:, :, j, :, 3] = j

    def test_archive_rejects_misaligned_counts_crashes_scores_and_digests(self):
        ev.check(self.v, self.packed, self.hashes)
        for field, value in ((0, 0.45), (1, 0.5), (2, -0.5), (3, 0), (4, 1.1), (5, 1.0), (6, 2.0), (7, np.nan)):
            a = self.v.copy()
            a[0, 0, -1, 1, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                ev.check(a, self.packed, self.hashes)
        bad = self.packed.copy()
        bad[1, 0, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            ev.check(self.v, bad, self.hashes)
        with self.assertRaises(ValueError):
            ev.check(self.v, self.packed, np.zeros_like(self.hashes))
        with self.assertRaises(ValueError):
            ev.check(self.v, self.packed, self.hashes[:, :1])

    def test_pairing_order_aggregation_and_separate_transfer(self):
        v = np.stack([self.v] * len(study.FITS))
        rows = {}
        for i, k in enumerate(study.CASES):
            a = v.copy()
            a[:, :7, ..., 0] = i / 10
            a[:, 7:, ..., 0] = -i / 10
            a[:, 0, ..., 0] += 0.07
            a[:, :7, ..., 2] = 0.04
            rows[k] = ev.describe(a)
            self.assertAlmostEqual(rows[k]["main"]["reward"][-1], i / 10 + 0.01)
            self.assertAlmostEqual(rows[k]["extra"]["reward"][-1], -i / 10)
            self.assertAlmostEqual(rows[k]["main"]["late"], 0.04)
        tests = ev.comparisons(rows)
        self.assertEqual(list(tests["primary"]), list(ev.PRIMARY))
        self.assertAlmostEqual(tests["primary"]["s4096"]["gain"], 0.3)
        self.assertAlmostEqual(tests["primary"]["s4096"]["adjusted"], 4 / 256)
        self.assertTrue(tests["primary"]["varied"]["passed"])
        self.assertEqual(tests["extra"]["s4096"]["negative"], 8)
        self.assertNotIn("passed", tests["extra"]["s4096"])
        self.assertEqual(len(tests["expanded"]), 5)
        with self.assertRaises(ValueError):
            ev.describe(v[:7])

    def test_external_task_and_domain_averages_differ(self):
        for key, (suite, _) in transfer.SUITES.items():
            shape = (8, len(study.ALL), len(suite.TASKS), 2, 8, 4)
            x = np.zeros(shape)
            x[:, 3, 2, :, :, 0] = 1.0
            result = transfer.summarize(key, x)
            expected = 1 / len(suite.TASKS)
            self.assertAlmostEqual(result["records"]["s256"]["mean"], expected)
            self.assertEqual(result["comparisons"]["s256"]["positive"], 8)
            self.assertAlmostEqual(result["comparisons"]["s256"]["gain"], expected)
            self.assertNotIn("passed", result["comparisons"]["s256"])
            if key == "standard":
                self.assertNotEqual(result["records"]["s256"]["equal_domains"], expected)
            with self.assertRaises(ValueError):
                transfer.summarize(key, x[1:])

    def test_evaluator_checks_the_20_second_prefix_and_command_digest(self):
        def new_net(bias=0.0):
            d = 4

            def z(*dims):
                return np.zeros(dims, dtype=np.float32)

            out = z(8)
            out[0] = bias
            return policy.Weights(z(2 * d, 3 * d + 8), z(2 * d), z(8, d), out, attention=True, change=40.0)

        job = (new_net(), "arm", [913151, 913152], 40)
        with (
            patch.object(ev, "WINDOWS", (32, 128, 250, 256)),
            patch.object(ev, "LENGTH", 256),
            patch.object(ev.Trace, "windows", ev.WINDOWS),
        ):
            a, b, c = ev.visit(job)
            self.assertEqual(a.shape, (4, 2, 8))
            self.assertEqual(b.shape, (32, 2))
            self.assertEqual(c.shape, (32,))
            again = ev.visit(job)
            for x, y in zip((a, b, c), again, strict=True):
                np.testing.assert_array_equal(x, y)
            self.assertFalse(np.array_equal(c, ev.visit((new_net(0.01), *job[1:]))[2]))


@skipUnless(find_spec("torch"), "Training environment required")
class Training(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(61794855)
        self.cfg = replace(
            study.schedule("varied", 1244),
            batch=4,
            width=8,
            updates=2,
            seed=61794855,
            stream=61794855,
            layouts="4x2,5x1",
        )
        self.net = Loop(width=self.cfg.width, attention=bool(self.cfg.attention), change=self.cfg.change)

    def test_same_bodies_draws_reversals_and_world_goals_before_acting(self):
        import torch

        from lab.continual.loop import lifetime_training as t
        from lab.continual.loop import online

        cfg = replace(self.cfg, batch=16, stream=61794863)
        before = torch.random.get_rng_state()
        base = t.sample(cfg, "s64", 0)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(torch.equal(base.price, t.sample(cfg, "s64", 1).price))
        self.assertTrue(base.base.near.any() and (~base.base.near).any())
        for case in study.TRAIN:
            tape = t.sample(cfg, case, 0)
            for a, b in zip(base.tensors(), tape.tensors(), strict=True):
                if a is not base.frames["reset"]:
                    self.assertTrue(torch.equal(a, b))
            self.assertTrue((tape.frames["drift"][:, tape.base.near.flatten()] == 0).all())
            self.assertTrue((tape.frames["switched"][:, tape.base.near.flatten()] == -1).all())
            start = online.begin(self.net, tape.base)
            old = online.Boundary(
                tuple(torch.ones_like(v) * 2 for v in start.world), *(torch.ones_like(v) * 2 for v in start[1:])
            )
            goal = tape.base.goal.clone()
            axes = tape.base.axes.clone()
            for j in range(study.PARTS):
                env, entry, draws = t.enter(self.net, tape, torch.tensor([j]), old)
                self.assertTrue(torch.equal(env.goal, goal))
                self.assertTrue(torch.equal(draws, tape.frames["draws"][j]))
                self.assertTrue(torch.equal(axes, env.axes))
                self.assertTrue(torch.equal(env.start_angle, tape.base.start_angle))
                reset = tape.frames["reset"][j, :, 0]
                fresh = online.begin(self.net, env)
                for a, b, c in zip(t.values(entry), t.values(fresh), t.values(old), strict=True):
                    self.assertTrue(torch.equal(a[reset], b[reset]))
                    self.assertTrue(torch.equal(a[~reset], c[~reset]))
                axes = torch.where((env.change >= 0)[:, :, None], -axes, axes)
                for tick in range(cfg.steps):
                    goal = torch.where(env.switched == tick, env.target, goal + 0.5 * env.drift)
                    self.assertTrue((goal.abs() <= 1.60001).all())
                old = old._replace(world=(*old.world[:4], goal, old.world[5]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_resume_and_carry_over_changes_of_layout(self):
        import torch

        from lab.continual.loop import train

        root = Path(self.enterContext(TemporaryDirectory()))
        parent = root / "parent.npz"
        train.save(parent, self.net, self.cfg, 0, [])

        def fit(dest, stop=None, case="varied"):
            return train.fit(
                self.cfg,
                root / dest,
                device="cpu",
                graph=False,
                report=1,
                initial=parent,
                stop=stop,
                resume=True,
                record_clipping=True,
                lifetime=study.setting(case),
            )

        # Two short pieces exercise the same recovery path without a full 64-chunk training step.
        with patch.object(study, "PARTS", 2):
            full, h = fit("full", case="s4096")
            fit("split", stop=1, case="s4096")
            with self.assertRaisesRegex(ValueError, "Incompatible training history"):
                fit("split", case="s64")
            resumed, after = fit("split", case="s4096")
            self.assertEqual(h, after)
            for a, b in zip(full.parameters(), resumed.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual((root / "full" / "step-2.npz").read_bytes(), (root / "split" / "step-2.npz").read_bytes())

    def test_accumulating_chunk_gradients_matches_a_single_trajectory_with_the_same_cuts(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.practice import Practice

        class Piece:
            def __init__(self, parent, offset):
                self.parent = parent
                self.offset = offset
                self.noise = parent.noise[offset : offset + 64]
                self.commands = parent.commands[offset : offset + 64]

            def __getattr__(self, key):
                return getattr(self.parent, key)

            def observe(self, state, i=0, **kw):
                return self.parent.observe(state, self.offset + i, **kw)

            def issued(self, cmd, i):
                return self.parent.issued(cmd, self.offset + i)

            def step(self, state, cmd, i, **kw):
                return self.parent.step(state, cmd, self.offset + i, **kw)

            def feedback(self, r, i):
                return self.parent.feedback(r, self.offset + i)

        def gradients():
            return torch.cat([p.grad.detach().flatten().clone() for p in self.net.parameters()])

        cfg = replace(self.cfg, clock="chunk64", steps=128)
        env = Practice(cfg.batch, 128, cfg.sensors, cfg.motors, "cpu", variety=4, fast=1)
        draws = torch.rand(64, cfg.batch, 2)
        price = torch.rand(cfg.batch, 1)
        loss, _, reward, calls = online.trajectory(self.net, env, cfg, price=price, draws=draws)
        loss.backward()
        target = gradients()
        self.net.zero_grad(set_to_none=False)
        old = None
        for offset in (0, 64):
            row = []
            start = offset // 2
            piece = Piece(env, offset)
            loss, _, actual, used = online.trajectory(
                self.net, piece, self.cfg, price=price, draws=draws[start : start + 32], entry=old, record=row.append
            )
            self.assertTrue(torch.equal(actual, reward[offset : offset + 64]))
            self.assertTrue(torch.equal(used, calls[start : start + 32]))
            world, *rest = row[0]
            old = online.Boundary(tuple(v.detach() for v in world), *(v.detach() for v in rest))
            loss.backward()
        self.assertGreater(float(target.norm()), 0.0)
        self.assertLess(float((gradients() / 2 - target).norm() / target.norm()), 1e-5)

    def test_source_history_and_unchanged_network_shape(self):
        from lab.continual.loop import train
        from lab.continual.loop.cell import Loop

        parent = study.initial(1240)
        cfg = study.schedule("varied", 1240)
        net = Loop(width=cfg.width, attention=bool(cfg.attention), change=cfg.change)
        path = Path(self.enterContext(TemporaryDirectory())) / "sample.npz"
        rows = [[n] + [0.2] * 8 for n in range(12, 241, 12)]
        src = {
            "sha256": archive.digest(parent),
            "seed": 1240,
            "step": capacity.step("expanded", 1240, "online"),
            "lifetime": study.setting("varied"),
        }
        train.save(path, net, cfg, 240, rows, src)
        self.assertEqual(study.model("varied", 1240, file=path).count, 399880)
        with self.assertRaises(ValueError):
            study.model("s64", 1240, file=path)
        with self.assertRaises(ValueError):
            study.model("varied", 1241, file=path)
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["mix.weight"][0, 0] = np.inf
        archive.output(path, **arrays)
        with self.assertRaises(ValueError):
            study.model("varied", 1240, file=path)
