"""Check grouped physical training against independent eager windows on CPU."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from lab.continual.loop import coverage


@skipUnless(find_spec("torch"), "Training environment required")
class CoverageGroup(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(10513)

    def jobs(self, case, count=2, batch=16):
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.preserve import freeze

        configs = [
            replace(coverage.schedule(case, i), batch=batch, width=8, steps=4, updates=32, bound=0.07)
            for i in coverage.FITS[:count]
        ]
        models = [Loop(c.width, attention=True, change=c.change) for c in configs]
        spec = coverage.setting(case)
        parents = [freeze(m) if spec.get("preserve") else None for m in models]
        return models, configs, spec, parents

    def identical(self, actual, expected, field):
        import torch

        self.assertEqual(actual.shape, expected.shape, field)
        self.assertEqual(actual.dtype, expected.dtype, field)
        if actual.detach().numpy().tobytes() != expected.detach().numpy().tobytes():
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=lambda info: f"{field}: {info}")
            self.fail(f"Byte mismatch for {field}")

    def test_completed_draws_keep_every_row_including_timed_fields(self):
        import torch

        from lab.continual.loop.coverage_group import GroupWindows
        from lab.continual.loop.cuda_windows import CudaWindows
        from lab.continual.loop.paired_batches import HALVES, TIMED

        for case in coverage.GPU:
            if case in HALVES:
                continue
            with self.subTest(case=case):
                models, configs, spec, parents = self.jobs(case)
                serial = [
                    CudaWindows(m, c, spec, parent=p, graph=False)
                    for m, c, p in zip(models, configs, parents, strict=True)
                ]
                grouped = GroupWindows(models, configs, spec, parents=parents, graph=False)
                batch = configs[0].batch
                for j in range(32 if case == "varied" else 16):
                    expected = [s._parts(j)[0] for s in serial]
                    rng = torch.get_rng_state()
                    parts = grouped._parts(j)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertEqual(len(parts), 1)
                    for lane, ref in enumerate(expected):
                        draw = parts[0]
                        start = lane * batch
                        rows = slice(start, start + batch)
                        self.assertEqual(draw.j, ref.j)
                        self.assertEqual(draw.cfg.batch, batch)
                        self.assertEqual(draw.cfg.auxiliary, ref.cfg.auxiliary)
                        self.assertIs(type(draw.env), type(ref.env))
                        self.assertEqual(vars(draw.env).keys(), vars(ref.env).keys())
                        for name, value in vars(ref.env).items():
                            actual = getattr(draw.env, name)
                            if torch.is_tensor(value):
                                self.identical(actual[:, rows] if name in TIMED else actual[rows], value, name)
                            elif name == "batch":
                                self.assertEqual(actual, len(draw.env.u))
                            else:
                                self.assertEqual(actual, value, name)
                        self.identical(draw.price[rows], ref.price, "price")
                        self.identical(draw.draws[:, rows], ref.draws, "opportunities")

    def compare(self, case, start, stop, count=2, batch=16):
        import torch

        from lab.continual.loop import train
        from lab.continual.loop.coverage_group import GroupWindows
        from lab.continual.loop.cuda_windows import CudaWindows

        models, configs, spec, parents = self.jobs(case, count, batch)
        serial = [
            CudaWindows(deepcopy(m), c, spec, parent=deepcopy(p), graph=False)
            for m, c, p in zip(models, configs, parents, strict=True)
        ]
        grouped = GroupWindows(models, configs, spec, parents=parents, graph=False)
        references = [s.net for s in serial]
        optimizers = [torch.optim.AdamW(m.parameters()) for m in (*references, *models)]
        cfg = configs[0]
        history = []
        for j in range(start, stop):
            expected = torch.stack([s(j) for s in serial])
            actual = grouped(j)
            self.assertEqual(actual.shape, (count, 5))
            self.identical(actual, expected, "statistics")
            history.append((actual, expected))
            for lane, (model, reference) in enumerate(zip(models, references, strict=True)):
                entry, ref = grouped.entries[0], serial[lane].entries[0]
                self.assertIsNone(grouped.entries[1])
                self.assertEqual(entry is None, ref is None)
                if ref is not None:
                    for a, b in zip((*entry.world, *entry[1:]), (*ref.world, *ref[1:]), strict=True):
                        self.assertFalse(a.requires_grad)
                        self.identical(a.narrow(0, lane * cfg.batch, cfg.batch), b, "carried state")
                for x, y in zip(model.parameters(), reference.parameters(), strict=True):
                    self.identical(x.grad, y.grad, f"raw gradient at {case} update {j} controller {lane}")
                own, other = optimizers[count + lane], optimizers[lane]
                rate = train._rate(cfg.lr, j, cfg.updates)
                # The grouped scheduler never combines norms or clips across models.
                self.identical(train._step(model, own, rate, 0.01), train._step(reference, other, rate, 0.01), "norm")
                for x, y in zip(model.parameters(), reference.parameters(), strict=True):
                    self.identical(x.grad, y.grad, "clipped gradient")
                    self.identical(x, y, "updated parameter")
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        self.identical(own.state[x][key], other.state[y][key], key)
        for actual, expected in history:
            self.identical(actual, expected, "old statistics")
        self.assertEqual(grouped.entries, [None, None])
        for s, parent in zip(serial, parents, strict=True):
            if parent is not None:
                for x, y in zip(parent.parameters(), s.args[1].parameters(), strict=True):
                    self.assertIsNone(x.grad)
                    self.identical(x, y, "frozen teacher")

    def test_complete_cycle_and_repeated_layouts(self):
        self.compare("gpu_lag", 0, 16, count=3)

    def test_registered_batch_size(self):
        self.compare("gpu_lag", 0, 8, count=3, batch=coverage.BATCH)

    def test_teacher_penalty_and_all_varied_mechanisms(self):
        self.compare("varied", 0, 32)

    def test_restart_at_group_boundaries_and_interleaved_carry(self):
        for case in ("attached_focus", "both_changes", "new_offset", "quiet", "reversed", "alternating", "ramped"):
            with self.subTest(case=case):
                self.compare(case, 8, 16)

    def test_reject_incompatible_schedules_aliases_and_partial_resume(self):
        import torch

        from lab.continual.loop.coverage_group import GroupWindows

        models, configs, spec, parents = self.jobs("preserve")
        for bad in (None, parents[:1], models, parents[:1] * 2, [parents[0], None]):
            with self.assertRaises(ValueError):
                GroupWindows(models, configs, spec, parents=bad, graph=False)
        shared = deepcopy(parents)
        shared[0].mix.weight = torch.nn.Parameter(models[0].mix.weight.detach(), requires_grad=False)
        with self.assertRaises(ValueError):
            GroupWindows(models, configs, spec, parents=shared, graph=False)
        spec = coverage.setting("gpu_lag")
        before = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            GroupWindows(models, [replace(c, batch=8) for c in configs], spec, graph=False)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for m in models for p in m.parameters()))
        for nets, jobs in (
            (models[:1] * 2, configs),
            (models, configs[:1]),
            (models, configs[:1] * 2),
            (models, [configs[0], replace(configs[1], bound=1.0)]),
            (models, [replace(c, width=16) for c in configs]),
        ):
            with self.assertRaises(ValueError):
                GroupWindows(nets, jobs, spec, graph=False)
        for case in ("split", "blended"):
            with self.assertRaises(ValueError):
                GroupWindows(models, configs, coverage.setting(case), graph=False)
        with self.assertRaises(ValueError):
            GroupWindows(models, configs, spec, parents=parents, graph=False)
        with self.assertRaises(ValueError):
            GroupWindows(models, configs, spec)
        ordered = GroupWindows(models, configs, coverage.setting("alternating"), graph=False)
        for j in (1, 4, 32):
            with self.assertRaises(ValueError):
                ordered(j)
        ordered(8)
        with self.assertRaises(ValueError):
            ordered(10)
