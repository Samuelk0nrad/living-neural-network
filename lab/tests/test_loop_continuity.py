"""Cross the training boundaries for body and recurrent memory without changing inference."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import continuity as c
from lab.continual.loop import lifetime as l
from lab.continual.loop import lifetime_eval as e


class Design(TestCase):
    def test_equal_budgets_and_separate_study(self):
        self.assertEqual(len(l.TRAIN), 5)
        self.assertEqual(len(l.ALL_TRAIN), 8)
        self.assertEqual(set(c.LABELS), {"s64", "s4096", *l.COMPANION})
        self.assertEqual(e.PRIMARY, ("s256", "s1024", "s4096", "varied"))
        for i in l.FITS:
            self.assertEqual(len({l.path(k, i) for k in l.ALL}), 10)
            for k in l.COMPANION:
                self.assertEqual(l.schedule(k, i), l.schedule("s64", i))
                self.assertEqual(l.setting(k)["case"], k)
                reset = l.restarts(k, 16, 101)
                np.testing.assert_array_equal(reset, l.restarts("s4096" if k == "clear" else "s64", 16, 101))

    def test_each_row_has_a_different_donor_with_no_replacement(self):
        a = l.donors(16, 1234)
        self.assertEqual(a.shape, (64, 16))
        np.testing.assert_array_equal(a[0], np.arange(16))
        self.assertFalse((a[1:] == a[0]).any())
        np.testing.assert_array_equal(np.sort(a, axis=1), np.broadcast_to(a[0], a.shape))
        self.assertGreater(len(np.unique(a[1:], axis=0)), 1)
        np.testing.assert_array_equal(a, l.donors(16, 1234))
        self.assertFalse(np.array_equal(a, l.donors(16, 1235)))
        with self.assertRaises(ValueError):
            l.donors(1, 2345)

    def test_unaggregated_simple_effects_and_holm_family(self):
        s = np.arange(8) * 0.001
        values = {"s64": s, "hold": s + 0.02, "clear": s - 0.01, "s4096": s + 0.05, "exchange": s + 0.03}
        diff = c.effects(values)
        for k, v in {
            "memory": 0.04,
            "body": 0.01,
            "exchange": 0.03,
            "interaction": 0.04,
            "specific": 0.01,
            "memory_reset": 0.02,
            "memory_continue": 0.06,
            "body_clear": -0.01,
            "body_keep": 0.03,
        }.items():
            np.testing.assert_allclose(diff[k], v)
        records = {
            k: {g: {m: x.tolist() for m in ("blocks", "blocks_20", "blocks_late")} for g in ("main", "extra")}
            for k, x in values.items()
        }
        out = c.comparisons(records)
        self.assertEqual(set(out["primary"]), set(c.PRIMARY))
        self.assertEqual(set(out["diagnostics"]), set(c.SECONDARY))
        for test in out["primary"].values():
            self.assertEqual(test["adjusted"], 3 / 256)
            self.assertTrue(test["passed"])
        self.assertNotIn("passed", out["diagnostics"]["interaction"])
        with self.assertRaises(ValueError):
            c.effects({**values, "s64": s[:7]})


@skipUnless(find_spec("torch"), "Training environment required")
class Crossing(TestCase):
    def test_every_field_at_both_sides_of_an_internal_boundary(self):
        import torch

        from lab.continual.loop import lifetime_training as t
        from lab.continual.loop import online
        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(86124394)
        cfg = replace(l.schedule("s64", 1241), width=8, stream=86124394)
        net = Loop(8, attention=bool(cfg.attention), change=cfg.change)
        base = t.sample(cfg, "s64", 1)
        initial = online.begin(net, base.base)

        def filled(v):
            return torch.arange(1, cfg.batch + 1, dtype=v.dtype).reshape(-1, *([1] * (v.ndim - 1))).expand_as(v).clone()

        sentinel = online.Boundary(tuple(filled(v) for v in initial.world), *(filled(v) for v in initial[1:]))
        stale = online.Boundary(tuple(v * torch.nan for v in initial.world), *(v * torch.nan for v in initial[1:]))
        template = None
        for k in c.LABELS:
            tape = t.sample(cfg, k, 1)
            for name, array in base.frames.items():
                if name != "reset":
                    self.assertTrue(torch.equal(tape.frames[name], array))
            self.assertTrue(torch.equal(tape.price, base.price))
            for name, a in vars(base.base).items():
                if isinstance(a, torch.Tensor):
                    self.assertTrue(torch.equal(a, getattr(tape.base, name)))
            first, entry, draws = t.enter(net, tape, torch.tensor([0]), stale)
            self.assertTrue(all(torch.isfinite(v).all() for v in t.values(entry)))
            net.zero_grad(set_to_none=False)
            loss, stats, reward, calls = online.trajectory(net, first, cfg, price=tape.price, draws=draws, entry=entry)
            loss.backward()
            current = (stats, reward, calls, *[p.grad.clone() for p in net.parameters()])
            if template is None:
                template = current
            for a, b in zip(template, current, strict=True):
                self.assertTrue(torch.equal(a, b))
            for j in (1, 18, 63):
                env, entry, draws = t.enter(net, tape, torch.tensor([j]), sentinel)
                fresh = online.begin(net, env)
                expected = fresh if k in ("s64", "hold", "exchange") else sentinel
                for a, b in zip((*expected.world, *expected[2:]), (*entry.world, *entry[2:]), strict=True):
                    self.assertTrue(torch.equal(a, b))
                if k in ("s64", "clear"):
                    self.assertFalse(entry.h.any())
                elif k in ("hold", "s4096"):
                    self.assertTrue(torch.equal(entry.h, sentinel.h))
                else:
                    self.assertTrue(torch.equal(entry.h, sentinel.h[tape.frames["donor"][j]]))
                    self.assertFalse((entry.h == sentinel.h).any())
