"""Use tiny synthetic lives to check draw order, state ownership and CUDA replay."""

import os
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from lab.continual.loop import coverage

TORCH = find_spec("torch") is not None
CUDA = os.environ.get("LAB_CUDA_WINDOWS_TESTS") == "1"


def _recipe(case, updates):
    cfg = coverage.schedule(case, 1240)
    if case not in ("focus", "attached_focus"):
        # Include a repeated ordinary layout, with fresh draws for each use.
        cfg = replace(cfg, layouts=",".join(["8x2"] * 4 + ["4x2"] * 3 + ["5x1"]))
    return replace(cfg, batch=8, width=8, steps=4, updates=updates, bound=0.07, stream=1_827_314)


def _model(cfg, device):
    from lab.continual.loop.cell import Loop

    return Loop(cfg.width, attention=True, change=cfg.change).to(device)


def _parent(net, case):
    from lab.continual.loop.preserve import freeze

    return freeze(net) if coverage.setting(case).get("preserve") else None


def _reference(net, cfg, case):
    from lab.continual.loop.paired_batches import PairedBatches
    from lab.continual.loop.rigs import Windows

    if case in coverage.ORDERS:
        return PairedBatches(net, cfg, case)
    spec = coverage.setting("lag" if case in coverage.RESTARTS else case)
    parent = _parent(net, case)
    layouts = {
        (s, m, v): Windows(net, replace(cfg, sensors=s, motors=m, variety=v), spec, parent=parent)
        for s, m, v in dict.fromkeys(cfg.batches())
    }
    batches = tuple(layouts[k] for k in cfg.batches())
    return lambda j: batches[j % len(batches)](j)


class _Fixture(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(85903)

    def compare(self, reference, observed, a, b, steps):
        import torch

        history, saved = [], []
        cuda = next(a.parameters()).is_cuda
        rng = torch.cuda.get_rng_state() if cuda else None
        for j in range(steps):
            expected = reference(j)
            host = torch.get_rng_state()
            if cuda and j == 3:
                # The captured addresses must survive a caller clearing .grad.
                b.zero_grad(set_to_none=True)
            stats = observed(j)
            self.assertTrue(torch.equal(host, torch.get_rng_state()))
            if cuda:
                self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
            torch.testing.assert_close(stats, expected, rtol=0, atol=0)
            history.append(stats)
            saved.append(stats.clone())
            with torch.no_grad():
                for x, y in zip(a.parameters(), b.parameters(), strict=True):
                    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
                    # The next replay sees new weights and a changed student.
                    x.add_(x.grad, alpha=-0.01)
                    y.add_(y.grad, alpha=-0.01)
            for entry in observed.entries:
                if entry is not None:
                    self.assertFalse(any(t.requires_grad for t in (*entry.world, *entry[1:])))
        self.assertTrue(torch.equal(torch.stack(history), torch.stack(saved)))
        self.assertEqual(observed.entries, [None, None])


@skipUnless(TORCH, "Training environment required")
class HostTapes(_Fixture):
    def test_device_inputs_keep_original_fields_and_separate_initial_rewards(self):
        import torch

        from lab.continual.loop.cuda_windows import CudaWindows, _Slot

        for case in ("new_offset", "both_changes", "quiet", "varied"):
            cfg = _recipe(case, 32 if case == "varied" else 8)
            net = _model(cfg, "cpu")
            loader = CudaWindows(net, cfg, coverage.setting(case), parent=_parent(net, case), graph=False)
            cache = {}
            for j in range(cfg.updates):
                draw = loader._draw(j)
                key = type(draw.env), draw.cfg
                if key not in cache:
                    cache[key] = _Slot(draw, "cpu")
                slot = cache[key]
                slot.load(net, draw, None)
                self.assertEqual(vars(draw.env).keys(), vars(slot.env).keys())
                for name, value in vars(draw.env).items():
                    copied = getattr(slot.env, name)
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(value, copied), (case, j, name))
                    else:
                        self.assertEqual(value, copied)
                self.assertTrue(torch.equal(draw.price, slot.price))
                self.assertTrue(torch.equal(draw.draws, slot.draws))
                if slot.rig:
                    self.assertNotEqual(slot.entry.last.data_ptr(), slot.entry.r.data_ptr())
                    self.assertNotEqual(slot.entry.h.data_ptr(), slot.exit.h.data_ptr())
                    self.assertNotEqual(slot.entry.world[-1].data_ptr(), slot.entry.u.data_ptr())
                    self.assertNotEqual(slot.entry.world[-1].data_ptr(), slot.env.u.data_ptr())
            self.assertEqual(len(cache), 5 if case == "varied" else 3)

    def test_reject_partial_groups_and_incompatible_specs(self):
        from lab.continual.loop.cuda_windows import CudaWindows

        cfg = _recipe("lag", 16)
        net = _model(cfg, "cpu")
        for case in ("lag", "split", "blended", "alternating", "reversed"):
            loader = CudaWindows(net, cfg, coverage.setting(case), graph=False)
            for j in (-8, 1, 3, 16, *([4] if case != "lag" else [])):
                with self.assertRaises(ValueError):
                    loader(j)
        for spec in (coverage.setting("preserve"), coverage.setting("lag") | {"version": -1}):
            with self.assertRaises(ValueError):
                CudaWindows(net, cfg, spec, graph=False)
        with self.assertRaises(ValueError):
            CudaWindows(net, cfg, coverage.setting("lag"))
        with self.assertRaises(ValueError):
            CudaWindows(net, replace(cfg, batch=3), coverage.setting("split"), graph=False)


@skipUnless(TORCH, "Training environment required")
class HostObjectives(_Fixture):
    def test_eager_matches_original_windows_and_paired_batches(self):
        from lab.continual.loop.cuda_windows import CudaWindows

        cases = (*coverage.TRAIN, *coverage.FOLLOWUP, *coverage.ATTACHED, *coverage.GROUPING, *coverage.CHANGES)
        for case in cases:
            with self.subTest(case=case):
                cfg = _recipe(case, 32 if case == "varied" else 8)
                a = _model(cfg, "cpu")
                b = deepcopy(a)
                eager = CudaWindows(b, cfg, coverage.setting(case), parent=_parent(b, case), graph=False)
                self.compare(_reference(a, cfg, case), eager, a, b, cfg.updates)
                with self.assertRaises(ValueError):
                    eager(0)

    def test_blended_keeps_distinct_saved_states_and_reuses_the_same_graph_inputs(self):
        import torch

        from lab.continual.loop.cuda_windows import CudaWindows

        cfg = _recipe("blended", 8)
        net = _model(cfg, "cpu")
        actual = CudaWindows(net, cfg, coverage.setting("blended"), graph=False)
        expected = _reference(deepcopy(net), cfg, "blended")
        for j in range(8):
            expected(j)
            actual(j)
            for a, b in zip(actual.entries, expected.entries, strict=True):
                if b is None:
                    self.assertIsNone(a)
                else:
                    for x, y in zip((*a.world, *a[1:]), (*b.world, *b[1:]), strict=True):
                        self.assertTrue(torch.equal(x, y))
        self.assertEqual(len(actual.programs), 2)


@skipUnless(TORCH and CUDA, "Opt in with LAB_CUDA_WINDOWS_TESTS=1 on a CUDA host")
class CudaReplay(_Fixture):
    def setUp(self):
        super().setUp()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.enterContext(torch.random.fork_rng(devices=[torch.cuda.current_device()]))

    def test_graph_matches_eager_across_shapes_and_parent_replay(self):
        from lab.continual.loop.cuda_windows import CudaWindows

        for case, count in (("varied", 5), ("new_offset", 3), ("quiet", 3), ("attached_focus", 1)):
            with self.subTest(case=case):
                cfg = _recipe(case, 32 if case == "varied" else 16)
                a = _model(cfg, "cuda")
                b = deepcopy(a)
                eager = CudaWindows(a, cfg, coverage.setting(case), parent=_parent(a, case), graph=False)
                replay = CudaWindows(b, cfg, coverage.setting(case), parent=_parent(b, case))
                self.compare(eager, replay, a, b, cfg.updates)
                self.assertEqual(len(replay.programs), count)
                self.assertTrue(all(g.graph is not None for g in replay.programs.values()))

    def test_paired_graph_resets_gradients_once_per_update(self):
        from lab.continual.loop.cuda_windows import CudaWindows

        for case in ("split", "blended"):
            with self.subTest(case=case):
                cfg = _recipe(case, 16)
                a = _model(cfg, "cuda")
                b = deepcopy(a)
                eager = CudaWindows(a, cfg, coverage.setting(case), graph=False)
                replay = CudaWindows(b, cfg, coverage.setting(case))
                self.compare(eager, replay, a, b, cfg.updates)
                self.assertEqual(len(replay.programs), 3 if case == "split" else 2)

    def test_resume_restores_identical_metrics_weights_and_adam_moments(self):
        import torch

        from lab.continual.loop.cuda_windows import CudaWindows

        def finish(net, optimizer, loader, start, stop):
            history = []
            for j in range(start, stop):
                stats = loader(j)
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                history.append(torch.cat((stats, norm[None])))
            fields = [torch.stack(history)]
            for p in net.parameters():
                state = optimizer.state[p]
                fields.extend((p, state["step"], state["exp_avg"], state["exp_avg_sq"]))
            return [x.detach().cpu().numpy().tobytes() for x in fields]

        for case, cut in (("focus", 4), ("blended", 8)):
            with self.subTest(case=case):
                cfg = _recipe(case, 2 * cut)
                a = _model(cfg, "cuda")
                optimizer = torch.optim.AdamW(a.parameters(), lr=cfg.lr, fused=True)
                original = CudaWindows(a, cfg, coverage.setting(case))
                finish(a, optimizer, original, 0, cut)
                b = _model(cfg, "cuda")
                b.load_state_dict(a.state_dict())
                restored = torch.optim.AdamW(b.parameters(), lr=cfg.lr, fused=True)
                restored.load_state_dict(deepcopy(optimizer.state_dict()))
                expected = finish(a, optimizer, original, cut, cfg.updates)
                resumed = CudaWindows(b, cfg, coverage.setting(case))
                self.assertEqual(finish(b, restored, resumed, cut, cfg.updates), expected)
