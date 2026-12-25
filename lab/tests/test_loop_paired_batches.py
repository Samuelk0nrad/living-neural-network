"""Reordered and mixed practice must use the exact same examples as Lag."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import coverage, practice_order


@skipUnless(find_spec("torch"), "Training environment required")
class PairedPractice(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(11727)
        # Equal batch and time lengths expose row slicing based on shape alone.
        self.cfg = replace(
            coverage.schedule("lag", 1240), batch=8, steps=8, updates=16, width=12, bound=0.04, stream=1890555
        )
        self.net = Loop(self.cfg.width, attention=True, change=self.cfg.change)

    def test_require_complete_groups_and_an_unbroken_sequence(self):
        from lab.continual.loop.paired_batches import PairedBatches

        for overrides in ({"batch": 7}, {"updates": 12}, {"layouts": "8x2"}, {"layouts": ",".join(["6x2"] * 8)}):
            with self.assertRaises(ValueError):
                PairedBatches(self.net, replace(self.cfg, **overrides), "blended")
        with self.assertRaises(ValueError):
            PairedBatches(self.net, self.cfg, "unknown")
        with self.assertRaises(ValueError):
            PairedBatches(self.net, replace(self.cfg, batch=3), "split")
        loader = PairedBatches(self.net, self.cfg, "alternating")
        for j in (-8, 1, 4, 16):
            with self.assertRaises(ValueError):
                loader(j)
        loader(0)
        for j in (0, 2, 8):
            with self.assertRaises(ValueError):
                loader(j)

    def test_whole_batches_match_original_draws_and_adam_moments(self):
        import torch

        from lab.continual.loop.paired_batches import PairedBatches

        for case, slots in (
            ("reversed", [4, 5, 6, 7, 0, 1, 2, 3]),
            ("alternating", [0, 4, 1, 5, 2, 6, 3, 7]),
        ):
            expected, actual = deepcopy(self.net), deepcopy(self.net)
            windows = practice_order.windows(expected, self.cfg)
            loader = PairedBatches(actual, self.cfg, case)
            updates = [torch.optim.AdamW(net.parameters(), fused=False) for net in (expected, actual)]
            for j, slot in enumerate(slots + [8 + s for s in slots]):
                metrics = windows[slot](slot)
                state = torch.get_rng_state()
                self.assertTrue(torch.equal(loader(j), metrics))
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                for net, optimizer in zip((expected, actual), updates, strict=True):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
                    optimizer.param_groups[0]["lr"] = practice_order.rate(self.cfg, j)
                    optimizer.step()
                self.assertEqual(
                    practice_order.fingerprint(expected, updates[0]), practice_order.fingerprint(actual, updates[1])
                )

    def test_blended_keeps_each_draw_including_previous_targets_and_prices(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.paired_batches import PairedBatches

        windows = practice_order.windows(self.net, self.cfg)
        loader = PairedBatches(self.net, self.cfg, "blended")
        trajectory = online.trajectory
        observed = []

        def watch(net, env, recipe, **kw):
            self.assertIs(net, self.net)
            self.assertEqual(recipe.batch, self.cfg.batch)
            observed.append((env, kw["price"], kw["draws"]))
            return trajectory(net, env, recipe, **kw)

        for start in (0, 8):
            for w in range(4):
                a, b = start + w, start + w + 4
                rig, _ = windows[a].draw(a)
                ordinary, _ = windows[b].draw(b)
                price = torch.rand_like(ordinary.elapsed)
                draws = torch.rand(self.cfg.steps // 2, self.cfg.batch, 2)
                expected_rng = torch.get_rng_state()
                observed.clear()
                with patch.object(online, "trajectory", watch):
                    loader(start + 2 * w)
                    loader(start + 2 * w + 1)
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                self.assertEqual(len(observed), 4)
                for full, part in zip((rig, ordinary), (observed[::2], observed[1::2]), strict=True):
                    halves, prices, tapes = zip(*part, strict=True)
                    self.assertTrue(torch.equal(torch.cat(prices), rig.price if full is rig else price))
                    self.assertTrue(torch.equal(torch.cat(tapes, 1), rig.draws if full is rig else draws))
                    for field, value in vars(full).items():
                        if torch.is_tensor(value):
                            # The two slabs must reconstruct the original, including
                            # the 3-D motor axes whose leading dimension is the row.
                            axis = 0 if value.ndim < 3 or field == "axes" else 1
                            joined = torch.cat([getattr(e, field) for e in halves], axis)
                            self.assertTrue(torch.equal(joined, value), field)

    def test_fixed_weights_match_full_batch_derivatives_and_all_carried_fields(self):
        import torch

        from lab.continual.loop.paired_batches import PairedBatches

        def gradient(net):
            return torch.cat([p.grad.flatten() for p in net.parameters()])

        windows = practice_order.windows(self.net, self.cfg)
        net = deepcopy(self.net)
        loader = PairedBatches(net, self.cfg, "blended")
        for j in range(0, 16, 2):
            draw = j // 8 * 8 + j % 8 // 2
            metrics = windows[draw](draw)
            before = gradient(self.net)
            metrics = metrics + windows[draw + 4](draw + 4)
            expected = before + gradient(self.net)
            measured = loader(j)
            first = gradient(net)
            measured = measured + loader(j + 1)
            torch.testing.assert_close(measured, metrics, atol=1e-6, rtol=2e-6)
            torch.testing.assert_close(first + gradient(net), expected, atol=2e-7, rtol=2e-5)
            full = windows[draw].entry
            if draw % 4 == 3:
                self.assertEqual(loader.entries, [None, None])
            else:
                rows = [(*entry.world, *entry[1:]) for entry in loader.entries]
                for a, b, whole in zip(*rows, (*full.world, *full[1:]), strict=True):
                    self.assertFalse(a.requires_grad or b.requires_grad)
                    torch.testing.assert_close(torch.cat((a, b)), whole, atol=1e-6, rtol=1e-5)

    def test_split_matches_every_blended_trajectory_exactly_at_fixed_weights(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.paired_batches import PairedBatches

        trajectory = online.trajectory
        split = PairedBatches(self.net, self.cfg, "split")
        blend = PairedBatches(deepcopy(self.net), self.cfg, "blended")

        def capture(loader, j):
            rows = []

            def watch(net, env, recipe, **kw):
                boundary = []
                original = kw["record"]
                kw["record"] = boundary.append
                actions = []
                kw["mimic"] = lambda p, q, use, first, last: actions.extend((first.detach(), last.detach()))
                result = trajectory(net, env, recipe, **kw)
                end = boundary[0]
                if original:
                    original(end)
                row = (*result, *actions, *end.world, *end[1:])
                rows.append([x.detach() for x in row])
                return result

            with patch.object(online, "trajectory", watch):
                loader(j)
                loader(j + 1)
            self.assertEqual(len(rows), 4)
            return rows

        for j in range(0, 16, 2):
            # Split applies F0 + F1 then O0 + O1. Blended applies F0 + O0
            # then F1 + O1. Compare all rewards, requests, commands and states.
            a, b = capture(split, j), capture(blend, j)
            for full, mixed in zip(a, (b[0], b[2], b[1], b[3]), strict=True):
                for x, y in zip(full, mixed, strict=True):
                    self.assertTrue(torch.equal(x, y))

    def test_reconstructing_the_scheduler_at_an_eight_step_boundary_is_exact(self):
        import torch

        from lab.continual.loop.paired_batches import PairedBatches

        def run(case, restart):
            net = deepcopy(self.net)
            loader = PairedBatches(net, self.cfg, case)
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, fused=False)
            for j in range(16):
                if restart and j == 8:
                    loader = PairedBatches(net, self.cfg, case)
                    torch.rand(21)
                loader(j)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()
            return practice_order.fingerprint(net, optimizer)

        for case in ("split", "blended"):
            self.assertEqual(run(case, False), run(case, True))
