"""Verify that the old-world motor constraint leaves actor behavior and draws intact."""

import unittest
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec

from lab.continual.loop import coverage

if find_spec("torch"):
    import torch

    from lab.continual.loop import online, preserve, rigs
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.practice import Practice


@unittest.skipUnless(find_spec("torch"), "Torch training only")
class PreserveTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(449113)
        self.cfg = replace(coverage.schedule("lag", 1240), batch=6, steps=16, width=8, sensors=4, motors=2)
        self.net = Loop(self.cfg.width, attention=True, change=self.cfg.change)
        self.env = Practice(6, 16, 4, 2, "cpu", variety=self.cfg.variety, fast=self.cfg.fast)

    def test_equal_or_disabled_is_identical_including_gradient_and_next_draw(self):
        before = torch.random.get_rng_state()
        teacher = preserve.freeze(self.net)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(self.net.training)

        def run(reference, scale):
            self.net.zero_grad()
            torch.random.set_rng_state(before)
            if scale is None:
                loss, stats = online.live(self.net, self.env, self.cfg)
            else:
                loss, stats = preserve.live(self.net, reference, self.env, self.cfg, scale)
            loss.backward()
            return loss.detach(), stats, torch.rand(12), *(p.grad.clone() for p in self.net.parameters())

        baseline = run(None, None)
        for check in (run(None, 0), run(teacher, 0.1)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(baseline, check, strict=True)))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))

    def test_exact_delivered_history_and_hard_midpoint_schedule(self):
        teacher = preserve.freeze(self.net)
        with torch.no_grad():
            self.net.read.bias[0] += 0.6
        mimic = preserve.Mimic(teacher)
        calls = []

        def audit(packet, midpoint, use, first, second):
            calls.append((packet, midpoint, use, first, second))
            mimic(packet, midpoint, use, first, second)

        # All combinations of skipped, stale and fresh in the same visit.
        draws = torch.randint(0, 2, (self.cfg.steps // 2, self.cfg.batch, 2)).float()
        _, _, _, used = online.trajectory(self.net, self.env, self.cfg, draws=draws, mimic=audit)
        self.assertTrue(torch.equal(used, 1 - draws[..., :1]))
        self.assertFalse(mimic.h.requires_grad)
        h = teacher.start(self.env.observe(self.env.start()), self.env.u)
        last = self.env.u
        errors = []
        with torch.no_grad():
            for j, (packet, mid, use, first, second) in enumerate(calls):
                requested = use.bool()
                fresh = draws[j, :, 1:2] == 0
                self.assertTrue(torch.equal(packet[4], last))
                self.assertTrue(torch.equal(mid[4], first))
                self.assertTrue(torch.equal(mid[5], packet[5]))
                self.assertTrue(torch.equal(mid[6], fresh.float() * 0.5))
                self.assertTrue(torch.equal(mid[0][~fresh[:, 0]], packet[0][~fresh[:, 0]]))
                self.assertTrue(torch.equal(mid[2][~fresh], packet[2][~fresh]))
                h, out = teacher(h, *packet)
                target = teacher.motor(out)
                revised, other = teacher(h, *mid)
                h = torch.where(requested[:, None, None], revised, h)
                issued = torch.where(requested, teacher.motor(other), target)
                errors.extend(((first - target).square(), (second - issued).square()))
                last = second
            self.assertEqual(len(errors), self.cfg.steps)
            self.assertTrue(torch.equal(h, mimic.h))
            self.assertTrue(torch.equal(torch.stack(errors).mean(), mimic.penalty()))
        loss = mimic.penalty()
        self.assertGreater(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertGreater(self.net.read.bias.grad[0].abs().item(), 0)
        self.assertGreater(self.net.mix.weight.grad.norm().item(), 0)

    def test_penalty_applies_only_to_the_backward_objective(self):
        teacher = preserve.freeze(self.net)
        with torch.no_grad():
            self.net.mix.weight.mul_(1.5)
        self.assertFalse(torch.equal(teacher.mix.weight, self.net.mix.weight))
        before = torch.random.get_rng_state()
        mimic = preserve.Mimic(teacher)
        base, stats, _, _ = online.trajectory(self.net, self.env, self.cfg, mimic=mimic)
        after = torch.random.get_rng_state()
        self.assertGreater(mimic.penalty().item(), 0)
        torch.random.set_rng_state(before)
        regularized, actual = preserve.live(self.net, teacher, self.env, self.cfg, 0.1)
        self.assertTrue(torch.equal(after, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(regularized, base + 0.1 * mimic.penalty()))
        self.assertTrue(torch.equal(actual, stats))

    def test_resume_reuses_the_original_parent(self):
        initial = deepcopy(self.net)
        teacher = preserve.freeze(initial)
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.01)

        def step(student, parent, optimizer):
            optimizer.zero_grad()
            loss, stats = preserve.live(student, parent, self.env, self.cfg, 0.1)
            loss.backward()
            optimizer.step()
            return loss.detach(), stats, *(p.detach().clone() for p in student.parameters())

        step(self.net, teacher, opt)
        saved = deepcopy((self.net.state_dict(), opt.state_dict(), torch.random.get_rng_state()))
        wanted = step(self.net, teacher, opt)
        resumed = deepcopy(initial)
        restored_teacher = preserve.freeze(resumed)
        resumed.load_state_dict(saved[0])
        self.assertFalse(torch.equal(restored_teacher.mix.weight, resumed.mix.weight))
        other = torch.optim.AdamW(resumed.parameters())
        other.load_state_dict(saved[1])
        torch.random.set_rng_state(saved[2])
        actual = step(resumed, restored_teacher, other)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(wanted, actual, strict=True)))

    def test_only_old_windows_receive_a_gradient_change(self):
        cfg = replace(self.cfg, sensors=8, stream=345657)
        teacher = preserve.freeze(self.net)
        with torch.no_grad():
            self.net.read.bias[0] += 0.6
        other = deepcopy(self.net)
        ordinary = rigs.Windows(self.net, cfg, coverage.setting("extended"))
        retained = rigs.Windows(other, cfg, coverage.setting("preserve"), parent=teacher)
        for j in range(5):
            expected = ordinary(j)
            rng = torch.random.get_rng_state()
            actual = retained(j)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            same = all(
                torch.equal(a.grad, b.grad) for a, b in zip(self.net.parameters(), other.parameters(), strict=True)
            )
            self.assertEqual(same, j < 4)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_rejects_moving_teacher_unrelated_world_and_invalid_weights(self):
        teacher = preserve.freeze(self.net)
        with self.assertRaises(ValueError):
            preserve.Mimic(self.net)
        with self.assertRaises(ValueError):
            preserve.live(self.net, teacher, rigs.Rig(6, 16, lag=True), self.cfg, 0.1)
        with self.assertRaises(ValueError):
            preserve.live(self.net, self.net, self.env, self.cfg, 0.1)
        for weight in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                preserve.live(self.net, teacher, self.env, self.cfg, weight)


if __name__ == "__main__":
    unittest.main()
