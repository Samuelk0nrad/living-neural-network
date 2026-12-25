"""What a motor warm-up can modify, replay and inherit."""

import contextlib
import io
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import capacity, policy, pretraining
from lab.continual.loop import warmup as w


class WarmFiles(TestCase):
    def test_control_files_match_original_studies(self):
        for i in w.FITS:
            self.assertEqual(w.path("sequential", i, "physics"), pretraining.files(i, pretraining.PRE))
            for case in w.CASES:
                self.assertEqual(w.path(case, i, "physics"), w.path("sequential", i, "physics"))
            if i in capacity.FITS:
                self.assertEqual(w.schedule(i, "goals"), capacity.schedule("retain", i, "goals"))
                self.assertEqual(w.path("joint", i, "online"), capacity.path("retain", i, "online"))
            else:
                self.assertEqual(w.path("joint", i, "goals").parent, w.ROOT / "models")
            self.assertEqual(w.schedule(i, "goals").stream, i)
        with self.assertRaises(ValueError):
            w.path("unknown", 1240, "warm")

    def test_no_attention_change_is_allowed_while_frozen(self):
        net = w.model("sequential", w.FITS[0], "physics")
        fresh = replace(net, read=net.read.copy())
        with self.assertRaises(ValueError):
            w._check_frozen(fresh, net)
        read = net.read.copy()
        read[0, 0] += 1
        w._check_frozen(replace(net, read=read), net)
        read = read.copy()
        read[7, 0] += 1
        with self.assertRaises(ValueError):
            w._check_frozen(replace(net, read=read), net)


@skipUnless(find_spec("torch"), "Training environment required")
class WarmLearning(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop import cell

        torch.manual_seed(1337)
        self.net = cell.Loop(12, attention=True, change=40.0)
        self.cfg = replace(
            w.schedule(1240, "goals"), width=12, batch=12, steps=8, updates=6, stream=174371, layouts="4x2,2x2", local=2
        )
        self.start = replace(self.cfg, pretrain=2, auxiliary=0, local=0, compare=0, replay=0)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_rehearsal_uses_identical_tape_and_does_not_change_goal_gradient_to_motor(self):
        import torch

        from lab.continual.loop import learning, practice
        from lab.continual.loop import warm_learning as wl

        c = self.cfg
        env = practice.Practice(c.batch, c.steps, c.sensors, c.motors, "cpu", variety=2)
        before = torch.get_rng_state()
        sample = wl.practice_subset(env)
        x, y = env.start(), sample.start()
        for j in range(c.steps):
            x, r = env.step(x, env.commands[j], j)
            y, s = sample.step(y, sample.commands[j], j)
            torch.testing.assert_close(env.observe(x, j)[:3], sample.observe(y, j))
            torch.testing.assert_close(r[:3], s)
        loss = wl.physical_loss(self.net, env, c)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        loss.backward()
        self.assertGreater(self.net.mix.weight.grad.norm(), 0)
        self.assertEqual(torch.count_nonzero(self.net.read.weight.grad[0]), 0)
        self.assertEqual(torch.count_nonzero(self.net.read.bias.grad[0]), 0)
        self.net.zero_grad()
        goal, _ = learning.teach(self.net, env, c, pretrain=False)
        goal.backward()
        self.assertGreater(self.net.read.weight.grad[0].norm(), 0)

    def test_no_decay_or_adam_moments_until_release(self):
        import torch

        from lab.continual.loop import warm_learning as wl

        change = wl.Updates(self.net, self.cfg, {**w.lesson("freeze"), "prefix": 2})
        before = [v.clone() for v in change.protected]
        motor = change.motor[0].clone()
        for j in range(3):
            for p in self.net.parameters():
                p.grad = torch.ones_like(p)
            change.step(j, 0.01)
            self.assertEqual(change.optimizer.state[change.motor[0]]["step"], j + 1)
            self.assertFalse(torch.equal(change.motor[0], motor))
            for p, v in zip(change.protected, before, strict=True):
                if j < 2:
                    self.assertTrue(torch.equal(p, v))
                    self.assertNotIn(p, change.optimizer.state)
                else:
                    self.assertFalse(torch.equal(p, v))
                    self.assertEqual(change.optimizer.state[p]["step"], 1)

    def test_ramp_matches_cumulative_core_step_size(self):
        from lab.continual.loop.warm_learning import release_scale

        def total(release):
            j = np.arange(6144)
            return np.sum([release_scale(release, t, w.FIRST) for t in j] * (0.55 + 0.45 * np.cos(np.pi * j / len(j))))

        self.assertLess(abs(total("ramp") / total("freeze") - 1), 0.001)
        self.assertGreater(total("full"), total("freeze"))
        self.assertEqual(release_scale("ramp", 1023, 512), 1)
        self.assertEqual(release_scale("freeze", 511, 512), 0)

    def _fit(self, name, lesson=None, stop=None):
        from lab.continual.loop import train

        initial = self.root / "parent.npz"
        if not initial.exists():
            train.save(initial, self.net, self.start, 2, [])
        with contextlib.redirect_stdout(io.StringIO()):
            train.fit(
                self.cfg,
                self.root / name,
                device="cpu",
                graph=False,
                initial=initial,
                report=2,
                stop=stop,
                resume=True,
                lesson=None if lesson is None else {**lesson, "prefix": 2},
            )
        return policy.load(self.root / name / f"step-{stop or self.cfg.updates}.npz")[0]

    def _same(self, a, b):
        for x, y in zip(a.arrays, b.arrays, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_unchanged_control_and_prefix_and_resume(self):
        joint = self._fit("joint")
        full = self._fit("full", {**w.lesson("joint_rehearse"), "rehearsal": 0.0})
        self._same(full, joint)
        for k, r in (("freeze", "rehearse"), ("joint", "joint_rehearse")):
            before = self._fit("before" + k, w.lesson(k), 2)
            matching = self._fit("split" + k, w.lesson(r), 2)
            self._same(before, matching)
            end = self._fit("split" + k, w.lesson(r))
            self._same(end, self._fit("all" + k, w.lesson(r)))
            self.assertFalse(np.array_equal(end.mix, self._fit("before" + k, w.lesson(k)).mix))
        with self.assertRaisesRegex(ValueError, "Incompatible training history"):
            self._fit("allfreeze", w.lesson("ramp"))


def audit_cuda():
    """On the training device, compare captured updates against the archived control."""
    import torch

    from lab.continual.loop import train

    i = w.FITS[0]
    cfg = w.schedule(i, "goals")
    with TemporaryDirectory() as work:
        initial = w.path("joint", i, "physics")
        for case in ("joint_rehearse", "freeze", "rehearse"):
            dest = Path(work) / case
            train.fit(cfg, dest, initial=initial, lesson=w.lesson(case), report=w.FIRST, stop=w.FIRST, resume=True)
            out = policy.load(dest / f"step-{w.FIRST}.npz")[0]
            if case == "freeze":
                w._check_frozen(out, w.model(case, i, "physics"))
            else:
                prior = (
                    w.model("joint", i, "warm")
                    if case == "joint_rehearse"
                    else policy.load(Path(work) / "freeze" / f"step-{w.FIRST}.npz")[0]
                )
                for x, y in zip(prior.arrays, out.arrays, strict=True):
                    np.testing.assert_array_equal(x, y)
            print("Exact prefix", case, i, flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    audit_cuda()
