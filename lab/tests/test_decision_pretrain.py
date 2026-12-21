"""Physics uses displacements only and post-training really starts from the saved model."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.attention import motion, scale
from lab.continual.decisions import data, learn, stages


class ScheduleTests(unittest.TestCase):
    def test_single_phase_refuses_goal_leakage_wrong_parent_and_overwriting(self):
        with TemporaryDirectory() as tmp:
            folder, model = Path(tmp), "small-signed"
            with self.assertRaises(ValueError):
                learn.run(folder, model, 800, 801, method="effects")
            with self.assertRaisesRegex(ValueError, "reward input"):
                learn.run(folder, model, 800, 801, reward_input="measured")
            with self.assertRaisesRegex(ValueError, "reward input"):
                learn.run(folder, model, 800, 801, world=folder / "bad.npz", method="pairs", reward_input="unknown")
            path = motion.checkpoint(folder, model, 800)
            motion.save(scale.model(800, model), path, model)
            with self.assertRaises(FileExistsError):
                learn.run(folder, model, 800, 801)
            with self.assertRaisesRegex(ValueError, "untouched reward"):
                learn.run(folder / "goals", model, 800, 801, world=path, method="pairs")

    def test_new_examples_keep_initialization_and_use_the_correct_half(self):
        model = "small-attention"
        net = scale.model(800, model)
        for w in net.weights:
            w[:] = w.astype(np.float32)
        net.dynamics.weights[0][:] += 0.1
        with (
            TemporaryDirectory() as tmp,
            patch.object(stages.study, "gpu"),
            patch.object(stages, "fit_phase") as fit,
            patch.object(data, "prepare", return_value=([], "data")) as prepare,
        ):
            folder = Path(tmp)
            path = motion.checkpoint(folder, model, 800)
            motion.save(net, path, model)
            for phase, parent, method in ((1, None, None), (2, path, "soft")):
                target = learn.run(folder / "new", model, 800, 999, world=parent, method=method)
                self.assertEqual(target, motion.checkpoint(folder / "new", model, 800))
                prepare.assert_called_with(999)
                init, case, directory, _, plan, _, meta = fit.call_args.args
                self.assertEqual((init, case, directory), (800, model, target.parent))
                self.assertEqual(meta["data_seed"], 999)
                self.assertEqual(meta["phase"], phase)
                self.assertEqual(meta["method"], method or "motion")
                self.assertEqual(fit.call_args.kwargs["prior"], parent)
                expected = stages.split(data.schedule(999))[phase - 1]
                self.assertEqual(stages.fingerprint(plan), stages.fingerprint(expected))
            for role in learn.REWARD_INPUTS:
                learn.run(folder / role, model, 800, 999, world=path, method="pairs", reward_input=role)
                self.assertEqual(fit.call_args.args[6]["reward_input"], role)

    def test_both_halves_reconstruct_the_exact_joint_training_sequence(self):
        plan = data.schedule(9099)
        first, second = stages.split(plan)
        self.assertNotEqual(stages.fingerprint(first), stages.fingerprint(second))
        for before, after, full in zip(first, second, plan, strict=True):
            self.assertEqual(len(before), 4096)
            self.assertEqual(len(after), 4096)
            np.testing.assert_array_equal(np.concatenate([before, after]), full)
        with self.assertRaises(ValueError):
            stages.split(first)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.decisions import loss, pretrain

        cls.t, cls.loss, cls.physics = torch, loss, pretrain
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.sample = data.block(8732, 1, n=512)
        rng = np.random.default_rng(42)
        cls.plan = (
            [0] * 8,
            rng.integers(len(cls.sample[0]), size=(8, 130)),
            rng.integers(len(cls.sample[3]), size=(8, 12)),
        )

    def test_physics_reads_no_positions_or_rewards_on_either_kind_of_batch(self):
        sample = tuple(a.copy() for a in self.sample)
        for packed, commands, outcome in (sample[:3], sample[3:]):
            split = commands.shape[-1] + outcome.shape[-1] - 1
            packed[:, :-1, split:-1] = np.nan
            packed[:, -1] = np.nan
            outcome[..., -1] = np.nan
        first, second = (self.physics.motion_only([block])[0] for block in (self.sample, sample))
        for a, b in zip(first, second, strict=True):
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isnan(sample[5][..., -1]).all())
        self.assertTrue(np.isfinite(self.sample[2]).all())
        self.assertTrue((self.sample[2][..., -1] != 0).any())
        for mode in ("original", "attention", "signed"):
            net = scale.model(0, "small-" + mode)
            trainer = self.physics.PhysicsTrainer(net, "pairs", device="cpu")
            trainer.prepare([sample], self.plan, capture=False)
            loss = trainer.batch_loss(0)
            (g,) = self.t.autograd.grad(loss, trainer.vector)
            self.assertTrue(self.t.isfinite(g).all())
            gradients = g.split(trainer.sizes)
            self.assertTrue(all(v.abs().sum() == 0 for v in gradients[-7:]))
            self.assertTrue(any(v.abs().sum() > 0 for v in gradients[:-7]))

    def test_numeric_checkpoint_is_the_boundary_and_optimizer_restarts(self):
        model = "small-signed"
        world = scale.model(758, model)
        trainer = self.physics.PhysicsTrainer(world, "effects", device="cpu")
        trainer.prepare([self.sample], self.plan, capture=False)
        trainer.train()
        stages.physics_check(world, 758, model)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "world.npz"
            motion.save(world, path, model)
            net = stages.starting_model(758, model, path)
        self.assertEqual((net.penalty, net.reward_window), (0.01, 8))
        for w, v in zip(world.weights, net.weights, strict=True):
            self.assertTrue(v.flags.writeable)
            np.testing.assert_array_equal(w, v)
        train = self.loss.Trainer(net, "effects", device="cpu")
        train.prepare([self.sample], self.plan, capture=False)
        self.assertEqual(train.cursor.item(), 0)
        self.assertEqual(train.mean.abs().sum(), 0)
        self.assertEqual(train.square.abs().sum(), 0)
        train.train()
        changed = [not np.array_equal(a, b) for a, b in zip(world.weights, net.weights, strict=True)]
        self.assertTrue(any(changed[:-7]) and any(changed[-7:]))
        with self.assertRaisesRegex(ValueError, "reward"):
            stages.physics_check(net, 758, model)

    def test_captured_world_training_matches_eager(self):
        if not self.t.cuda.is_available():
            self.skipTest("CUDA required for replay parity")

        def fit(capture):
            world = scale.model(301, "small-signed")
            trainer = self.physics.PhysicsTrainer(world, "pairs")
            trainer.prepare([self.sample], self.plan, capture=capture)
            trace = trainer.train()
            stages.physics_check(world, 301, "small-signed")
            return trace, trainer.vector.detach().cpu()

        trace, weights = fit(True)
        trace2, weights2 = fit(False)
        np.testing.assert_allclose(trace, trace2, rtol=2e-5, atol=2e-6)
        self.t.testing.assert_close(weights, weights2, rtol=1e-4, atol=1e-5)
