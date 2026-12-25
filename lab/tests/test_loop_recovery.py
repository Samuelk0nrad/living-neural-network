"""Signal after contact, independent of the contact decision itself."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import coverage, coverage_eval, flight


class Recovery(TestCase):
    def test_matched_controls(self):
        plan = coverage_eval.RECOVERY
        self.assertEqual(plan.cases, ("rank", "parent", "lag", "focus", "attached", "attached_focus"))
        np.testing.assert_array_equal(
            np.concatenate([coverage_eval.starts(i, plan) for i in coverage.FITS]), np.arange(1430000, 1430096)
        )
        self.assertEqual(plan.root, coverage.RECOVERY)
        self.assertIn("attached_focus", flight.cases(plan))
        for k, ref in coverage.ATTACHED.items():
            for i in coverage.FITS:
                self.assertEqual(coverage.schedule(k, i), coverage.schedule(ref, i))
                self.assertNotEqual(coverage.path(k, i), coverage.path(ref, i))
                self.assertTrue(coverage.setting(k)["attached"])
                self.assertNotIn(k, coverage_eval.REFINEMENT.learned)
                self.assertNotIn(k, coverage_eval.PLAN.learned)

    @skipUnless(find_spec("torch"), "Requires training environment")
    def test_attachment_changes_only_the_derivative(self):
        import torch

        from lab.continual.loop.rigs import Rig

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7971)
            env = Rig(4, 16, lag=False)
            env.window()
        env.rest.fill_(2)
        state = env.start()
        state[2].fill_(2)
        command = torch.full((4, 2), 0.1, requires_grad=True)

        def path(attached):
            env.attached = attached
            worlds, rewards, derivatives = [], [], []
            world = state
            for t in range(3):
                world, reward = env.step(world, command if t == 0 else env.u, t)
                worlds.append(world)
                rewards.append(reward)
                derivatives.append(torch.autograd.grad(world[3].sum(), command, retain_graph=True)[0])
            return worlds, rewards, derivatives

        original, rewards, detached = path(False)
        changed, same, attached = path(True)
        for t in range(3):
            self.assertTrue(torch.equal(rewards[t], same[t]))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(original[t], changed[t], strict=True)))
            self.assertTrue(torch.all(detached[t] == 0))
        self.assertTrue(torch.all(attached[0] != 0))
        self.assertTrue(torch.equal(attached[0], attached[1]))
        self.assertTrue(torch.all(attached[2] == 0))
        self.assertTrue(all(torch.all(x == 0) for x in changed[2][:4]))

    @skipUnless(find_spec("torch"), "Requires training environment")
    def test_both_recipes_keep_their_own_draws_and_practice_balance(self):
        import torch

        from lab.continual.loop.rigs import Rig, Windows

        with torch.random.fork_rng(devices=[]):
            for k, ref in coverage.ATTACHED.items():
                cfg = replace(coverage.schedule(ref, 1240), sensors=8, motors=2, stream=58558, batch=3)
                original, changed = [Windows(None, cfg, coverage.setting(case)) for case in (ref, k)]
                for j in range(8):
                    before, after = original.draw(j)[0], changed.draw(j)[0]
                    self.assertIs(type(before), type(after))
                    self.assertEqual(isinstance(after, Rig), j < 4 or ref == "focus")
                    if isinstance(after, Rig):
                        self.assertFalse(before.attached)
                        self.assertTrue(after.attached)
                    for key, x in vars(before).items():
                        if torch.is_tensor(x):
                            self.assertTrue(torch.equal(x, getattr(after, key)), key)
