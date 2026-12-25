"""An internal write cannot move a motor, advance feedback, or change its own training examples."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import between, config, effects, policy, streaming
from lab.tests.test_loop_allocation import net


class BetweenPackets(TestCase):
    def test_only_memory_and_call_count_change_even_after_multiple_calls(self):
        agent = policy.Stream(net(64), 3, 2, [34, 69])
        with self.assertRaises(RuntimeError):
            agent.remember()
        agent.receive(np.array([[0.4, 0.11, -0.5], [-0.2, 0.3, 0.1]]), [0.05, -0.4], price=0.25)
        agent.issue(np.array([[1.0, -1.0], [0.6, 0.7]]))
        original = {k: getattr(agent, k).copy() for k in ("u", "proposal", "r", "x", "noise", "out")}
        expected = agent.h.copy()
        for _ in range(2):
            expected[1:], _ = agent.net.advance(
                expected[1:],
                agent.x[1:],
                np.zeros_like(agent.x[1:]),
                agent.r[1:],
                np.zeros_like(agent.r[1:]),
                agent.u[1:],
                agent.noise[1:],
                0.0,
                0.25,
            )
        between.write(agent, np.array([0, 2]))
        np.testing.assert_array_equal(agent.calls, [1, 3])
        np.testing.assert_array_equal(expected, agent.h)
        for k, value in original.items():
            np.testing.assert_array_equal(getattr(agent, k), value)

    def test_visit_preserves_full_rate_clock_and_probe_is_private(self):
        weights = net(872)
        starts = [122, 211, 237]
        for delay in (0, 40):
            scores, _ = streaming.rollout(
                weights, "polar", starts, delay, schedule=np.full((20, len(starts)), 2), length=20
            )
            current, _ = between.visit(weights, "polar", starts, delay, "none", cycles=20)
            np.testing.assert_allclose(scores[:, [0, 2, 3, 5, 4]], current, atol=1e-14, rtol=0.0)
            full, checks = between.visit(weights, "polar", starts, delay, "two", cycles=20, checks=(0, 7, 18))
            clean, _ = between.visit(weights, "polar", starts, delay, "two", cycles=20)
            np.testing.assert_array_equal(full, clean)
            np.testing.assert_array_equal(full[:, 3], 6)
            self.assertEqual(checks.shape, (3, 3, 2, len(between.PROBES)))
            self.assertGreater(checks[..., 3].mean(), 0.0)
            self.assertGreater(checks[..., 4].mean(), 0.0)
            v, _ = between.visit(weights, "polar", starts, delay, "vary", cycles=20)
            other, _ = between.visit(weights, "polar", starts[::-1], delay, "vary", cycles=20)
            np.testing.assert_array_equal(v, other[::-1])

    def test_drawing_and_architecture_match_the_reference(self):
        for case, base in config.BETWEEN.items():
            cfg = effects.schedule(case)
            cfg.shapes()
            self.assertEqual(replace(cfg, clock=base), effects.schedule(base))
            with self.assertRaises(ValueError):
                replace(cfg, availability=0.8).shapes()
            wrong = 0.2 if cfg.auxiliary == 0 else 0
            with self.assertRaises(ValueError):
                replace(cfg, auxiliary=wrong).shapes()
        with self.assertRaises(ValueError):
            between.visit(net(1), "arm", [100], 40, "one", cycles=3, checks=(0,))


@skipUnless(find_spec("torch"), "Training environment required")
class BetweenTraining(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        torch.manual_seed(720)
        self.net = Loop(12, change=40, attention=True)
        self.env = Practice(5, 16, 4, 2, "cpu", variety=4, fast=1.0)
        self.cfg = replace(effects.schedule("vary_effects"), steps=16, width=12, batch=5)

    def test_draws_and_goal_gradients(self):
        import torch

        from lab.continual.loop import online

        rng = torch.rand(8, 5, 2)
        vary = online.memory_tape("vary", rng)
        hold = online.memory_tape("hold_effects", rng)
        torch.testing.assert_close(hold, vary[:1].expand_as(vary))
        self.assertEqual(vary.unique().tolist(), [0, 1, 2])
        rows = {}
        for case in (*config.BETWEEN, "motor_only", "joint_amplify"):
            cfg = replace(effects.schedule(case), steps=16, width=12, batch=5)
            self.net.zero_grad()
            torch.manual_seed(192)
            loss, stats = online.live(self.net, self.env, cfg)
            loss.backward()
            rows[case] = (stats[:3], torch.get_rng_state(), self.net.mix.weight.grad.clone())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))
        for k in rows:
            torch.testing.assert_close(rows[k][1], rows["motor_only"][1])
        for a, b in (("vary", "vary_effects"), ("hold", "hold_effects")):
            torch.testing.assert_close(rows[a][0], rows[b][0], rtol=0.0, atol=0.0)
            self.assertGreater(float((rows[a][2] - rows[b][2]).abs().sum()), 1e-5)
        for case in ("vary", "vary_effects"):
            with patch.object(online, "memory_tape", return_value=torch.zeros_like(vary)):
                torch.manual_seed(192)
                self.net.zero_grad()
                cfg = replace(effects.schedule(case), steps=16, width=12, batch=5)
                loss, stats = online.live(self.net, self.env, cfg)
                loss.backward()
                expected = rows[config.BETWEEN[case]]
                torch.testing.assert_close(expected[0], stats[:3], rtol=0.0, atol=0.0)
                torch.testing.assert_close(expected[2], self.net.mix.weight.grad, rtol=0.0, atol=0.0)

    def test_real_commands_match_their_private_training_branches(self):
        for delay in (0.0, 1.0):
            with self.subTest(delay=delay):
                self.check_branch(delay)

    def check_branch(self, delay):
        import torch

        from lab.continual.loop import effect_learning as el
        from lab.continual.loop import online

        self.env.delay.fill_(delay)
        step, remember = self.env.step, el.remember
        rewards, actions, states, examples = [], [], [], []

        def advance(world, command, t):
            after, reward = step(world, command, t)
            rewards.append(reward)
            actions.append(command)
            return after, reward

        def record(*args):
            h = remember(*args)
            states.append(h)
            return h

        def label(net, env, world, i, h, y, x, r, proposed, price, alternatives, *args, writes, **kwargs):
            examples.append((world, i, h, x, r, torch.cat((proposed[None], alternatives)), price, writes))
            return proposed.new_zeros(())

        with (
            torch.no_grad(),
            patch.object(self.env, "step", advance),
            patch.object(el, "remember", record),
            patch.object(el, "supervise_effect", label),
        ):
            online.live(self.net, self.env, self.cfg)
        self.assertEqual(len(states), self.cfg.steps)
        self.assertEqual(len(examples), 2)
        for world, i, h, x, r, commands, price, writes in examples:
            args = self.net, self.env, world, i, h, x, r, price, commands
            trace, _, issued, memory = el._branches(*args, writes=writes, inspect=True)
            scores, _ = el.continuations(*args, writes=writes)
            torch.testing.assert_close(trace, scores)
            for observed, reference in ((issued, actions), (trace, rewards), (memory, states)):
                torch.testing.assert_close(observed[0], torch.stack(reference[i : i + 4]), rtol=1e-5, atol=2e-6)
