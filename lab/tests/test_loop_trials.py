"""One network, including paths, cue memory, resource allocation and private outcome checks."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import (
    assess,
    config,
    interrupt,
    path_check,
    paths,
    policy,
    streaming,
)


def weights(width=12):
    rng = np.random.default_rng(907)
    return policy.Weights(
        *(
            rng.normal(0, 0.15, s).astype(np.float32)
            for s in ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
        ),
        change=40.0,
        attention=True,
    )


class Evidence(TestCase):
    def test_blind_assessment_has_identical_call_history_even_with_full_delay(self):
        net = weights()
        for d in (0, 40):
            for name in ("tracker", "rover", "cartpole"):
                seeds = [4, 6, 8]
                raw, alternatives, calls = assess.audit(net, name, seeds, d, checks=(0, 12, 24))
                _, normal = streaming.rollout(net, name, seeds, d, length=25)
                np.testing.assert_array_equal(normal, calls)
                np.testing.assert_array_equal(raw[..., 3], calls[[0, 12, 24]].T)
                if d:
                    np.testing.assert_array_equal(alternatives[..., 1], np.repeat(raw[..., 7, None], 6, -1))
                    stats = assess.metrics(raw, alternatives)
                    np.testing.assert_array_equal(stats["wins"], 0.5)
                    np.testing.assert_array_equal(stats["ties"], 1.0)
                    np.testing.assert_array_equal(stats["rate_brier"], 0.0)
                else:
                    self.assertGreater(float(np.ptp(alternatives[..., 1], axis=2).max()), 0.0)

    def test_replaying_a_quiet_twin_matches_when_there_is_no_kick(self):
        for online in (True, False):
            net = weights()
            for kick in (0.0, 1.5):
                x = interrupt.probe(net, 38, count=12, gap=5, online=online, kick=kick)
                free, _, _, coast, _, quiet, replay = x
                self.assertEqual(free.shape, (12, 18, 4))
                np.testing.assert_array_equal(coast[:, 1:6, 2], 0.0)
                np.testing.assert_array_equal(quiet[:, 1:6, 2], replay[:, 1:6, 2])
                np.testing.assert_array_equal(quiet[:, 0], free[:, 0])
                if not kick:
                    np.testing.assert_array_equal(quiet, free)
                    np.testing.assert_array_equal(replay, free)
                else:
                    self.assertGreater(float(abs(replay[:, 1:6, 1] - quiet[:, 1:6, 1]).mean()), 1e-4)

    def test_mixed_training_shares_one_cell_across_distributions_for_each_layout(self):
        for layouts in ("4x2,2x2,5x1,8x2,4x2,2x2", "4x2,3x2,2x2,5x2,6x2", ""):
            cfg = config.Recipe(layouts=layouts, variety=7)
            for s, m in set(cfg.shapes()):
                batches = [v for i, j, v in cfg.batches() if (i, j) == (s, m)]
                self.assertAlmostEqual(batches.count(6) / len(batches), 0.4)
                self.assertEqual(set(batches), {4, 6})
        for invalid in [
            {"clock": "paths", "depth": 1},
            {"clock": "paths", "attention": 1, "depth": 2, "fast": 0.5, "variety": 4},
        ]:
            with self.assertRaises(ValueError):
                config.Recipe(**invalid).batches()


class Paths(TestCase):
    def test_one_path_is_the_same_network_and_uses_the_same_random_stream(self):
        net = weights()
        single = policy.Stream(net, 3, 2, [7, 9])
        many = paths.Paths(net, 3, 2, [7, 9], 1)
        rng = np.random.default_rng(32)
        for t in range(8):
            x, r = rng.normal(size=(2, 3)), rng.random(2)
            for a in (single, many):
                a.receive(x, r)
                a.revise()
                a.issue()
            np.testing.assert_array_equal(single.h, many.h)
            np.testing.assert_array_equal(single.u, many.u)

    def test_paths_have_no_identity_and_private_predictions_cannot_modify_state(self):
        net = weights()
        a, b = [paths.Paths(net, 4, 2, [19, 3], 3) for _ in range(2)]
        order = [2, 0, 1]
        rng = np.random.default_rng(650)
        for _ in range(4):
            x, r = rng.normal(size=(2, 4)), rng.random(2)
            z = rng.uniform(-1, 1, size=(2, 3, 2))
            a.receive(x, r, noise=z)
            b.receive(x, r, noise=z[:, order])
            np.testing.assert_allclose(a.proposal, b.proposal, atol=1e-6)
            np.testing.assert_allclose(a.candidates()[:, order], b.candidates(), atol=1e-6)
            np.testing.assert_allclose(a.influence().sum(1), 1.0, atol=1e-6)
            np.testing.assert_allclose(a.influence()[:, order], b.influence(), atol=1e-6)
            initial = a.h.copy()
            np.testing.assert_allclose(a.alternatives()[2][:, order], b.alternatives()[2], atol=1e-6)
            np.testing.assert_array_equal(initial, a.h)
            for stream in (a, b):
                stream.issue()
                stream.revise()
                stream.update(x[:1], r[:1], [0], elapsed=0.5)
            np.testing.assert_allclose(a.issue(), b.issue(), atol=1e-6)

    def test_fixed_cost_and_wall_clock_are_distinct(self):
        net = weights()
        args = net, "rover", [2, 3], 0
        first = path_check.visit(*args, 3, 1, length=9)[0]
        deep = path_check.visit(*args, 1, 3, length=9)[0]
        waited = path_check.visit(*args, 1, 3, length=9, charge=True)[0]
        np.testing.assert_array_equal(first[:, 5], deep[:, 5])
        self.assertGreater(float(np.abs(deep[:, 0] - waited[:, 0]).max()), 0.0)
        with self.assertRaises(ValueError):
            path_check.visit(*args, 3, 5, length=9, charge=True)


@skipUnless(find_spec("torch"), "Training requires the optional PyTorch environment")
class BranchTraining(TestCase):
    def test_private_paths_are_one_joint_tensor_in_cpu_and_training(self):
        import torch

        from lab.continual.loop import branches, cell, train

        torch.manual_seed(127)
        model = cell.Loop(16, change=40.0, attention=True)
        net = policy.Weights(*(w.detach().numpy().copy() for w in model.parameters()), change=40.0, attention=True)
        agent = paths.Paths(net, 4, 2, [1, 7], 3)
        x, r, z = torch.randn(2, 4), torch.randn(2, 1), torch.rand(2, 3, 2)
        u = torch.zeros(2, 2)
        zero = torch.zeros_like(r)
        z0 = branches.expand(z, 4)
        x0 = x.repeat(1, 3)
        h, out = model(
            model.start(x0, u), x0, torch.zeros_like(x0), r, r, u[:, None].expand_as(z0), z0, zero + 1, zero + 0.25
        )
        agent.receive(x.numpy(), r[:, 0].numpy(), price=0.25, noise=z.numpy())
        for _ in range(3):
            np.testing.assert_allclose(agent.h, h.detach().numpy(), atol=1e-6)
            np.testing.assert_allclose(agent.proposal, model.motor(out).detach().numpy(), atol=1e-6)
            np.testing.assert_allclose(agent.candidates(), branches.separate(model, out, 3).detach().numpy(), atol=1e-6)
            h, out = branches.one_more(model, h, out, x0, r, z0, zero + 0.25, 3)
            agent.revise()
        cfg = config.Recipe(
            clock="paths",
            steps=9,
            batch=10,
            depth=3,
            fork=3,
            local=2,
            auxiliary=0.05,
            replay=1,
            compare=1,
            width=16,
            attention=1,
            change=40.0,
            variety=4,
        )
        batch = train.BatchStep(model, cfg, "cpu", False, False)
        metrics = batch()
        self.assertTrue(torch.isfinite(metrics).all())
        self.assertTrue((model.read.weight.grad.abs().sum(1) > 0).all())
        self.assertEqual(sum(p.numel() for p in model.parameters()), net.count)


class PredictedTrajectories(TestCase):
    def test_later_reward_swap_preserves_first_command_and_identical_future_sham(self):
        from lab.continual.loop import future_check, lookahead
        from lab.continual.loop.imagine import Futures

        net = weights()
        seeds = [103, 109, 117]
        worlds = [lookahead.motion_check.body("rover", s) for s in seeds]
        agent = Futures(net, len(worlds[0].observation), worlds[0].motors, seeds, 3, prefix=True)
        agent.receive(np.stack([w.observation for w in worlds]), np.zeros(3))
        first = agent.issue()
        early = lookahead.move(worlds, first, 2)
        obs = np.stack([w.observation for w in worlds])
        h = agent.h.copy()
        for plan in [np.full((3, 3), 2), np.array([[2, 1, 1], [0, 2, 2], [0, 0, 0]])]:
            matched, actual = lookahead.intervene(agent, worlds, obs, early, plan, flip=1)
            swapped, control = lookahead.intervene(agent, worlds, obs, early, plan)
            np.testing.assert_array_equal(actual, control)
            np.testing.assert_array_equal(matched[:, [1, 4, 5, 9, 10]], 0.0)
            np.testing.assert_array_equal(swapped[:, 9], 0.0)
            np.testing.assert_array_equal(agent.h, h)
            np.testing.assert_array_equal(agent.u, first)
            np.testing.assert_array_equal([w.observation for w in worlds], obs)
        for continuous in (False, True):
            result = lookahead.probe(net, "rover", seeds, checks=(0, 3, 8), continuous=continuous)
            np.testing.assert_array_equal(result[1, ..., 0], 3.0)
            _, calls, details = future_check.visit(
                net, "rover", seeds, 0, 3, 3, length=9, measure=True, continuous=continuous, prefix=True
            )
            width = 1 + int(continuous)
            np.testing.assert_array_equal(result[0, ..., 0], (calls[::width][[0, 3, 8]] == 2).sum(-1).T)
            self.assertEqual(len(details), 3 * width)
            np.testing.assert_array_equal(details[:, :, 0, :, 6], 0.0)

    def test_internal_sampling_is_independent_of_earlier_stops_in_other_lives(self):
        from lab.continual.loop import future_check

        net = weights()
        seeds = [300100, 300101, 300102, 300103]
        for fresh in (True, False):

            def visit(batch, fresh=fresh):
                return future_check.visit(net, "rover", batch, 0, 3, 3, length=70, evidence=fresh)[:2]

            grouped, draws = visit(seeds)
            self.assertTrue((np.ptp(draws.max(-1), axis=1) > 0).any())
            for j, seed in enumerate(seeds):
                single, own = visit([seed])
                np.testing.assert_array_equal(draws[:, j], own[:, 0])
                np.testing.assert_allclose(grouped[j], single[0], rtol=0, atol=1e-12)

    def test_exact_cost_interventions_and_prediction_influence(self):
        from lab.continual.loop import future_check

        net = weights()
        args = net, "rover", [2, 3, 7, 9], 40, 3, 3
        base, calls, details = future_check.visit(*args, length=18, measure=True)
        normal, normal_calls, _ = future_check.visit(*args, length=18)
        np.testing.assert_array_equal(base, normal)
        np.testing.assert_array_equal(calls, normal_calls)
        self.assertTrue((calls.max(2) > calls.min(2)).any())
        # Physical alternatives are exactly tied before a delayed action can matter.
        np.testing.assert_array_equal(np.ptp(details[:, :, 0, :, 1], axis=2), 0.0)
        flat, actual, _ = future_check.visit(*args, length=18, schedule=calls, intervention="flat")
        np.testing.assert_array_equal(calls, actual)
        self.assertGreater(float(abs(base[:, 0] - flat[:, 0]).max()), 0.0)
        with self.assertRaises(ValueError):
            future_check.visit(*args, length=18, schedule=calls + 8)

    def test_a_real_packet_can_interrupt_nonuniform_depth(self):
        from lab.continual.loop.imagine import Futures

        net = weights()
        model = Futures(net, 3, 2, [7, 9], 3)
        x = np.array([[0.03, 0.22, -0.1], [0.02, 0.1, -0.3]], np.float32)
        model.receive(x, [0, 0.2])
        first = model.issue()
        hidden = model.h.copy()
        idx = np.array([[True, False, True], [False, False, False]])
        model.project(idx)
        np.testing.assert_array_equal(model.h[0, 3:6], hidden[0, 3:6])
        np.testing.assert_array_equal(model.h[1], hidden[1])
        np.testing.assert_array_equal(model.x, np.tile(x, (1, 3)))
        np.testing.assert_array_equal(model.u, first)
        with self.assertRaises(ValueError):
            model.project(~idx)
        model.update(x[:1] * 2, [0.17], [0], elapsed=0.5)
        np.testing.assert_array_equal(model.active[0], True)
        np.testing.assert_array_equal(model.positions[0], np.tile(x[:1] * 2, (3, 1)))
        np.testing.assert_array_equal(model.u, first)
        model.project(np.array([[True, True, True], [False, False, False]]))
        np.testing.assert_array_equal(model.spent, [[2, 1, 2], [0, 0, 0]])

    def test_control_only_branch_does_not_consult_the_diagnostic_logits(self):
        net = weights()
        a, b = net.read.copy(), net.read_bias.copy()
        unused = [1, 2, 3, 5, 6]
        a[unused] = b[unused] = 0
        changed = policy.Weights(net.mix, net.mix_bias, a, b, net.attention, net.change)
        for k in (0, 3):

            def run(w, k=k):
                if k:
                    return path_check.visit(w, "rover", [2, 3], 0, k, 3, adaptive=True, length=27)[:2]
                return streaming.rollout(w, "rover", [2, 3], 0, length=27)

            for x, y in zip(run(net), run(changed), strict=True):
                np.testing.assert_array_equal(x, y)

    @skipUnless(find_spec("torch"), "Training requires the optional PyTorch environment")
    def test_training_matches_sparse_execution_and_no_motor_gradient_from_labels(self):
        import torch

        from lab.continual.loop import branches, cell, future, train
        from lab.continual.loop.imagine import Futures

        torch.manual_seed(125)
        net = cell.Loop(16, change=40.0, attention=True)
        w = policy.Weights(*(p.detach().numpy().copy() for p in net.parameters()), change=40.0, attention=True)
        f = Futures(w, 4, 2, [1, 7], 3)
        x, r, z = torch.randn(2, 4), torch.randn(2, 1), torch.rand(2, 3, 2)
        u = torch.zeros(2, 2)
        zero = torch.zeros_like(r)
        noise = branches.expand(z, 4)
        inputs = x.repeat(1, 3)
        state = net.start(inputs, u)
        packet = inputs, torch.zeros_like(inputs), r, r, u[:, None].expand_as(noise), noise, zero + 1, zero + 0.25
        h, out = net(state, *packet)
        f.receive(x.numpy(), r[:, 0].numpy(), noise=z.numpy(), price=0.25)
        f.issue()
        feedback = r.expand(-1, 3)
        for mask in (np.ones((2, 3), bool), np.array([[True, False, True], [False, True, False]])):
            h, out, inputs, feedback = future.advance(net, h, out, inputs, feedback, noise, zero + 0.25, 3)
            f.project(mask)
            np.testing.assert_allclose(
                f.h.reshape(2, 3, 4, 2, 16)[mask], h.detach().numpy().reshape(2, 3, 4, 2, 16)[mask], atol=1e-6
            )
            np.testing.assert_allclose(f.positions[mask], inputs.detach().numpy().reshape(2, 3, 4)[mask], atol=1e-6)
            np.testing.assert_allclose(f.feedback[mask], feedback.detach().numpy()[mask], atol=1e-6)
        env = train.Practice(2, 12, 4, 2, "cpu", variety=4, fast=1.0)
        norms = []
        for detach in (False, True):
            net.zero_grad()
            loss = branches.supervise(net, env, env.start(), 0, state, packet, 3, detach=detach)
            loss.backward()
            norms.append((loss.item(), net.read.weight.grad[0].norm().item()))
        self.assertEqual(norms[0][0], norms[1][0])
        self.assertGreater(norms[0][1], 0.0)
        self.assertEqual(norms[1][1], 0.0)
        net.zero_grad()
        future.labels(net, env, env.start(), 0, state, packet, 3, 3).backward()
        self.assertEqual(net.read.weight.grad[0].norm().item(), 0.0)
        cfg = config.Recipe(
            clock="future",
            steps=8,
            batch=10,
            depth=3,
            fork=3,
            local=2,
            auxiliary=0.05,
            replay=1,
            compare=1,
            width=16,
            attention=1,
            change=40.0,
            variety=4,
            fast=1.0,
        )
        self.assertTrue(torch.isfinite(train.BatchStep(net, cfg, "cpu", False, False)()).all())
        self.assertTrue((net.read.weight.grad.norm(dim=1) > 0).all())

    @skipUnless(find_spec("torch"), "Training requires the optional PyTorch environment")
    def test_elapsed_feature_is_a_trainable_column_in_the_same_cell(self):
        import torch

        from lab.continual.loop import branches, cell, future, train
        from lab.continual.loop.imagine import Futures

        torch.manual_seed(127)
        model = cell.Loop(16, change=40.0, attention=True, time_feature=True)
        params = [p.detach().numpy().copy() for p in model.parameters()]
        self.assertEqual(len(params), 4)
        w = policy.Weights(*params, change=40.0, attention=True, time_feature=True)
        f = Futures(w, 4, 2, [31, 71], 3)
        x, r, z = torch.randn(2, 4), torch.randn(2, 1), torch.rand(2, 3, 2)
        u = torch.zeros(2, 2)
        zero = torch.zeros_like(r)
        noise = branches.expand(z, 4)
        inputs = x.repeat(1, 3)
        state = model.start(inputs, u)
        packet = inputs, torch.zeros_like(inputs), r, r, u[:, None].expand_as(noise), noise, zero + 1, zero + 0.25
        h, out = model(state, *packet)
        f.receive(x.numpy(), r[:, 0].numpy(), noise=z.numpy(), price=0.25)
        np.testing.assert_allclose(f.h, h.detach().numpy(), atol=2e-6)
        for j in range(3):
            h, out, inputs, r = future.advance(model, h, out, inputs, r.expand(-1, 3), noise, zero + 0.25, 3)
            f.project(np.ones((2, 3), bool))
            np.testing.assert_allclose(f.h, h.detach().numpy(), atol=2e-6)
            np.testing.assert_allclose(f.proposal, model.motor(out).detach().numpy(), atol=2e-6)
        cfg = config.Recipe(
            clock="anchored",
            steps=8,
            batch=10,
            depth=3,
            fork=3,
            local=2,
            auxiliary=0.05,
            replay=1,
            compare=1,
            width=16,
            attention=1,
            change=40.0,
            variety=4,
            fast=1.0,
        )
        self.assertTrue(torch.isfinite(train.BatchStep(model, cfg, "cpu", False, False)()).all())
        self.assertGreater(float(model.mix.weight.grad[:, -1].norm()), 0.0)

    def test_sent_prefix_reanchors_before_second_budget_and_forks_are_private(self):
        from copy import deepcopy

        from lab.continual import motion_check
        from lab.continual.loop import future_check
        from lab.continual.loop.imagine import Futures

        net = weights()
        w = motion_check.body("rover", 321)
        agent = Futures(net, len(w.observation), w.motors, [321], 3, prefix=True)
        agent.receive(w.observation[None], [0.0])
        first = agent.issue()
        np.testing.assert_array_equal(agent.branch_commands(), np.repeat(first[:, None], 3, 1))
        origin = w.observation.copy()
        q = np.zeros_like(first)
        control = deepcopy(w)
        result = control.step(first[0], ticks=2)
        record = future_check.audit(agent, [w], 0, q, 3)
        np.testing.assert_array_equal(record[0, 0, :, 1], np.repeat(result, 3))
        self.assertGreater(float(record[0, 1, :, 6].max()), 0.0)
        plan = np.ones((1, 3), int)
        future_check.predict_window(agent, [w], 0, q, 2, plan, "exact")
        np.testing.assert_array_equal(origin, w.observation)
        np.testing.assert_allclose(agent.positions[0], np.tile(control.observation, (3, 1)), atol=1e-6)
        np.testing.assert_allclose(agent.feedback, result, atol=1e-6)
        np.testing.assert_array_equal(agent.u, first)
        agent.update(control.observation[None], [result], slice(None), elapsed=0.5)
        second = agent.issue()
        np.testing.assert_array_equal(agent.branch_commands(), np.repeat(second[:, None], 3, 1))
        with self.assertRaises(ValueError):
            future_check.predict_window(agent, [control], 0, q, 2, None, "exact")
        for d in (0, 40):
            args = net, "rover", [331, 332], d, 3, 3
            options = {"prefix": True, "continuous": True, "length": 15}
            v, calls, _ = future_check.visit(*args, **options)
            self.assertEqual(calls.shape, (30, 2, 3))
            self.assertGreater(int(calls[1::2].sum()), 0)
            np.testing.assert_allclose(v[:, 5], calls.sum((0, 2)) / 15, atol=1e-12)
            replay, _, _ = future_check.visit(*args, schedule=calls, **options)
            np.testing.assert_array_equal(v, replay)
            exact, used, _ = future_check.visit(*args, schedule=calls, intervention="exact", **options)
            np.testing.assert_array_equal(used, calls)
            self.assertTrue(np.isfinite(exact).all())

    @skipUnless(find_spec("torch"), "Training requires the optional PyTorch environment")
    def test_prediction_gradient_intervention_leaves_forward_decisions_intact(self):
        import torch

        from lab.continual.loop import cell, train

        torch.manual_seed(127)
        model = cell.Loop(16, change=40.0, attention=True, time_feature=True)

        def run(clock, auxiliary=0.0):
            torch.manual_seed(127)
            cfg = config.Recipe(
                clock=clock,
                steps=12,
                batch=10,
                depth=3,
                fork=3,
                local=2,
                auxiliary=auxiliary,
                replay=1,
                compare=1,
                width=16,
                attention=1,
                change=40.0,
                variety=4,
                fast=1.0,
                cost=0.0,
            )
            stats = train.BatchStep(model, cfg, "cpu", False, False)()
            return stats, model.read.weight.grad.detach().norm(dim=1)

        ordinary, base = run("anchored")
        frozen, limited = run("isolated")
        torch.testing.assert_close(frozen, ordinary, atol=0.0, rtol=0.0)
        self.assertTrue((base[1:3] > 0).all())
        self.assertTrue((limited[1:3] == 0).all())
        self.assertGreater(float(limited[0]), 0.0)
        for case in ("isolated", "prefix", "continuous"):
            v, g = run(case, 0.025)
            self.assertTrue(torch.isfinite(v).all())
            self.assertTrue((g > 0).all())
