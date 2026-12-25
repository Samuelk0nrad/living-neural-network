"""An arrival can occur at a boundary without the controller seeing the future clock."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import config, packets, policy


def weights():
    rng = np.random.default_rng(433)
    w = 13
    return policy.Weights(
        *(rng.normal(0, 0.15, s).astype(np.float32) for s in ((2 * w, 3 * w + 9), (2 * w,), (8, w), (8,))),
        change=40.0,
        attention=True,
        time_feature=True,
    )


class Immediate(TestCase):
    def test_arrival_groups_are_disjoint_and_preserve_counts(self):
        from lab.continual.loop import findings

        starts, tapes = set(), set()
        for g in (0, *packets.REPEATS):
            ids = packets.starts(g)
            self.assertTrue(starts.isdisjoint(ids))
            starts.update(ids)
            tape = packets.timeline("irregular", group=g)
            self.assertNotIn(tape.tobytes(), tapes)
            tapes.add(tape.tobytes())
            np.testing.assert_array_equal(np.bincount(tape), [0, 100, 100, 100, 100])
            np.testing.assert_array_equal(packets.timeline("regular", group=g), np.full(500, 2))
        data = np.zeros((4, len(packets.METHODS), 2, 7, 2, 12, len(packets.FIELDS)))
        data[:, 0, 0, :, 0, :, 0] = 0.5
        data[1:, 1, 0, :, :, :, 0] = 0.3
        s = findings.packet_summary(data)
        self.assertEqual(s["irregular"]["timings"]["learned"], [0.5, 0.0])
        self.assertEqual(s["irregular"]["scores"]["learned"]["score"], 0.25)
        self.assertEqual(s["irregular"]["wins"]["shuffled"], 1)
        self.assertEqual(s["regular"]["wins"]["shuffled"], 0)

    def test_packet_after_one_optional_call_keeps_hidden_state_and_reads_the_actual_history(self):
        net = weights()
        driver = packets.Controller(net, 4, 2, [7, 15], 3, latent=False)
        with self.assertRaises(RuntimeError):
            driver.opportunity()
        x = np.ones((2, 4), np.float32)
        r = np.array([0.15, -0.25], np.float32)
        u = driver.packet(x, r, 1.0)
        a = driver.agent
        old = a.h.copy()
        driver.opportunity(np.array([[True, False, True], [True, True, True]]))
        np.testing.assert_array_equal(a.u, u)
        self.assertGreater(abs(old - a.h).max(), 0.0)
        np.testing.assert_array_equal(a.active[:, 0], True)
        h = a.h.copy()
        next_cmd = driver.packet(x + 2, r - 0.8, 0.5)
        np.testing.assert_array_equal(a.spent, 0)
        np.testing.assert_array_equal(a.active, True)
        np.testing.assert_array_equal(a.calls, 1)
        hh, out = net.advance(
            h,
            np.tile(x + 2, (1, 3)),
            np.tile(np.full_like(x, 2), (1, 3)),
            r - 0.8,
            (r - 0.8) - r,
            u,
            a.noise,
            0.5,
            0.25,
        )
        np.testing.assert_allclose(hh, a.h, atol=1e-6)
        np.testing.assert_allclose(net.motor(out), next_cmd, atol=1e-6)

    def test_every_private_budget_and_replacement_preserves_time(self):
        net = weights()
        for paths in (1, 3):
            for latent in (True, False):
                seeds = [1, 19, 21]
                for clock in packets.CLOCKS:
                    gaps = packets.timeline(clock, blocks=4)
                    self.assertEqual(gaps.sum(), 40)
                    for lag in (0, 40):
                        args = net, "rover", seeds, lag, paths, latent, gaps
                        x, steps = packets.visit(*args)
                        np.testing.assert_array_equal(packets.visit(*args, plan=steps)[0], x)
                        perm = packets.shuffled(gaps, steps, seeds)
                        y, _ = packets.visit(*args, plan=perm)
                        np.testing.assert_array_equal(x[:, 4:6], y[:, 4:6])
                        for mode in ("cleared", "stale"):
                            z, _ = packets.visit(*args, plan=steps, change=mode)
                            np.testing.assert_array_equal(x[:, 4:7], z[:, 4:7])
                        with self.assertRaises(ValueError):
                            packets.visit(*args, plan=np.broadcast_to(gaps[:, None, None], steps.shape))

    def test_held_commands_and_unannounced_packet_intervals_match_physical_ticks(self):
        x = weights()
        for lag in (0, 40):
            body = motion_check.body("rover", 99)
            driver = packets.Controller(x, len(body.observation), body.motors, [99], 1, latent=True)
            reward = 0.0
            last = 4
            results = []
            queue = [np.zeros(body.motors)] * (lag // 20)
            gaps = np.array([2, 4, 3, 2, 1, 1, 3, 2, 4, 1])
            for gap in gaps:
                cmd = driver.packet(body.observation[None], [reward], last / 4)[0]
                block = []
                for _ in range(gap):
                    queue.append(cmd)
                    block.append(body.step(queue.pop(0), ticks=1))
                reward = np.mean(block)
                last = gap
                results.extend(block)
            plan = np.zeros((len(gaps), 1, 1), int)
            summary, _ = packets.visit(x, "rover", [99], lag, 1, True, gaps, plan=plan)
            self.assertAlmostEqual(summary[0, 0], np.mean(results), places=12)
            self.assertEqual(summary[0, 3], body.crashes)

    def test_incompatible_inputs_fail_before_a_rollout(self):
        with self.assertRaises(ValueError):
            packets.timeline("branch")
        for gaps in ([], [1, 0], [1, 5], [1.0, 2.0]):
            with self.assertRaises(ValueError):
                packets.visit(weights(), "rover", [1], 0, 1, True, gaps)
        with self.assertRaises(ValueError):
            packets.visit(weights(), "rover", [1], 0, 1, True, [2], change="stale")


@skipUnless(find_spec("torch"), "Training environment required")
class PacketTraining(TestCase):
    def test_no_new_parameters_and_identical_training_draws_across_hypotheses(self):
        import torch

        from lab.continual.loop import future, train

        torch.manual_seed(776)
        net = train.Loop(16, attention=True, change=40.0, time_feature=True)
        cfg = config.Recipe(
            width=16,
            clock="packets",
            depth=4,
            fast=1.0,
            batch=12,
            steps=12,
            attention=1,
            variety=4,
            local=4,
            compare=1,
            replay=1,
            auxiliary=0.025,
            fork=1,
            availability=1.0,
        )
        rounds = []
        for paths in (1, 3):
            for clock in config.PACKETS:
                torch.manual_seed(88)
                net.zero_grad()
                c = replace(cfg, clock=clock, fork=paths)
                c.shapes()
                env = train.Practice(c.batch, c.steps, 4, 2, "cpu", variety=4, fast=1.0)
                with patch.object(future, "labels", wraps=future.labels) as labels:
                    loss, stats = future.practice(net, env, c)
                loss.backward()
                self.assertEqual(len(labels.call_args_list), 3)
                self.assertEqual(len(list(net.parameters())), 4)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertTrue(torch.all((env.periods * 4).floor() == env.periods * 4))
                self.assertLessEqual(float(stats[4]), float((env.periods * 4 - 1).mean()) + 1.0e-6)
                rounds.append((env.periods, torch.get_rng_state()))
        for periods, final in rounds:
            torch.testing.assert_close(periods, rounds[0][0])
            self.assertTrue(torch.equal(final, rounds[0][1]))
