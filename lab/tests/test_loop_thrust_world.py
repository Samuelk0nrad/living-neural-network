"""CPU mechanics, anonymous packets and differentiable shared losses. No fitting."""

import math
from copy import copy
from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Torch training only")
class ThrustPractice(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.thrust_world import ThrustWorld

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(366791)
        self.world = ThrustWorld

    def test_layout_limits_and_physical_clock(self):
        import torch

        for sensors, motors in ((11, 4), (39, 6), (12, 3), (38, 7)):
            with self.assertRaises(ValueError):
                self.world(2, 4, sensors, motors, "cpu")
        for fast in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                self.world(2, 4, 12, 4, "cpu", fast=fast)
        for fast, expected in ((0, {1}), (0.5, {0.5, 1}), (1, {0.5})):
            env = self.world(8, 10, 12, 4, "cpu", fast=fast)
            self.assertEqual(set(env.periods.flatten().tolist()), expected)
            self.assertTrue(torch.all(env.since(0) == 1))
            self.assertTrue(torch.equal(env.since(4), env.interval(3)))
            self.assertEqual(env.noise.shape, (10, 8, 4))
            self.assertEqual(env.commands.shape, env.noise.shape)
            self.assertFalse(torch.equal(env.commands, env.noise))
            self.assertEqual(env.price.shape, (8, 1))

    def test_balanced_thrust_free_fall_and_tilt_on_each_ring(self):
        import torch

        for motors in (4, 5, 6):
            env = self.world(3, 2, 12, motors, "cpu")
            env.switch.fill_(-1)
            env.drag.zero_()
            # Equal physical thrust per rotor, accounting for differing efficiencies.
            drive = env.gravity / (motors * env.wrench[:, 0])
            drive[1].zero_()
            u = env.u.scatter(1, env.motor_order, 2 * drive - 1) * env.flip
            q = env.level.clone()
            q[2] = torch.tensor([1, 0, 1, 0]) / math.sqrt(2)  # +90° pitch
            zero = torch.zeros_like(env.position)
            state = (zero, zero, q, zero, env.price, zero, drive, u)
            after, reward = env.step(state, u, 0)
            acceleration = env.gravity * torch.tensor([[0, 0, 0], [0, 0, -1], [1, 0, -1]])
            torch.testing.assert_close(after[1], 0.04 * acceleration)
            torch.testing.assert_close(after[0], 0.5 * 0.04**2 * acceleration)
            torch.testing.assert_close(after[2], q)
            torch.testing.assert_close(after[3], zero)
            self.assertEqual(float(reward[0, 0]), 1.0)
            self.assertTrue(torch.all(reward[1:] < 1))
            self.assertTrue(torch.all(torch.linalg.matrix_rank(env.wrench) == 4))

    def test_differential_drives_turn_the_body_and_redirect_lift(self):
        import torch

        env = self.world(1, 2, 12, 4, "cpu")
        env.spin_drag.zero_()
        env.drag.zero_()
        # Opposite arms produce opposite roll/pitch moments, with the same yaw.
        moment = env.wrench[:, 1:] / env.wrench[:, :1]
        torch.testing.assert_close(moment[:, :2, 0], -moment[:, :2, 2])
        torch.testing.assert_close(moment[:, 2, 0], moment[:, 2, 2])
        torch.testing.assert_close(moment[:, 2, 0], -moment[:, 2, 1])
        drive = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        u = env.u.scatter(1, env.motor_order, 2 * drive - 1) * env.flip
        zero = torch.zeros_like(env.position)
        state = (zero, zero, env.level, zero, env.price, zero, drive, u)
        after, _ = env.step(state, u, 0)
        rate = 0.04 * env.wrench[:, 1:, 0]
        torch.testing.assert_close(after[3], rate)
        torch.testing.assert_close(after[2][:, 1:] / after[2][:, :1], 0.01 * rate)
        sideways = torch.stack((rate[:, 1], -rate[:, 0]), 1)
        self.assertGreater(float((after[1][:, :2] * sideways).sum()), 0)

    def test_body_frame_observations_and_unrelated_ports(self):
        import torch

        env = self.world(16, 8, 38, 6, "cpu")
        p, v, q, rates, rest, goal, drive, pending = env.start()
        q = torch.tensor([[1.0, 0, 1, 0]]).expand_as(q) / math.sqrt(2)
        v = torch.tensor([[3.0, -6, 9]]).expand_as(v)
        rates = torch.tensor([[5.0, -2.5, 0]]).expand_as(rates)
        goal = p + torch.tensor([[2.0, 4, 6]])
        state = (p, v, q, rates, rest, goal, drive, pending)
        packet = env.observe(state, 3)
        self.assertEqual(packet.shape, (16, 38))
        self.assertTrue(torch.all(env.sign.abs() == 1))
        self.assertGreater(len(env.order.unique(dim=0)), 1)
        self.assertGreater(len(env.motor_order.unique(dim=0)), 1)
        self.assertGreater(len(env.flip.unique(dim=0)), 1)
        raw = torch.zeros_like(packet).scatter(1, env.order, packet / (env.sign * env.gain))
        expected = torch.tensor([[-1.0, 0, 0, -3, -2, 1, 1, -0.5, 0, -3, 2, 1]])
        torch.testing.assert_close(raw[:, :12], expected.expand(16, -1))
        torch.testing.assert_close(raw[:, 12:], (env.phase + 3 * env.frequency).sin())
        # No queue, internal rotor state, rest flag or "clean" privileged reading.
        private = (p, v, q, rates, rest + 1, goal, drive * 0, pending + 1)
        self.assertTrue(torch.equal(packet, env.observe(private, 3, clean=True)))

    def test_renaming_and_reversing_wires_preserves_the_physics(self):
        import torch

        env = self.world(5, 8, 19, 5, "cpu")
        other = copy(env)
        other.motor_order = (env.motor_order + 1) % env.motors
        other.flip = -env.flip.roll(1, 1)
        other.order = env.order.roll(2, 1)
        other.gain = env.gain.roll(2, 1)
        other.sign = -env.sign.roll(2, 1)
        state, renamed = env.start(), other.start()
        rng = torch.get_rng_state()
        for t, u in enumerate(env.commands):
            self.assertTrue(torch.equal(other.observe(renamed, t), -env.observe(state, t).roll(2, 1)))
            # An alternative command must leave all subsequent draws and steps intact.
            env.step(state, env.noise[t], t)
            state, reward = env.step(state, env.issued(u, t), t)
            renamed, score = other.step(renamed, -u.roll(1, 1), t)
            self.assertTrue(torch.equal(env.feedback(reward, t + 1), score))
            for x, y in zip(state[:-1], renamed[:-1], strict=True):
                self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_motor_time_constant_impulse_and_queue(self):
        import torch

        env = self.world(3, 4, 12, 4, "cpu")
        env.lag[:, 0] = torch.tensor([0.0, 0.02, 0.04])
        env.tau.fill_(0.04)
        env.rates.zero_()
        env.spin_drag.zero_()
        u = (0.4 * env.flip).requires_grad_()
        one, _ = env.step(env.start(), u, 0)
        fraction = 1 - env.lag / 0.04
        response = 1 - (-fraction).exp()
        torch.testing.assert_close(one[6], (0.5 + 0.2 * response).expand_as(u))
        mean = 0.5 + 0.2 * (fraction - response)
        torch.testing.assert_close(one[3], 0.04 * env.wrench[:, 1:].sum(2) * mean)
        first = torch.autograd.grad(one[6].sum(), u, retain_graph=True)[0]
        torch.testing.assert_close(first, 0.5 * response * env.flip)
        two, _ = env.step(one, env.u, 1)
        later = torch.autograd.grad(two[6].sum(), u)[0]
        self.assertTrue(torch.all(first[-1] == 0))
        self.assertTrue(torch.all(later[-1].abs() > 0))
        waited, _ = env.step(env.start(), u, 0, wait=0.5 * env.elapsed)
        self.assertTrue(torch.all(waited[6] == 0.5))

    def test_smooth_multistep_derivative_matches_finite_differences(self):
        import torch

        env = self.world(2, 4, 16, 5, "cpu")
        for name, value in vars(env).items():
            if torch.is_tensor(value) and value.is_floating_point():
                setattr(env, name, value.double())
        env.lag[:, 0] = torch.tensor([0.012, 0.04], dtype=torch.float64)

        def outcomes(u):
            state, _ = env.step(env.start(), u, 0)
            state, _ = env.step(state, env.commands[1], 1)
            state, reward = env.step(state, env.commands[2], 2)
            return torch.cat((*state[:4], env.observe(state, 3), reward), 1)

        u = (0.5 * env.commands[0]).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(outcomes, (u,), fast_mode=True))
        grad = torch.autograd.grad(outcomes(u)[:, -1].sum(), u)[0]
        self.assertTrue(torch.all(grad.abs() > 0))

    def test_contact_freezes_pose_then_clears_the_previous_flight(self):
        import torch

        env = self.world(3, 4, 12, 4, "cpu")
        env.rest.fill_(2)
        env.periods[1, 1] = 1
        env.position[0, 2] = -env.region[0, 2] + 0.01
        env.velocity[0, 2] = -3
        env.position[1, 0] = env.region[1, 0] - 0.01
        env.velocity[1, 0] = 3
        u = env.commands[0].requires_grad_()
        crash, r = env.step(env.start(), u, 0)
        self.assertTrue(torch.equal(crash[4][:, 0], torch.tensor([2.0, 2, 0])))
        self.assertTrue(torch.all(r[:2] == -1))
        self.assertTrue(torch.equal(crash[0][0, 2], -env.region[0, 2]))
        self.assertTrue(torch.equal(crash[0][1, 0], env.region[1, 0]))
        grad = torch.autograd.grad(env.observe(crash).sum() + r.sum(), u)[0]
        self.assertTrue(torch.all(grad[:2] == 0))
        mid, r = env.step(crash, env.commands[1], 1)
        self.assertTrue(torch.all(r[:2] == -1))
        self.assertTrue(torch.equal(mid[0][0], crash[0][0]))
        self.assertTrue(torch.equal(mid[2][0], crash[2][0]))
        self.assertTrue(torch.equal(mid[4][:, 0], torch.tensor([1.0, 0, 0])))
        after, r = env.step(mid, env.commands[2], 2)
        self.assertTrue(r[0, 0] == -1)
        for state, row in ((mid, 1), (after, 0)):
            for j in (0, 1, 3, 4, 7):
                self.assertTrue(torch.all(state[j][row] == 0))
            self.assertTrue(torch.equal(state[2][row], env.level[row]))
            self.assertTrue(torch.all(state[6][row] == 0.5))

    def test_traced_step_can_change_contact_decisions(self):
        import torch

        env = self.world(4, 4, 38, 5, "cpu")

        def transition(state, u):
            after, reward = env.step(state, u, 0)
            return after, env.observe(after, 1), reward

        trace = torch.compile(transition, backend="eager", fullgraph=True)
        u = env.commands[0].requires_grad_()
        trace(env.start(), u)
        p, v, q, rates, rest, *tail = env.start()
        p = p.clone()
        p[1, 2] = -env.region[1, 2] - 0.1
        rest[2:, 0] = torch.tensor([1, 3])
        state = (p, v, q, rates, rest, *tail)
        eager = transition(state, u)
        actual = trace(state, u)
        torch.testing.assert_close(actual, eager)
        expected_rest = torch.tensor([0.0, 0.0, 0.0, 2.0])
        expected_rest[1] = env.rest[1, 0]
        self.assertTrue(torch.equal(actual[0][4][:, 0], expected_rest))
        expected = torch.autograd.grad(eager[-1].sum(), u)[0]
        torch.testing.assert_close(torch.autograd.grad(actual[-1].sum(), u)[0], expected)

    def test_long_rollout_stays_finite_across_relaunches(self):
        import torch

        env = self.world(8, 160, 38, 6, "cpu", fast=0.5)
        commands = env.commands.requires_grad_()
        state = env.start()
        trace = []
        for t, u in enumerate(commands):
            state, reward = env.step(state, u, t)
            trace.append((state[2], state[3], state[4], reward))
        q, rates, rest, rewards = (torch.stack(xs) for xs in zip(*trace, strict=True))
        torch.testing.assert_close(q.norm(dim=2), torch.ones_like(q[:, :, 0]), rtol=0, atol=2e-7)
        self.assertTrue(torch.all(rates.abs() <= 12))
        self.assertTrue(torch.all(rewards.abs() <= 1))
        self.assertTrue(((rest[:-1] > 0) & (rest[1:] == 0)).any())
        grad = torch.autograd.grad(rewards.sum(), commands)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue(grad.abs().sum() > 0)

    def test_pretraining_and_online_losses_share_one_loop(self):
        import torch

        from lab.continual.loop import learning, online
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.config import Recipe

        net = Loop(8, attention=True)
        for sensors, motors in ((12, 4), (38, 6)):
            env = self.world(3, 8, sensors, motors, "cpu")
            cfg = Recipe(
                width=8,
                batch=3,
                steps=8,
                sensors=sensors,
                motors=motors,
                variety=4,
                fast=1,
                clock="online",
                depth=2,
                attention=1,
                auxiliary=0.05,
                local=1,
                replay=1,
                compare=1,
            )
            for loss, stats in (learning.teach(net, env, cfg, pretrain=True), online.live(net, env, cfg)):
                self.assertEqual(stats.shape, (5,))
                self.assertTrue(torch.isfinite(stats).all())
                self.assertGreater(float(stats[3]), 0)
                self.assertTrue(torch.isfinite(loss))
                gradients = torch.autograd.grad(loss, tuple(net.parameters()))
                for gradient in gradients:
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(float(gradient.abs().sum()), 0)
