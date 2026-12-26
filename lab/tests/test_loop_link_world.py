"""Physical effects and training interfaces of the random linkages."""

import math
from copy import copy
from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Torch training only")
class Linkages(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(31009)

    def test_packet_layouts_and_calibration(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        for motors in range(2, 7):
            for sensors in range(motors + 2, 25):
                world = LinkWorld(3, 5, sensors, motors, "cpu", fast=0.4)
                self.assertEqual(world.noise.shape, (5, 3, motors))
                self.assertEqual(world.commands.shape, world.noise.shape)
                self.assertEqual(world.periods.shape, (5, 3, 1))
                self.assertTrue(torch.equal(world.since(0), torch.ones(3, 1)))
                self.assertTrue(torch.equal(world.since(1), world.interval(0)))
                state, reward = world.step(world.start(), world.commands[0], 0)
                packet = world.observe(state, 1)
                self.assertEqual(packet.shape, (3, sensors))
                self.assertTrue(torch.isfinite(packet).all())
                self.assertTrue((world.sign.abs() == 1).all())
                raw = (packet * world.sign / world.calibration).gather(1, world.order.argsort(1))
                torch.testing.assert_close(raw[:, :2], world.goal - state[-1][:, 0])
                torch.testing.assert_close(raw[:, 2 : 2 + motors], (state[0] + world.phase).sin())
                d2 = raw[:, :2].square().sum(1, keepdim=True)
                torch.testing.assert_close(reward, 2 / (1 + d2 / world.scale.square()) - 1)
                world.calibration.mul_(0.5)
                torch.testing.assert_close(world.observe(state), packet * 0.5)
                self.assertTrue(torch.equal(world.step(world.start(), world.commands[0], 0)[1], reward))
        for sensors, motors in ((3, 1), (6, 5), (25, 6), (9, 7)):
            with self.assertRaises(ValueError):
                LinkWorld(1, 1, sensors, motors, "cpu")

    def test_clock_drives_lag_and_inertia(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        with torch.random.fork_rng(devices=[]):
            quick = LinkWorld(8, 4, 8, 3, "cpu")
        slow = LinkWorld(8, 4, 8, 3, "cpu", fast=0.0)
        # With constant input and no transit delay the filter response depends
        # only on physical time. Joint integration is an Euler approximation.
        command = quick.commands[0]
        for world, period in ((quick, 0.5), (slow, 1.0)):
            world.delay.zero_()
            world.change.fill_(-1)
            self.assertTrue((world.since(1) == period).all())
            state, _ = world.step(world.start(), command, 0)
            drive = command.gather(1, world.motor_order) * world.responses[0]
            speed = 0.08 * period * world.gain * drive / world.inertia
            torch.testing.assert_close(state[1], speed)
            torch.testing.assert_close(state[0], world.angle + 0.08 * period * speed)
        half, _ = quick.step(quick.start(), command, 0)
        two, _ = quick.step(half, command, 1)
        full, _ = slow.step(slow.start(), command, 0)
        torch.testing.assert_close(two[2], full[2])

    def test_tip_drag_couples_joints_and_dissipates_energy(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        world = LinkWorld(3, 2, 4, 2, "cpu")
        world.base.zero_()
        world.length[:] = torch.tensor([0.7, 0.3])
        world.angle[:] = torch.tensor([[0, 0], [0, math.pi / 2], [0, math.pi]])
        world.drag.fill_(1)
        world.inertia.fill_(1)
        angle, speed, drive, pending, arms = world.start()
        torch.testing.assert_close(arms[:, 0], torch.tensor([[1.0, 0], [0.7, 0.3], [0.4, 0]]))
        speed[:, 0] = 1
        state, _ = world.step((angle, speed, drive, pending, arms), world.u, 0)
        drag_torque = (state[1] - speed) / 0.04 + world.damping * speed
        # A unit angular rate at the base gives a tip speed equal to its radius.
        # The second joint's drag torque even changes sign when folded back.
        torch.testing.assert_close(drag_torque[:, 0], -torch.tensor([1.0, 0.58, 0.16]))
        torch.testing.assert_close(drag_torque[:, 1], torch.tensor([-0.30, -0.09, 0.12]))
        self.assertTrue((state[1].square().sum(1) < speed.square().sum(1)).all())

    def test_rewiring_acts_on_arrivals_without_resetting_momentum(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        world = LinkWorld(2, 4, 14, 3, "cpu")
        world.change.fill_(1)
        world.after = torch.tensor([[-1.0, 1.0, 1.0], [1.0, 0.4, -1.0]])
        world.motor_order[:] = torch.tensor([1, 2, 0])
        other = copy(world)
        other.change = torch.full_like(world.change, -1)
        state, first = world.step(world.start(), world.commands[0], 0)
        self.assertTrue(torch.equal(first, other.step(other.start(), world.commands[0], 0)[1]))
        u = world.commands[1]
        for wait in (None, world.elapsed):
            # Compare against unchanged wiring with exactly the same physical
            # inputs, including the fraction still in transit at the change.
            equivalent = (*state[:3], state[3] * world.after, state[4])
            expected, score = other.step(equivalent, u * world.after, 1, wait=wait)
            actual, reward = world.step(state, u, 1, wait=wait)
            self.assertTrue(torch.equal(actual[3], u))
            for i in (0, 1, 2, 4):
                torch.testing.assert_close(actual[i], expected[i])
            torch.testing.assert_close(reward, score)
            torch.testing.assert_close(world.observe(actual), other.observe(expected))
            unchanged, _ = other.step(state, u, 1, wait=wait)
            affected = world.after.gather(1, world.motor_order) != 1
            self.assertTrue(torch.equal(actual[2] != unchanged[2], affected))
        # Rewiring an idle motor causes no jump, even exactly at the goal.
        idle = world.start()
        world.goal = idle[-1][:, 0]
        zero = world.u.clone().requires_grad_()
        still, reward = world.step(idle, zero, 1)
        for a, b in zip(still, idle, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue((reward == 1).all())
        self.assertTrue((torch.autograd.grad(reward.sum(), zero)[0] == 0).all())

    def test_continuous_angles_and_gradients_through_changes(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        world = LinkWorld(2, 4, 24, 4, "cpu", fast=0.5)
        world.change.fill_(2)
        initial = tuple(x.double() for x in world.start())
        angle = initial[0] + 2 * math.pi
        wrapped = (angle, *initial[1:4], world.arms(angle))
        # Recompute the initial geometry in double precision for both paths.
        initial = (*initial[:4], world.arms(initial[0]))
        torch.testing.assert_close(world.observe(wrapped), world.observe(initial), atol=1e-12, rtol=0)

        def outcomes(commands):
            state = initial
            for t, u in enumerate(commands):
                state, reward = world.step(state, u, t)
            return torch.cat((world.observe(state), reward), 1)

        tape = world.commands.double().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(outcomes, (tape,), fast_mode=True))
        grad = torch.autograd.grad(outcomes(tape)[:, -1].sum(), tape)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs() > 0).all())

    def test_local_control_before_and_after_motor_changes(self):
        import torch

        from lab.continual.loop.link_world import LinkWorld

        def response(world, start, command):
            state = world.start()
            for t in range(start, start + 3):
                state, _ = world.step(state, command, t)
            return torch.cat((state[-1][:, 0], world.observe(state)), 1)

        for motors in range(2, 7):
            world = LinkWorld(64, 12, 24, motors, "cpu")
            world.change.fill_(3)
            columns = []
            for start in (0, 3):
                differences = []
                for du in 1e-5 * torch.eye(motors, dtype=torch.float64):
                    plus = response(world, start, world.u + du)
                    minus = response(world, start, world.u - du)
                    differences.append((plus - minus) / 2e-5)
                jac = torch.stack(differences, 2)
                # Two independent task directions and distinct measurable
                # consequences of every motor in these sampled local poses.
                self.assertTrue((torch.linalg.svdvals(jac[:, :2])[:, -1] > 1e-6).all())
                self.assertTrue((torch.linalg.svdvals(jac[:, 2:])[:, -1] > 1e-6).all())
                columns.append(jac)
            torch.testing.assert_close(columns[1], columns[0] * world.after[:, None], rtol=1e-6, atol=1e-9)

    def test_shared_pretraining_and_online_backward(self):
        import torch

        from lab.continual.loop import learning, online
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.config import Recipe
        from lab.continual.loop.link_world import LinkWorld

        for sensors, motors in ((4, 2), (24, 6)):
            cfg = Recipe(
                batch=3,
                steps=8,
                sensors=sensors,
                motors=motors,
                width=8,
                clock="online",
                variety=4,
                depth=2,
                fast=1.0,
                auxiliary=0.02,
                local=2,
                compare=1,
                replay=1,
            )
            net = Loop(cfg.width, attention=True)
            world = LinkWorld(cfg.batch, cfg.steps, sensors, motors, "cpu")
            for pretrain in (True, False):
                net.zero_grad()
                if pretrain:
                    loss, stats = learning.teach(net, world, cfg, pretrain=True)
                else:
                    loss, stats = online.live(net, world, cfg)
                loss.backward()
                self.assertEqual(stats.shape, (5,))
                self.assertTrue(torch.isfinite(stats).all())
                if not pretrain:
                    self.assertGreater(net.read.weight.grad[0].norm().item(), 0)
                for param in net.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.norm().item(), 0)
