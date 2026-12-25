"""Paired physical controls for the training rig. No evaluation worlds are needed."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Torch training only")
class Mechanisms(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(8743119)

    def test_sensors_draws_and_clock_match_across_windows(self):
        import torch

        from lab.continual.loop.mechanisms import Swing, Twin
        from lab.continual.loop.rigs import Rig

        def replay(kind, lag):
            with torch.random.fork_rng(devices=[]):
                world = kind(9, 12, lag=lag)
                trace = []
                for _ in range(4):
                    world.window()
                    state = world.start()
                    trace.extend(
                        (
                            *state,
                            world.observe(state),
                            world.lag,
                            world.price,
                            world.noise,
                            world.commands,
                            world.switch,
                            world.other,
                            world.draws,
                            *world.forces(world.commands[0]),
                        )
                    )
                    world.step(state, world.commands[0], 0)
                return [*trace, torch.get_rng_state()]

        for lag in (False, True):
            reference = replay(Rig, lag)
            for kind in (Twin, Swing):
                for x, y in zip(reference, replay(kind, lag), strict=True):
                    self.assertTrue(torch.equal(x, y))

    def test_twin_angle_has_no_path_to_translation_or_failure(self):
        import torch

        from lab.continual.loop.mechanisms import Twin

        world = Twin(5, 16, lag=False)
        world.window()
        state = world.start()
        for x in state[:4]:
            x.zero_()
        tilted = (*state[:2], 2 * world.max_angle, torch.ones_like(state[3]), *state[4:])
        self.assertFalse(torch.equal(world.observe(state), world.observe(tilted)))
        for t in range(5):
            state, r = world.step(state, world.commands[t], t)
            tilted, other = world.step(tilted, world.commands[t], t)
            self.assertTrue(torch.equal(r, other))
            for j in (0, 1, 4):
                self.assertTrue(torch.equal(state[j], tilted[j]))
        self.assertFalse(tilted[4].any())
        # A wall still ends the trajectory.
        fallen, _ = world.step((2 * world.region, *state[1:]), world.u, 5)
        self.assertTrue(torch.equal(fallen[4], world.rest))

    def test_drive_directions_and_restoring_forces(self):
        import torch

        from lab.continual.loop.mechanisms import Swing, Twin

        for kind in (Twin, Swing):
            world = kind(3, 8, lag=False)
            world.turn.fill_(40)
            world.flip.fill_(1)
            world.balance.zero_()
            world.lift.copy_(world.gravity)
            a = torch.zeros_like(world.turn)
            commands = torch.tensor([[0.5, -0.5], [-0.5, 0.5], [0.0, 0.0]])
            dv, dw = world.accelerations(world.u, a, a, *world.forces(commands))
            self.assertGreater(dv[0, 0].item(), 0)
            self.assertLess(dv[1, 0].item(), 0)
            self.assertTrue(torch.all(dv[:, 1] == 0))
            self.assertEqual(dv[2, 0].item(), 0)
            self.assertEqual(dw[2, 0].item(), 0)
            # Differential drive deflects the spring toward acceleration.
            # A suspended mass lags behind the accelerating attachment point.
            self.assertEqual(dw[0, 0].item() > 0, kind is Twin)
            self.assertEqual(dw[1, 0].item() < 0, kind is Twin)
            _, dw = world.accelerations(world.u, a + 0.3, a, world.gravity, a)
            self.assertTrue(torch.all(dw < 0))

    def test_swing_momentum_and_energy_balance(self):
        import torch

        from lab.continual.loop.mechanisms import LENGTH, LOAD, RADIUS, Swing

        world = Swing(7, 16, lag=False)
        world.window()
        # Use the independent velocities and energies of both particles.
        v, a, w = (x.double().requires_grad_() for x in (world.velocity, world.angle, world.spin))
        lift, torque = (x.double() for x in world.forces(world.commands[0]))
        dv, dw = world.accelerations(v, a, w, lift, torque)
        radial = torch.cat((a.sin(), -a.cos()), dim=1)
        tangent = torch.cat((a.cos(), a.sin()), dim=1)
        load_v = v + LENGTH * w * tangent
        load_dv = dv + LENGTH * (dw * tangent - w.square() * radial)
        force = torch.cat((torque * RADIUS, lift), dim=1) - world.drag * v
        gravity = torch.cat((torch.zeros_like(a), -world.gravity), dim=1)
        torch.testing.assert_close((1 - LOAD) * dv + LOAD * load_dv, force + gravity, rtol=0, atol=1e-12)
        kinetic = ((1 - LOAD) * v.square() + LOAD * load_v.square()).sum(dim=1, keepdim=True) / 2
        potential = -LOAD * world.gravity.double() * LENGTH * a.cos()
        grad = torch.autograd.grad((kinetic + potential).sum(), (v, a, w))
        # The omitted common height term contributes g * vertical velocity.
        rate = (grad[0] * dv).sum(1, True) + grad[1] * w + grad[2] * dw + world.gravity * v[:, 1:]
        work = (force * v).sum(1, True) - LOAD * LENGTH**2 * world.spin_drag.double() * w.square()
        torch.testing.assert_close(rate, work, rtol=0, atol=1e-12)

    def test_autograd_through_delayed_commands(self):
        import torch

        from lab.continual.loop.mechanisms import Swing, Twin

        for kind in (Twin, Swing):
            world = kind(5, 8, lag=True)
            world.window()
            world.lag[:, 0] = torch.arange(5)
            state = tuple(x.double() for x in world.start())
            command = torch.full((5, 2), 0.15, dtype=torch.float64, requires_grad=True)

            def speeds(u, world=world, state=state):
                one, _ = world.step(state, u, 0)
                two, _ = world.step(one, world.u, 1)
                return torch.stack((one[1][:, 0], two[1][:, 0]))

            velocity = speeds(command)
            grad = torch.stack([torch.autograd.grad(x.sum(), command, retain_graph=True)[0] for x in velocity])
            self.assertTrue((grad[0, -1] == 0).all())
            self.assertTrue((grad[1, -1].abs() > 0).all())
            for j in range(2):
                delta = torch.zeros_like(command)
                delta[:, j] = 1e-5
                diff = (speeds(command + delta) - speeds(command - delta)) / 2e-5
                torch.testing.assert_close(grad[:, :, j], diff, rtol=1e-7, atol=1e-9)

    def test_continuing_recovery_preserves_queue_and_calibration(self):
        import torch

        from lab.continual.loop.mechanisms import Swing, Twin

        for kind in (Twin, Swing):
            world = kind(12, 64, lag=True)
            calibration = world.calibration.clone()
            state = None
            launched = 0
            for _ in range(4):
                world.window()
                if state is None:
                    state = world.start()
                for t, u in enumerate(world.commands):
                    down = state[4][:, 0]
                    state, reward = world.step(state, u, t)
                    self.assertTrue(torch.equal(state[-1], u))
                    self.assertTrue(torch.all(reward[down > 0] == -1))
                    self.assertTrue(torch.all(reward.abs() <= 1))
                    self.assertTrue(torch.isfinite(world.observe(state)).all())
                    launch = down == 1
                    launched += int(launch.sum())
                    if launch.any():
                        self.assertTrue(all(torch.all(x[launch] == 0) for x in state[:5]))
                self.assertTrue(torch.equal(state[5], world.prev_goal))
                self.assertTrue(torch.equal(world.calibration, calibration))
            self.assertGreater(launched, 0)
