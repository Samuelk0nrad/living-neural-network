"""CPU checks for physical range practice, independent of any trained model."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("torch"), "Torch training only")
class RangeSensors(TestCase):
    def test_native_open_room_including_tilt_and_contact(self):
        import torch

        from lab.continual.loop.range_sensors import body_rays, box_ranges
        from lab.worlds.quad import RADIUS, RANGE, RAYS, ROOM, Quad, _rotation

        quad = Quad(course="open")
        centre = ROOM.mean(0)
        region = torch.from_numpy(ROOM[1] - centre - RADIUS)
        poses = [
            ([0.0, 0.0, 1.5], [0.0, 0.0, 0.0]),
            ([4.8, -3.4, 0.2], [0.0, 0.0, np.pi / 2]),
            ([-4.7, 1.2, 3.75], [-0.46, 1.11, 0.2]),
            ([1.2, -2.7, 2.2], [1.73, 0.5, -2.71]),
        ]
        for pos, turn in poses:
            quad.pos = np.array(pos)
            quad.rot = _rotation(np.array(turn))
            packet = quad.sense()
            expected = np.concatenate((packet["lidar"], packet["updown"]))
            angle = np.linalg.norm(turn)
            q = np.r_[np.cos(angle / 2), np.array(turn) * (np.sin(angle / 2) / angle if angle else 0)]
            p = torch.from_numpy(quad.pos - centre)
            rays = body_rays(p)
            np.testing.assert_allclose(rays.numpy(), RAYS, atol=1e-14)
            actual = box_ranges(p, torch.from_numpy(q), region, rays, radius=RADIUS, reach=RANGE)
            np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=1e-13)

    def test_axes_at_wall_parallel_tangent_and_finite_backward(self):
        import torch

        from lab.continual.loop.range_sensors import box_ranges

        region = torch.tensor([2.5, 1.5, 2.0])
        p = torch.tensor([[2.1, 0.0, 0.0], [2.4, 0.0, 0.0], [2.5, 0.0, 0.0]], requires_grad=True)
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], requires_grad=True)
        rays = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [1e-30, 1.0, 0]], requires_grad=True)
        values = box_ranges(p, q, region, rays)
        torch.testing.assert_close(values[:, 0], torch.tensor([0.9, 0.975, 1.0]))
        self.assertTrue((values[:, 1] == 0).all())
        self.assertTrue((values[:, 2:] == 0.625).all())
        values.sum().backward()
        for x in (p, q, rays):
            self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(p.grad[:2, 0], torch.tensor([0.25, 0.25]))

    def test_gradients_and_extra_axes_match_scalar_poses(self):
        import torch

        from lab.continual.loop.range_sensors import body_rays, box_ranges

        p = torch.tensor([[0.7, -0.3, 0.1], [1.4, 0.8, -0.6]], dtype=torch.double, requires_grad=True)
        region = p.new_tensor([[1.8, 2.7, 1.3], [3.2, 2.1, 1.7]])
        q = p.new_tensor([[[1, 0.13, -0.4, 0.1]], [[0.18, 0.2, -0.4, 0.5]]], requires_grad=True)
        rays = body_rays(p, 14)

        def sense(pos, orientation):
            return box_ranges(pos, torch.nn.functional.normalize(orientation, dim=-1), region, rays)

        result = sense(p, q)
        self.assertEqual(result.shape, (2, 2, 14))
        for i, rot in enumerate(q[:, 0]):
            for j, pos in enumerate(p):
                expected = box_ranges(pos, rot / rot.norm(), region[j], rays[j])
                torch.testing.assert_close(result[i, j], expected)
        self.assertTrue(torch.autograd.gradcheck(sense, (p, q), fast_mode=True))
        result.sum().backward()
        for x in (p, q):
            self.assertGreater(float(x.grad.norm()), 0)

    def test_all_sensor_counts_and_traced_command_to_contact(self):
        import torch

        from lab.continual.loop import pulse
        from lab.continual.loop.range_sensors import body_rays, box_ranges
        from lab.continual.loop.thrust_world import ThrustWorld

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7601)
            env = ThrustWorld(3, 2, 38, 4, "cpu")
        for count in range(1, 27):
            rays = body_rays(env.position, count)
            torch.testing.assert_close(rays.norm(dim=-1), torch.ones(3, count))
        env.rays = rays
        env.lag.zero_()
        env.position[0, 0] = env.region[0, 0] - 0.001
        env.velocity[0, 0] = 2
        env = pulse.replicate(env, 2)

        def advance_and_sense(u):
            state, _ = env.step(env.start(), u, 0)
            return box_ranges(state[0], state[2], env.region, env.rays)

        trace = torch.compile(advance_and_sense, backend="eager", fullgraph=True)
        u = env.commands[0].detach().clone().requires_grad_()
        actual = trace(u)
        torch.testing.assert_close(actual, advance_and_sense(u))
        torch.testing.assert_close(actual[:3], actual[3:])
        grad = torch.autograd.grad(actual.sum(), u)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad[0] == 0).all())
        self.assertGreater(float(grad[1:].norm()), 0)
