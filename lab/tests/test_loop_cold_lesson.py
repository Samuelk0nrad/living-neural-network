"""Small CPU mechanics checks, on generated states only. No controller or fits."""

import math
import unittest
from importlib.util import find_spec

import numpy as np

from lab.worlds import quad

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop.cold_lesson import ColdLesson
    from lab.continual.loop.pulse import Shape, generate, replicate
    from lab.continual.loop.range_lesson import RangeLesson
    from lab.continual.loop.rotor_lesson import RotorLesson
    from lab.continual.loop.station_lesson import StationLesson
    from lab.continual.loop.thrust_world import ThrustWorld, _rotate


def open_reference(state):
    """Inject arbitrary generated states into just the public free-flight equations.

    Skip public initialization, seeds, courses, target sampling and changes.
    Returns one physical reference per row. Times are shorter than a dwell.
    """
    p, v, q, rates, _, goal, _, _ = state
    axes = torch.eye(3, dtype=q.dtype).expand(len(p), -1, -1)
    rot = _rotate(q[:, None], axes).transpose(1, 2)
    centre = quad.ROOM.mean(0)
    refs = []
    for pos, velocity, attitude, omega, target in zip(p, v, rot, rates, goal, strict=True):
        body = quad.Quad.__new__(quad.Quad)
        body.boxes, body.cylinders = np.empty((0, 2, 3)), np.empty((0, 5))
        body.pos, body.target = pos.double().numpy() + centre, target.double().numpy() + centre
        body.vel, body.rot, body.omega = [z.double().numpy().copy() for z in (velocity, attitude, omega)]
        body.thrust, body.health, body.gust = np.zeros(4), np.ones(4), np.zeros(3)
        body.gust_left = body.down = body.crashes = 0
        body.time = body.near = body.airborne_at = body.longest = 0.0
        body.target_at = math.inf
        refs.append(body)
    return refs


def public_packet(refs, env):
    names = ("level", "flow", "gyro", "beacon", "lidar", "updown")
    values = np.stack([np.concatenate([s[n] for n in names]) for s in (b.sense() for b in refs)])
    return torch.as_tensor(values).gather(1, env.order) * env.sign


def screen(batch=32, steps=10, *, cold=False):
    """Paired open-loop trajectories on freshly generated practice states."""
    torch.random.default_generator.manual_seed(931771)
    args = batch, steps, 38, 4, "cpu"
    nominal = ColdLesson(*args, spread=0)
    candidates = [
        ThrustWorld(*args),
        RotorLesson(*args),
        RangeLesson(*args),
        StationLesson(*args),
        ColdLesson(*args),
        nominal,
    ]
    labels = ["thrust", "rotor", "ranges", "station", "cold5", "nominal"]
    common = nominal.start()
    refs = open_reference(common)
    initial = public_packet(refs, nominal)
    states, errors = [], {}
    for label, env in zip(labels, candidates, strict=True):
        # Give all candidates the same pose, target, external queue, signs,
        # permutations and commands. This favours older image calibration.
        env.flip, env.motor_order = nominal.flip, nominal.motor_order
        physical_gain = torch.empty_like(env.gain).scatter(1, env.order, env.gain)
        env.gain = physical_gain.gather(1, nominal.order)
        env.order, env.sign = nominal.order, nominal.sign
        env.switch.fill_(-1)
        if isinstance(env, StationLesson):
            env.kick.zero_()
        env.lag = nominal.lag
        state = common if cold else (*common[:6], *env.start()[6:])
        states.append(state)
        errors[label] = {"initial": [env.observe(state) - initial]}

    previous = nominal.u
    for t, u in enumerate(nominal.commands):
        active = torch.where(nominal.lag > 0, previous, u)
        physical = (active * nominal.flip).gather(1, nominal.motor_order).numpy()
        scores = []
        for body, command in zip(refs, physical, strict=True):
            scores.append(sum(body.step({"rotors": command}) for _ in range(2)) / 2)
            assert not body.down
        previous = u
        target_packet = public_packet(refs, nominal)
        target_p = torch.as_tensor(np.stack([body.pos for body in refs]) - quad.ROOM.mean(0))
        target_v = torch.as_tensor(np.stack([body.vel for body in refs]))
        target_rates = torch.as_tensor(np.stack([body.omega for body in refs]))
        target_drive = torch.as_tensor(np.stack([body.thrust for body in refs]) / quad.F_MAX)
        target_score = torch.tensor(scores, dtype=torch.float64)[:, None]
        for i, (label, env) in enumerate(zip(labels, candidates, strict=True)):
            state, reward = env.step(states[i], u, t)
            states[i] = state
            for key, delta in (
                ("position", state[0] - target_p),
                ("velocity", state[1] - target_v),
                ("rate", state[3] - target_rates),
                ("rotor", state[6] - target_drive),
                ("packet", env.observe(state, t + 1) - target_packet),
                ("reward", reward - target_score),
            ):
                errors[label].setdefault(key, []).append(delta)
    return {
        name: {k: torch.stack(v).square().mean().sqrt().item() for k, v in data.items()}
        for name, data in errors.items()
    }


@unittest.skipUnless(TORCH, "Training checks require torch")
class Mechanics(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(171031)

    def test_anonymous_cold_packets_and_replication(self):
        env = ColdLesson(20, 3, 38, 4, "cpu")
        start = env.start()
        self.assertTrue((env.periods == 0.5).all())
        self.assertTrue((start[6] == 0).all() and (start[7] == 0).all())
        self.assertTrue((env.sign[(env.order >= 12) & (env.order < 36)] == 1).all())
        self.assertTrue((env.sign[env.order < 12] < 0).any())
        self.assertGreater(torch.unique(env.order, dim=0).shape[0], 1)
        self.assertGreater(torch.unique(env.flip, dim=0).shape[0], 1)
        self.assertGreater(torch.unique(env.motor_order, dim=0).shape[0], 1)
        self.assertLess(float((start[5] - start[0]).norm(dim=1).max()), 0.501)
        hidden = (*start[:4], start[4] + 1, start[5], start[6] + 0.5, start[7] - 1)
        torch.testing.assert_close(env.observe(start), env.observe(hidden, clean=True))
        packed = replicate(env, 2)
        rng = torch.get_rng_state()
        state, r = packed.step(packed.start(), packed.commands[0], 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for value in (*state, r, packed.observe(state)):
            torch.testing.assert_close(*value.chunk(2))
        torch.testing.assert_close(state[5], packed.goal)
        self.assertEqual(packed.observe(state).shape, (40, 38))

    def test_native_neutral_response(self):
        # A zero electrical command requests half thrust. Compare changes
        # in world-frame vertical velocity on unmodified generated bodies.
        n = 1024
        for cls in (ThrustWorld, RotorLesson, RangeLesson, StationLesson, ColdLesson):
            env = cls(n, 1, 38, 4, "cpu")
            state = env.start()
            after, _ = env.step(state, env.u, 0)
            cold = (state[6] == 0).all(1).float().mean()
            dv = (after[1] - state[1])[:, 2]
            if cls is ColdLesson:
                self.assertEqual(cold, 1)
                self.assertTrue((dv < 0).all())
        body = open_reference(tuple(x[:1] for x in state))[0]
        body.rot, body.vel, body.omega = np.eye(3), np.zeros(3), np.zeros(3)
        for _ in range(2):
            body.step({"rotors": np.zeros(4)})
        self.assertAlmostEqual(dv.mean().item(), body.vel[2], delta=0.005)

    def test_recipe_survives_contact_and_backpropagates(self):
        for source in ("station", "cold", "cold_clutter"):
            env = generate(Shape(source, 38, 4), 8, 96, "cpu")
            state = env.start()
            commands = env.commands.requires_grad_()
            losses, inactive = [], []
            for t, u in enumerate(commands):
                state, reward = env.step(state, u, t)
                inactive.append(~env.packet_active(state))
                losses.append(reward.mean() + 0.01 * env.observe(state, t + 1).mean())
            self.assertTrue(torch.stack(inactive).any())
            gradient = torch.autograd.grad(torch.stack(losses).mean(), commands)[0]
            self.assertTrue(torch.isfinite(gradient).all() and (gradient != 0).any())

    def test_wait_and_cold_neutral_descent(self):
        env = ColdLesson(4, 3, 38, 4, "cpu", spread=0, delay_probability=0)
        env.velocity.zero_()
        env.rates.zero_()
        env.q = env.level
        state = env.start()
        command = env.commands[0].requires_grad_()
        cold, reward = env.step(state, command, 0, wait=0.5 * env.elapsed)
        self.assertTrue((cold[1][:, 2] < -0.24).all())
        expected = 0.5 * (1 - math.exp(-0.04 / 0.06))
        torch.testing.assert_close(cold[6], torch.full_like(cold[6], expected))
        first = torch.autograd.grad(reward.sum() + cold[6].sum(), command, retain_graph=True)[0]
        self.assertTrue((first == 0).all())
        next_state, _ = env.step(cold, env.u, 1, wait=0.5 * env.elapsed)
        second = torch.autograd.grad(next_state[6].sum(), command)[0]
        torch.testing.assert_close(second, expected * env.flip)

    def test_synthetic_occlusion_and_contact(self):
        env = ColdLesson(32, 3, 38, 4, "cpu", spread=0, clutter=True)
        state = env.start()
        refs = open_reference(state)
        clear = public_packet(refs, env)
        boxes = torch.stack((env.blocks - env.half, env.blocks + env.half), 2)
        for body, blocks in zip(refs, boxes.double().numpy(), strict=True):
            body.boxes = blocks + quad.ROOM.mean(0)
        expected = public_packet(refs, env)
        actual = env.observe(state)

        def rms(diff):
            return float(diff.square().mean().sqrt())

        self.assertGreater(rms(clear - expected), 0.01)
        torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
        collision, reward = env.step((env.blocks[:, 0], *state[1:]), env.u, 0)
        self.assertTrue((collision[4] > 0).all() and (reward == -1).all())

    def test_smooth_derivatives(self):
        original = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original)
        torch.set_default_dtype(torch.float64)
        env = ColdLesson(3, 6, 38, 4, "cpu", clutter=True)
        direction = torch.randn_like(env.commands)
        weights = torch.randn_like(env.sign)

        def outcomes(commands):
            state = env.start()
            for t, u in enumerate(commands):
                state, reward = env.step(state, u, t)
            return torch.stack((reward.sum(), (weights * env.observe(state)).sum()))

        u = env.commands.detach().requires_grad_()
        grad = [torch.autograd.grad(v, u, retain_graph=True)[0] for v in outcomes(u).unbind(0)]
        analytic = torch.stack([(g * direction).sum() for g in grad])
        step = 1e-5
        finite = (outcomes(u + step * direction) - outcomes(u - step * direction)) / (2 * step)
        self.assertTrue((analytic.abs() > 1e-5).all())
        torch.testing.assert_close(analytic, finite, atol=1e-8, rtol=2e-6)

    def test_downtime_and_cold_relaunch_on_either_tick(self):
        env = ColdLesson(2, 27, 38, 4, "cpu", spread=0, delay_probability=0)
        env.velocity.zero_()
        env.velocity[:, 2] = -1
        env.position[:, 2] = -1.8 + torch.tensor([0.01, 0.03])
        state = env.start()
        # The release height is a simulator parameter, separate from the injected pose.
        state = (state[0].clone(), *state[1:])
        env.position[:, 2] = -0.43
        state, r = env.step(state, env.u, 0)
        torch.testing.assert_close(state[4].flatten(), torch.tensor([24.5, 25.0]))
        self.assertEqual(r[0].item(), -1)
        for t in range(1, 26):
            state, _ = env.step(state, env.u, t)
        self.assertTrue(env.packet_active(state).all())
        torch.testing.assert_close(state[6][0], torch.full_like(state[6][0], 0.5 * (1 - math.exp(-0.02 / 0.06))))
        torch.testing.assert_close(state[6][1], torch.zeros_like(state[6][1]))
        torch.testing.assert_close(state[5], env.goal)

    def test_against_public_equations(self):
        for cold in (False, True):
            results = screen(cold=cold)
            control = results["nominal"]
            self.assertLess(control["rotor"], 1e-6)
            self.assertLess(control["initial"], 1e-6)
            for name in ("packet", "reward", "velocity", "rate", "position"):
                self.assertLess(control[name], 0.002)
            for name in ("packet", "reward", "rotor", "velocity", "rate", "position"):
                self.assertLess(
                    results["cold5"][name], min(results[key][name] for key in ("thrust", "rotor", "ranges", "station"))
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
