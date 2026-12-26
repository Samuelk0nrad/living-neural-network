"""CPU probes of the launch distribution, physical response and paired training."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Torch training only")
class RotorPractice(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.rotor_lesson import RotorLesson

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2275000)
        self.world = RotorLesson

    def test_crossed_launch_and_propulsion_draws(self):
        import torch

        from lab.continual.loop.thrust_world import ThrustWorld

        args = (4096, 3, 38, 4, "cpu")
        with torch.random.fork_rng(devices=[]):
            stock = ThrustWorld(*args)
        env = self.world(*args)
        for key in ("noise", "commands", "lag", "goal", "position", "order", "motor_order", "flip", "gain"):
            self.assertTrue(torch.equal(getattr(stock, key), getattr(env, key)), key)
        p, v, q, rates, rest, goal, drive, pending = env.start()
        self.assertTrue((stock.start()[6] == 0.5).all())
        self.assertTrue((pending == 0).all())
        # Spool and motor identities remain private, even on a level launch.
        neutral = (p, v, q, rates, rest, goal, stock.start()[6], pending)
        self.assertTrue(torch.equal(env.observe(neutral), env.observe(env.start())))
        level = (q[:, 1:3] == 0).all(1)
        self.assertTrue(torch.equal(level, (v == 0).all(1) & (rates == 0).all(1)))
        self.assertTrue(torch.equal(q[~level], stock.q[~level]))
        torch.testing.assert_close(q.norm(dim=1), torch.ones(len(p)))
        matched = (env.tau == env.tau[:, :1]).all(1)
        self.assertTrue(torch.equal(matched, (env.wrench[:, 0] == env.wrench[:, 0, :1]).all(1)))
        self.assertTrue(torch.equal(env.tau[~matched], stock.tau[~matched]))
        cold = (drive == 0).all(1)
        half = (drive == 0.5).all(1)
        warm = ~(cold | half)
        self.assertTrue(((drive[warm] >= 0.1) & (drive[warm] <= 0.9)).all())
        self.assertLess(float(drive[warm].min()), 0.15)
        self.assertGreater(float(drive[warm].max()), 0.85)
        authority = env.wrench[:, 0].sum(1) / env.gravity[:, 0]
        self.assertTrue(((authority >= 1.4) & (authority <= 2.8)).all())
        for start in (cold, half, warm):
            self.assertAlmostEqual(float(start.float().mean()), 1 / 3, delta=0.03)
            for pose in (level, ~level):
                for motors in (matched, ~matched):
                    rows = start & pose & motors
                    self.assertAlmostEqual(float(rows.float().mean()), 1 / 12, delta=0.02)
                    self.assertTrue((authority[rows] < 1.7).any())
                    self.assertTrue((authority[rows] > 2.4).any())
                    self.assertTrue((env.tau[rows] < 0.025).any())
                    self.assertTrue((env.tau[rows] > 0.075).any())

    def test_every_ring_has_four_independent_controls_and_a_feasible_hover(self):
        import torch

        for motors in (4, 5, 6):
            env = self.world(256, 2, 12, motors, "cpu", fast=0.5)
            self.assertTrue((torch.linalg.matrix_rank(env.wrench) == 4).all())
            radial = env.wrench[:, 1:3].norm(dim=1) / env.wrench[:, 0]
            self.assertTrue((radial > 6.8).any())
            self.assertTrue((radial < 3.5).any())
            # Static force balance in the physical frame, solely for this check.
            trim = env.gravity / (motors * env.wrench[:, 0])
            self.assertTrue(((trim > 0) & (trim < 1)).all())
            force = (env.wrench * trim[:, None]).sum(2)
            torch.testing.assert_close(force, torch.cat((env.gravity, torch.zeros_like(env.rates)), 1))
            # Compare two open-loop pulses after even the longest queue clears.
            low = high = env.start()
            for t in range(2):
                low, _ = env.step(low, -env.flip, t)
                high, _ = env.step(high, env.flip, t)
            self.assertTrue((high[1][:, 2] > low[1][:, 2]).all())

    def test_replicated_trajectories_keep_the_same_draws_and_private_queues(self):
        import torch

        from lab.continual.loop.pulse import replicate

        source = self.world(16, 5, 21, 5, "cpu", fast=0.5)
        env = replicate(source, 3)
        rng = torch.get_rng_state()
        state = env.start()
        for x in (*state, env.tau, env.wrench, env.observe(state)):
            a, b, c = x.chunk(3)
            self.assertTrue(torch.equal(a, b) and torch.equal(b, c))
        for t, u in enumerate(env.commands):
            a, b, c = env.noise[t].chunk(3)
            self.assertTrue(torch.equal(a, b) and torch.equal(b, c))
            if t == 0:
                a, b, c = u.chunk(3)
                u = torch.cat((a, -b, c))
            state, reward = env.step(state, u, t)
            for x in (*state, reward, env.observe(state, t + 1)):
                a, _, c = x.chunk(3)
                self.assertTrue(torch.equal(a, c))
            if t == 1:  # Even a full first-packet delay has now elapsed.
                a, b, _ = state[6].chunk(3)
                self.assertTrue((a != b).any(1).all())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_short_pulse_derivatives_agree_with_finite_differences(self):
        import torch

        env = self.world(16, 4, 12, 4, "cpu")
        for key, value in vars(env).items():
            if torch.is_tensor(value) and value.is_floating_point():
                setattr(env, key, value.double())

        def result(first):
            state, _ = env.step(env.start(), first, 0)
            for t in range(1, env.steps):
                state, reward = env.step(state, env.commands[t], t)
            return torch.cat((env.observe(state, env.steps), reward), 1)

        u = (0.25 * env.commands[0]).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(result, (u,), fast_mode=True))
        gradient = torch.autograd.grad(result(u)[:, -1].sum(), u)[0]
        self.assertTrue(torch.isfinite(gradient).all() and (gradient.abs() > 0).all())

    def test_shared_pretraining_and_control_have_matched_finite_gradients(self):
        import torch

        from lab.continual.loop import pulse
        from lab.continual.loop.cell import Loop

        env = self.world(4, 8, 12, 4, "cpu")
        model = Loop(8, attention=True)
        net = pulse.Packed([model, model])
        spec = pulse.LessonBatch([pulse.Lesson(key, twin=0.5, effect=1) for key in ("a", "b")], 4, "cpu")
        for train in (pulse.pretrain, pulse.control):
            loss, scores = train(net, env, spec, steps=8)
            torch.testing.assert_close(scores[0], scores[1])
            for grad in torch.autograd.grad(loss, tuple(net.parameters())):
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
                torch.testing.assert_close(grad[0], grad[1])
