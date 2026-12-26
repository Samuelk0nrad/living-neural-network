"""CPU checks for fixed-target practice and the shared training path."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Torch training only")
class StationPractice(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.station_lesson import StationLesson

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(89023)
        self.world = StationLesson

    def test_launch_distribution_and_fixed_goal(self):
        import torch

        for sensors, motors in ((14, 4), (20, 5), (38, 6)):
            world = self.world(1024, 8, sensors, motors, "cpu")
            state = world.start()
            p, v, q, rates, _, goal, drive, pending = state
            distance = (goal - p).norm(dim=1)
            exact = (goal == p).all(1)
            still = (v == 0).all(1) & (rates == 0).all(1) & (q[:, 1:3] == 0).all(1)
            kicked = world.kick.norm(dim=1) > 0
            self.assertAlmostEqual(float(exact.float().mean()), 0.25, delta=0.05)
            self.assertAlmostEqual(float(still.float().mean()), 0.5, delta=0.07)
            self.assertAlmostEqual(float(kicked.float().mean()), 0.5, delta=0.07)
            for rows in (exact, (~exact) & (distance < 0.1), distance > 0.4):
                for calm in (kicked, ~kicked):
                    self.assertTrue((rows & calm & still).any() and (rows & calm & ~still).any())
            self.assertTrue((distance <= 0.500001).all() and (p.abs() < world.region).all())
            self.assertTrue((v.abs() <= 0.121).all() and (rates.abs() <= 0.151).all())
            self.assertTrue((q[:, 1:3].norm(dim=1) < 0.03).all())
            torch.testing.assert_close(q.norm(dim=1), torch.ones(len(q)))
            self.assertTrue(((drive > 0) & (drive < 1)).all() and (pending == 0).all())
            ratio = motors * drive * world.wrench[:, 0] / world.gravity
            self.assertTrue(((ratio - 1).abs() <= 0.040001).all())
            self.assertTrue((world.kick[:, 2] == 0).all() and (world.kick.norm(dim=1) <= 0.3).all())
            self.assertTrue(((world.kick_at >= 2) & (world.kick_at < 4)).all())
            for t in range(world.steps):
                state, _ = world.step(state, world.u, t)
                self.assertTrue(torch.equal(state[5], goal))

    def test_same_draws_and_anonymous_packets(self):
        import torch

        from lab.continual.loop.range_lesson import RangeLesson

        args = (32, 8, 38, 4, "cpu")
        with torch.random.fork_rng(devices=[]):
            reference = RangeLesson(*args)
            after = torch.get_rng_state()
        world = self.world(*args)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for key in ("goal", "wrench", "noise", "commands", "order", "motor_order", "flip", "gain", "tau"):
            self.assertTrue(torch.equal(getattr(world, key), getattr(reference, key)), key)
        state = world.start()
        x = world.observe(state)
        self.assertTrue(torch.equal(x, reference.observe(state)))
        self.assertTrue(torch.equal(x, world.observe((*state[:6], *reference.start()[6:]))))
        raw = (x / (world.sign * world.gain)).gather(1, world.order.argsort(1))
        self.assertTrue(torch.equal((raw[:, 9:12] == 0).all(1), (world.goal == world.position).all(1)))
        self.assertTrue(torch.equal(x, world.observe(state, t=7)))

    def test_impulse_only_at_scheduled_step_and_no_aliasing(self):
        import torch

        from lab.continual.loop import pulse
        from lab.continual.loop.range_lesson import RangeLesson

        source = self.world(16, 8, 14, 4, "cpu", fast=0.5)
        world = pulse.replicate(source, 3)
        state = world.start()
        rng = torch.get_rng_state()
        seen = torch.zeros_like(world.kick)
        for t, u in enumerate(world.commands):
            before = state[1].clone()
            a, b, c = u.chunk(3)
            u = torch.cat((a, -b, c))
            wait = 0.1 * world.elapsed
            actual, reward = world.step(state, u, t, wait=wait)
            self.assertTrue(torch.equal(before, state[1]))
            delta = torch.where(world.kick_at == t, world.kick, 0.0)
            seen += delta
            kicked = (state[0], before + delta, *state[2:])
            expected, score = RangeLesson.step(world, kicked, u, t, wait=wait)
            for value, reference in zip((*actual, reward), (*expected, score), strict=True):
                self.assertTrue(torch.equal(value, reference))
                a, _, c = value.chunk(3)
                self.assertTrue(torch.equal(a, c))
            state = actual
        self.assertTrue(torch.equal(seen, world.kick))
        self.assertFalse(torch.equal(*state[0].chunk(3)[:2]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_reward_gradient_through_disturbed_flight(self):
        import torch

        world = self.world(8, 6, 14, 4, "cpu")
        self.assertTrue((world.kick != 0).any())
        for name, value in vars(world).items():
            if torch.is_tensor(value) and value.is_floating_point():
                setattr(world, name, value.double())

        def result(first):
            state, _ = world.step(world.start(), first, 0)
            for t in range(1, world.steps):
                state, reward = world.step(state, world.commands[t], t)
            return reward

        u = (world.commands[0] * 0.25).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(result, (u,), fast_mode=True))
        gradient = torch.autograd.grad(result(u).sum(), u)[0]
        self.assertTrue(torch.isfinite(gradient).all() and (gradient.abs() > 0).all())

    def test_packed_training_matches_single_controller_gradients(self):
        import torch

        from lab.continual.loop import pulse
        from lab.continual.loop.cell import Loop

        env = self.world(4, 8, 38, 4, "cpu")
        models = [Loop(8, attention=True, change=40) for _ in range(2)]
        lessons = [pulse.Lesson(key, twin=0.5, effect=1) for key in ("a", "b")]

        def gradients(train, models, lessons):
            net = pulse.Packed(models)
            spec = pulse.LessonBatch(lessons, env.batch, "cpu")
            # pretrain also draws alternate pulses outside the simulator.
            with torch.random.fork_rng(devices=[]):
                loss, scores = train(net, env, spec, steps=8)
            gradients = torch.autograd.grad(loss, tuple(net.parameters()))
            return (scores, *gradients)

        for train in (pulse.pretrain, pulse.control):
            packed = gradients(train, models, lessons)
            for i in range(2):
                single = gradients(train, [models[i]], [lessons[i]])
                for full, one in zip(packed, single, strict=True):
                    self.assertTrue(torch.isfinite(full[i]).all() and full[i].abs().sum() > 0)
                    torch.testing.assert_close(full[i], one[0])

    def test_registration_and_paired_events(self):
        import torch

        from lab.continual.loop import local_study, pulse

        shape = local_study.FAMILIES["station"]
        self.assertEqual(shape, pulse.Shape("station", 38, 4))
        self.assertNotIn(shape, local_study.DEFAULT)
        with self.assertRaises(ValueError):
            pulse.Shape("station", 13, 4)
        for event in ("motor-steady", "sensor-steady"):
            cfg = local_study.Study(seed=1, batch=6, steps=8, event=event, goal_shapes=(shape,))
            world = local_study.training_world(cfg, shape, cfg.steps, "cpu")
            state = world.start()
            for t in range(cfg.steps):
                state, reward = world.step(state, world.commands[t], t)
                for value in (world.observe(state, t + 1), reward):
                    self.assertTrue(torch.equal(*value.chunk(2)))

    def test_mixed_factored_study_round_trip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch

        from lab.continual.loop import local_study, pulse

        room, station = (local_study.FAMILIES[key] for key in ("room", "station"))
        cfg = local_study.Study(
            seed=89023,
            batch=4,
            width=8,
            steps=8,
            pre=1,
            goals=2,
            shapes=(room,),
            goal_shapes=(room, station),
            lessons=(pulse.Lesson("single"), pulse.Lesson("late", late=0.5)),
            factored=True,
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mixed"
            trained = local_study.run(cfg, path, report=1)
            saved, actual = local_study.load(path, "control")
            self.assertEqual(cfg, actual)
            for first, second in zip(trained.parameters(), saved.parameters(), strict=True):
                self.assertTrue(torch.equal(first, second))
