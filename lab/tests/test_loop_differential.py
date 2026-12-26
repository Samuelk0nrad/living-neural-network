"""A per-life command gradient intervention in goal practice only."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class Differential(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5011600)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.parent = Loop(8, attention=True, change=40)

    def test_per_life_split_precedes_bound_and_commutes_with_reordering(self):
        source = pulse.generate(pulse.Shape("base", 6, 4), 2, 1, "cpu")
        lessons = [pulse.Lesson(f"l{i}", differential=i) for i in (0, 1, 3)]
        net = pulse.Packed([self.parent] * 3)
        spec = pulse.LessonBatch(lessons, 2, "cpu")

        def adjoint(upstream, bound):
            commands = []
            motor = net.motor

            def traced(out):
                u = motor(out)
                commands.append(u)
                return u

            with patch.object(net, "motor", traced):
                pulse.control(net, source, spec, steps=1, bound=bound)
            command = commands[0]
            return torch.autograd.grad((command * upstream).sum(), command)[0]

        raw = torch.tensor(
            [[2, 2, 2, 2], [1, -1, 2, -2], [0, 1, 2, 5], [-3, -2, -2, -1], [1, 1, 1, 1], [-1, 0, 0, 1]],
            dtype=torch.float32,
        )
        expected = torch.tensor(
            [[2, 2, 2, 2], [1, -1, 2, -2], [-3, -1, 1, 7], [-3, -1, -1, 1], [0.25] * 4, [-4, 0, 0, 4]]
        )
        self.assertTrue(torch.equal(adjoint(raw, 0), expected))
        order = torch.tensor([2, 0, 3, 1])
        self.assertTrue(torch.equal(adjoint(raw[:, order], 0), expected[:, order]))
        self.assertTrue(torch.equal(adjoint(raw, 3), expected.clamp(-1.5, 1.5)))

    def test_same_forward_exact_zero_lane_and_no_effect_on_single_motor_or_pretraining(self):
        def run(source, strength, physics):
            net = pulse.Packed([self.parent] * 2)
            lessons = (pulse.Lesson("zero"), pulse.Lesson("active", differential=strength))
            spec = pulse.LessonBatch(lessons, 4, "cpu")
            calls = []

            def capture(_, args, out):
                calls.append(torch.cat([v.detach().flatten() for v in (*args, *out)]))

            with torch.random.fork_rng(devices=[]), net.register_forward_hook(capture):
                fn = pulse.pretrain if physics else pulse.control
                loss, rows = fn(net, source, spec, steps=8)
                loss.backward()
                grads = torch.cat([p.grad.flatten(1) for p in net.parameters()], 1)
                return (loss.detach(), rows, torch.cat(calls), torch.get_rng_state()), grads

        for motors, physics in ((4, False), (1, False), (3, True)):
            source = pulse.generate(pulse.Shape("base", 6, motors), 4, 8, "cpu")
            baseline, old = run(source, 0, physics)
            forward, new = run(source, 1, physics)
            torch.testing.assert_close(forward, baseline, atol=0, rtol=0)
            self.assertTrue(torch.equal(old[0], new[0]))
            self.assertEqual(torch.equal(old[1], new[1]), motors == 1 or physics)
            self.assertTrue(new.isfinite().all())

    def test_invalid_strengths(self):
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", differential=value)
