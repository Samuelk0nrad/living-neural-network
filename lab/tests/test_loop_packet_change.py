"""Packet variation as an optional objective in public goal practice."""

from importlib.util import find_spec
from itertools import pairwise
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class PacketChange(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2288001)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.parent = Loop(8, attention=True)

    def practice(self, source, *lessons, steps=6):
        net = pulse.Packed([self.parent] * len(lessons))
        spec = pulse.LessonBatch(lessons, len(source.u), "cpu")
        trajectory = []

        def capture(_, inputs, outputs):
            trajectory.append(torch.cat([v.flatten() for v in (*inputs, *outputs)]).detach())

        net.register_forward_hook(capture)
        loss, stats = pulse.control(net, source, spec, steps=steps)
        grad = torch.autograd.grad(loss, tuple(net.parameters()))
        return loss.detach(), stats, torch.stack(trajectory), torch.cat([p.flatten(1) for p in grad], 1)

    def test_exact_zero_and_no_live_rule_in_a_mixed_pack(self):
        source = pulse.generate(pulse.Shape("thrust", 16, 5), 3, 6, "cpu")
        a, b = pulse.Lesson("default"), pulse.Lesson("zero", packet=0)
        c = pulse.Lesson("change", packet=2.457934)
        with patch.object(pulse, "_packet_change", side_effect=AssertionError):
            base = self.practice(source, a, a)
            zero = self.practice(source, a, b)
        for actual, expected in zip(zero, base, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        loss, stats, trajectory, grad = self.practice(source, a, c)
        self.assertGreater(loss.item(), base[0].item())
        self.assertTrue(torch.equal(stats, base[1]))
        self.assertTrue(torch.equal(trajectory, base[2]))  # Every recurrent input, state and readout.
        self.assertTrue(torch.equal(grad[0], base[3][0]))
        self.assertFalse(torch.equal(grad[1], base[3][1]))
        self.assertTrue(grad.isfinite().all())

    def test_exact_p070_objective_on_continuous_practice(self):
        for shape in (("base", 6, 2), ("hidden", 7, 3), ("arm", 8, 4), ("mechanism", 8, 3), ("thrust", 16, 5)):
            with self.subTest(family=shape[0]):
                source = pulse.generate(pulse.Shape(*shape), 3, 6, "cpu")
                if hasattr(source, "region"):
                    source.region.fill_(100)
                observations = []
                observe = type(source).observe

                def capture(env, *args, observe=observe, observations=observations, **kwargs):
                    x = observe(env, *args, **kwargs)
                    observations.append(x.detach())
                    return x

                with patch.object(type(source), "observe", capture):
                    loss, stats, _, grad = self.practice(source, pulse.Lesson("mixed", packet=2.457934))
                self.assertEqual(len(observations), 7)
                squared = [(b - a).square().sum(1) for a, b in pairwise(observations)]
                expected = -stats[0, 0] + 2.457934 * torch.stack(squared).mean()
                torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)
                self.assertTrue(grad.isfinite().all())

    def test_anonymous_sum_and_group_local_valid_transition_mean(self):
        # Three groups with two lives each, including one group with no valid transitions.
        x = torch.tensor([[0, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6], [3, 5, 7, 9, 11, 13]], dtype=torch.float64)
        packets = torch.stack((x, -2 * x), -1).requires_grad_()
        active = torch.tensor([[1, 1, 1, 1, 0, 1], [1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 1, 1]], dtype=torch.bool)
        cost = pulse._packet_change(list(packets), list(active), 3)
        expected = x.new_tensor([5, 5 * (9 + 16 + 16) / 3, 0])
        torch.testing.assert_close(cost, expected)
        torch.testing.assert_close(pulse._packet_change(list(-packets.flip(-1)), list(active), 3), expected)
        grad = torch.autograd.grad(cost.sum(), packets)[0]
        self.assertTrue(torch.equal(grad[:, 0], x.new_tensor([[-2, 4], [2, -4], [0, 0]])))
        self.assertEqual(grad[:, [1, 4, 5]].abs().sum().item(), 0)
        self.assertEqual(grad[2, 3].abs().sum().item(), 0)
        plain = pulse._packet_change(list(packets), [], 3)
        torch.testing.assert_close(plain, 5 * x.diff(dim=0).reshape(2, 3, 2).square().mean((0, 2)))

    def test_contact_downtime_and_relaunch_have_no_cost_or_gradient(self):
        for shape in (("flight", 8, 2), ("thrust", 16, 5), ("rotor", 12, 4), ("ranges", 14, 4)):
            with self.subTest(family=shape[0]):
                source = pulse.generate(pulse.Shape(*shape), 3, 6, "cpu")
                source.region.fill_(1e-8)
                source.rest.fill_(2)
                world = source.start()
                sequence = [source.packet_active(world)]
                for t in range(6):
                    world, _ = source.step(world, source.u, t)
                    sequence.append(source.packet_active(world))
                expected = torch.tensor([True, False, False, True, False, False, True])
                self.assertTrue(torch.equal(torch.stack(sequence), expected[:, None].expand(-1, 3)))
                reference = self.practice(source, pulse.Lesson("base"))
                changed = self.practice(source, pulse.Lesson("change", packet=1))
                for actual, expected in zip(changed, reference, strict=True):
                    self.assertTrue(torch.equal(actual, expected))

    def test_gradient_through_closed_loop_matches_finite_difference(self):
        source = pulse.generate(pulse.Shape("thrust", 12, 4), 3, 6, "cpu")
        source.region.fill_(100)
        source.lag.zero_()
        source.switch.fill_(-1)
        for key, value in vars(source).items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                setattr(source, key, value.double())
        net = pulse.Packed([self.parent]).double()

        def objective(weight):
            spec = pulse.LessonBatch([pulse.Lesson("training", packet=weight)], 3, "cpu")
            return pulse.control(net, source, spec, steps=6, bound=0)[0]

        def extra():
            return objective(1) - objective(0)

        analytic = torch.autograd.grad(extra(), net.read_bias)[0][0, 0].item()
        with torch.no_grad():
            eps = 1e-5
            old = net.read_bias[0, 0].item()
            net.read_bias[0, 0] = old + eps
            plus = extra().item()
            net.read_bias[0, 0] = old - eps
            minus = extra().item()
        numeric = (plus - minus) / (2 * eps)
        self.assertGreater(abs(analytic), 1e-7)
        self.assertAlmostEqual(analytic, numeric, delta=abs(numeric) * 1e-5 + 1e-10)

    def test_open_loop_unchanged_and_weights_validated(self):
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                pulse.Lesson("invalid", packet=invalid)
        source = pulse.generate(pulse.Shape("base", 6, 2), 3, 6, "cpu")
        net = pulse.Packed([self.parent, self.parent])
        spec = pulse.LessonBatch([pulse.Lesson("default"), pulse.Lesson("change", packet=1)], 3, "cpu")
        loss, stats = pulse.pretrain(net, source, spec, steps=6, stride=2)
        self.assertTrue(torch.equal(stats[0], stats[1]))
        for grad in torch.autograd.grad(loss, tuple(net.parameters())):
            self.assertTrue(torch.equal(grad[0], grad[1]))
