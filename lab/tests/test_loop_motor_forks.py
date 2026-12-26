"""CPU checks for anonymous four-command physics pretraining."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import motor_forks as forks
    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.effect_learning import forecast
    from lab.continual.loop.link_world import LinkWorld


def corners(m, a, b, i):
    return m + a + b + i, m + a - b - i, m - a + b - i, m - a - b + i


@skipUnless(find_spec("torch"), "Torch training only")
class MotorForks(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(201701)

    def test_two_distinct_singletons_with_shared_masks_and_an_independent_tape(self):
        for motors in (2, 3, 5):
            gen = torch.Generator().manual_seed(201)
            tape = torch.randn(4, 8, motors).repeat(1, 2, 1)
            rng = torch.get_rng_state()
            pairs = forks.draw_pairs(tape, gen, twins=True)
            after = gen.get_state()
            self.assertTrue(torch.equal(pairs[:, :8], pairs[:, 8:]))
            self.assertTrue(((0 <= pairs) & (pairs < motors)).all())
            self.assertTrue((pairs[..., 0] != pairs[..., 1]).all())
            for action, pair in zip(tape, pairs, strict=True):
                variants = forks.commands(action, gen, twins=True, groups=3, pair=pair)
                for command, flip in zip(variants, ((), (1,), (0,), (0, 1)), strict=True):
                    expected = action.clone()
                    for side in flip:
                        expected[torch.arange(16), pair[:, side]] *= -1
                    self.assertTrue(torch.equal(command, expected.repeat(3, 1)))
            self.assertTrue(torch.equal(after, gen.get_state()))
            gen.manual_seed(109)
            single = forks.commands(tape[0], gen, twins=True)
            packed = forks.commands(tape[0], gen.manual_seed(109), twins=True, groups=3)
            for x, y in zip(single, packed, strict=True):
                self.assertTrue(torch.equal(x[:8], x[8:]))
                self.assertTrue(torch.equal(y, x.repeat(3, 1)))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_layout_checks_and_no_host_reads(self):
        with self.assertRaises(ValueError):
            forks.commands(torch.ones(4, 1))
        with self.assertRaises(ValueError):
            forks.commands(torch.ones(3, 4), twins=True)
        with self.assertRaises(ValueError):
            forks.commands(torch.ones(4, 2), pair=torch.ones(3, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            forks.commands(torch.ones(4, 2), groups=0)
        # Meta tensors cannot supply a value to the host, even through a Python conditional.
        with torch.device("meta"):
            packet = forks.commands(torch.ones(6, 4), twins=True, groups=2)
            x, null = torch.ones(12, 4), torch.zeros(2, dtype=torch.bool)
            weights = torch.ones(2)
            values = forks.terms(packet, packet, x, mixed=weights, null=null, relative=weights, effect=weights)
            self.assertTrue(all(v.shape == (2,) for v in values))
            with self.assertRaises(ValueError):
                forks.terms(packet, packet, x, mixed=torch.ones(3), null=null)

    def test_corner_mse_and_original_pulse_diagonal_scales(self):
        g, batch = 3, 4
        x = torch.randn(g * batch, 7, dtype=torch.double, requires_grad=True)
        obs = torch.randn(4, *x.shape, dtype=x.dtype, requires_grad=True)
        pred = torch.randn_like(obs, requires_grad=True)
        null = torch.zeros(g, dtype=torch.bool)
        effect = torch.tensor([0.0, 0.5, 1.0], dtype=x.dtype)
        relative = torch.tensor([1.0, 0.0, 1.0], dtype=x.dtype)
        total, drift, motion, interaction = forks.terms(
            pred, obs, x, mixed=1, null=null, effect=effect, pulse_relative=relative
        )
        expected = (pred - 5 * (obs - x)).square().reshape(4, g, -1).mean((0, 2))
        torch.testing.assert_close(drift + motion + interaction, expected)
        torch.testing.assert_close(corners(*forks.contrasts(pred)), tuple(pred))
        specs = [
            pulse.Lesson(f"fit{j}", feedback=0, twin=0.5, effect=float(effect[j]), relative=float(relative[j]))
            for j in range(g)
        ]
        spec = pulse.LessonBatch(specs, batch, "cpu")
        zero = torch.zeros(len(x), 1, dtype=x.dtype)

        def regular(pair):
            forecasts = [(pred[j], zero, zero) for j in pair]
            labels = [(obs[j], zero) for j in pair]
            return spec.terms(forecasts, labels, x, zero)[0]

        reference = 0.5 * (regular((0, 3)) + regular((1, 2)))
        torch.testing.assert_close(total, reference, rtol=1e-12, atol=1e-12)
        total.sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(obs.grad)
        torch.testing.assert_close(pred.grad, torch.autograd.grad(reference.sum(), pred)[0])

    def test_bounded_relative_weights_and_exact_null_per_fit(self):
        # The four cases hit the upper cap, an interior weight, the lower cap and a zero response.
        u = torch.tensor([2.0, 0.1, 0.0, 0.0], dtype=torch.double).repeat_interleave(3)[:, None]
        i = torch.tensor([0.01, 0.05, 0.2, 0.0], dtype=u.dtype).repeat_interleave(3)[:, None]
        x, p = torch.zeros_like(i), torch.full_like(i, 0.3, requires_grad=True)
        obs = tuple(t / 5 for t in corners(x, u, u, i))
        pred = corners(x, x, x, p)
        mixed = x.new_tensor([0.5, 2, 1, 1])
        relative = x.new_tensor([1, 0.25, 1, 1])
        null = torch.tensor([True, True, False, False])
        total, _, _, loss = forks.terms(pred, obs, x, mixed=mixed, null=null, relative=relative, main=0)
        weight = mixed * x.new_tensor([16, 1.375, 1, 1])
        expected = (p.square() + i.square() - 2 * p * i * (~null).repeat_interleave(3)[:, None]).view(4, 3)
        torch.testing.assert_close(loss, expected.mean(1))
        torch.testing.assert_close(total, weight * expected.mean(1))
        gradient = torch.autograd.grad(total.sum(), p, create_graph=True)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad((weight * expected.mean(1)).sum(), p)[0])
        curvature = torch.autograd.grad(gradient.sum(), p)[0]
        torch.testing.assert_close(curvature.flatten(), (2 * weight / 3).repeat_interleave(3))
        additive = forks.terms(pred, obs, x, mixed=0, null=null, main=0.5)[0]
        torch.testing.assert_close(additive, u[::3, 0].square())
        torch.testing.assert_close(torch.autograd.grad(additive.sum(), p)[0], x)

    def test_only_the_supervised_fit_sees_the_sign_of_the_mixed_label(self):
        x = torch.randn(4, 5, dtype=torch.double).repeat(3, 1)
        m, a, b, i = torch.randn(4, 4, 5, dtype=x.dtype).repeat(1, 3, 1)
        pred = torch.randn(4, 4, 5, dtype=x.dtype).repeat(1, 3, 1).requires_grad_()
        null, mixed = torch.tensor([False, True, False]), x.new_tensor([2, 2, 0])

        def loss(label):
            targets = tuple(x + v / 5 for v in corners(m, a, b, label))
            return forks.terms(pred, targets, x, mixed=mixed, null=null, direct=0.7, main=0.4, effect=1)[0]

        gap = loss(i) - loss(-i)
        p = forks.contrasts(pred)[3]
        expected = -4 * mixed * (~null) * (p * i).view(3, -1).mean(1)
        torch.testing.assert_close(gap, expected, rtol=1e-12, atol=1e-12)
        actual = torch.autograd.grad(gap.sum(), pred)[0]
        torch.testing.assert_close(actual, torch.autograd.grad(expected.sum(), pred)[0], rtol=1e-12, atol=1e-12)

    def test_paired_minus_null_gradients_require_cross_motor_communication(self):
        for motors in (3, 5):
            self.check_network(motors)

    def check_network(self, motors):
        env = LinkWorld(6, 8, 10, motors, "cpu")
        world = env.start()
        action = forks.commands(env.commands[0], torch.Generator().manual_seed(201))
        targets = tuple(pulse.consequence(env, world, u, 0, 8)[0].double() for u in action)
        net = pulse.Packed([Loop(6, attention=2).double()])
        x, noise = env.observe(world).double(), env.noise[0].double()
        h = torch.randn_like(net.start(x, noise), requires_grad=True)
        r = x.new_zeros(len(x), 1)
        price = torch.full_like(r, 0.25)
        null = torch.tensor([True])
        params = (*net.parameters(), h)

        def compare(memory, mode):
            pred = tuple(forecast(net, memory, x, r, u.double(), noise, price, mode)[..., 1].mean(2) for u in action)
            paired = forks.terms(pred, targets, x, mixed=1, null=~null)[0]
            control = forks.terms(pred, targets, x, mixed=1, null=null)[0]
            return (paired - control).sum(), forks.contrasts(pred)[3]

        direction = torch.randn_like(h)
        for mode in ("single", "local", "joint"):
            gap, p = compare(h, mode)
            grad = torch.autograd.grad(gap, params)
            peak = max(float(d.abs().max()) for d in grad)
            mixed = float(p.detach().abs().max())
            with torch.no_grad():
                step = 1e-4
                plus, _ = compare(h + step * direction, mode)
                minus, _ = compare(h - step * direction, mode)
                numeric = (plus - minus) / (2 * step)
                analytic = (grad[-1] * direction).sum()
                torch.testing.assert_close(numeric, analytic, atol=1e-10, rtol=1e-5)
            if mode == "joint":
                self.assertGreater(mixed, 1e-10)
                self.assertGreater(peak, 1e-10)
                self.assertGreater(abs(float(analytic)), 1e-9)
            else:
                self.assertLess(mixed, 1e-14)
                self.assertLess(peak, 1e-14)
