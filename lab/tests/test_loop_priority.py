"""An ordinary reward objective and its matched emphasis controls."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class PrivateWeightTests(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2491000)

    def test_equal_totals_and_exact_life_alignment(self):
        source = SimpleNamespace(lag=torch.tensor([[0.0], [0.04], [0.0], [0.04]]))
        values = torch.tensor([[[1.0, 0.0, 1.0, 0.0]], [[1.0, 1.0, 1.0, 0.0]]]).expand(-1, 5, -1).requires_grad_()
        kinds = ("", "delay", "shifted_delay", "difficulty", "shifted_difficulty")
        w = pulse._priorities(source, values, kinds)
        self.assertFalse(w.requires_grad)
        torch.testing.assert_close(w.mean(1), torch.ones(5))
        torch.testing.assert_close(w[0], torch.ones(4))
        torch.testing.assert_close(w[1], torch.tensor([0.5, 1.5, 0.5, 1.5]))
        torch.testing.assert_close(w[2], w[1].roll(1))
        torch.testing.assert_close(w[3], torch.tensor([1.0, 2.0, 1.0, 3.0]) * 4 / 7)
        torch.testing.assert_close(w[4], w[3].roll(1))
        with self.assertRaises(ValueError):
            pulse.Lesson("typo", priority="urgent")

    def test_unavailable_or_constant_delay(self):
        values = torch.ones(8, 3, 4)
        for source in (
            SimpleNamespace(),
            SimpleNamespace(delay=torch.ones(4, 3)),
            SimpleNamespace(lag=torch.zeros(4, 1)),
        ):
            w = pulse._priorities(source, values, ("delay", "shifted_delay", "difficulty"))
            torch.testing.assert_close(w, torch.ones(3, 4))
        delay = torch.tensor([[0.2, 0.0], [0.0, 0.0], [0.2, 0.2], [0.0, 0.2]])
        w = pulse._priorities(SimpleNamespace(delay=delay), values, ("delay", "shifted_delay", "difficulty"))
        torch.testing.assert_close(w[0], torch.tensor([1.0, 0.5, 1.5, 1.0]))

    def test_equivalent_to_weighting_single_life_gradients_after_clipping(self):
        # Repeated copies of one life produce the same per-policy gradient as
        # that single life. This checks both gradient caps, not just the loss value.
        for shape in (pulse.Shape("flight", 8, 2), pulse.Shape("arm", 9, 3), pulse.Shape("cold", 12, 4)):
            with self.subTest(shape=shape):
                model = Loop(8, attention=1, change=40)
                env = pulse.generate(shape, 4, 8, "cpu")

                def run(s, kind, model=model):
                    net = pulse.Packed([model])
                    spec = pulse.LessonBatch([pulse.Lesson("p", priority=kind)], 4, "cpu")
                    loss, log = pulse.control(net, s, spec, steps=8, bound=0.005)
                    loss.backward()
                    return torch.cat([x.grad.flatten() for x in net.parameters()]), log[0, 0]

                pieces = [run(pulse.replicate(env, 1, lives=[i] * 4), "") for i in range(4)]
                grads = torch.stack([r[0] for r in pieces])
                scores = torch.stack([r[1] for r in pieces])
                for kind in ("", "delay", "difficulty", "shifted_delay"):
                    got, mean = run(env, kind)
                    w = pulse._priorities(env, scores.reshape(1, 1, 4), (kind,))[0]
                    torch.testing.assert_close(got, (w[:, None] * grads).mean(0), rtol=2e-4, atol=2e-7)
                    torch.testing.assert_close(mean, scores.mean(), rtol=1e-5, atol=1e-6)

    def test_unweighted_row_preserves_updates_and_rng_in_a_mixed_panel(self):
        env = pulse.generate(pulse.Shape("cold", 12, 4), 8, 12, "cpu")
        base = Loop(8, attention=1, change=40)
        initial = torch.random.get_rng_state()

        def run(other):
            net = pulse.Packed([base, base])
            spec = pulse.LessonBatch([pulse.Lesson("plain"), pulse.Lesson("test", priority=other)], 8, "cpu")
            loss, log = pulse.control(net, env, spec, steps=12, bound=0.2)
            loss.backward()
            return [x.grad for x in net.parameters()], log

        ref, original = run("")
        for other in ("delay", "difficulty", "shifted_difficulty"):
            grads, logged = run(other)
            self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
            torch.testing.assert_close(logged, original, atol=0, rtol=0)
            for x, y in zip(grads, ref, strict=True):
                torch.testing.assert_close(x[0], y[0], atol=0, rtol=0)
