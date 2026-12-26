"""The optional training projection must differentiate the same four tensors."""

from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study, pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.factor_training import Factored


@skipUnless(find_spec("torch"), "Torch training only")
class FactorTraining(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.double)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2273000)

    @staticmethod
    def packet():
        h = torch.randn(6, 5, 3, 7)
        values = [h, *(torch.randn(6, n) for n in (5, 5, 1, 1, 3, 3, 1, 1))]
        values[-2][::2] = 0
        return [v.requires_grad_() for v in values]

    def test_backward_retains_less_storage(self):
        cells = [Loop(7, attention=True) for _ in range(2)]
        packet = self.packet()

        def retained(net):
            # Count a tensor and all its views only once, excluding model storage.
            params = {p.untyped_storage().data_ptr() for p in net.parameters()}
            saved = {}

            def pack(v):
                storage = v.untyped_storage()
                if storage.data_ptr() not in params:
                    saved[storage.data_ptr()] = storage.nbytes()
                return v.detach()

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
                net(*packet)
            return sum(saved.values())

        self.assertLess(retained(Factored(cells)), retained(pulse.Packed(cells)))

    def test_packet_and_all_derivatives_before_and_after_optimization(self):
        packet = self.packet()
        for attention in (False, True):
            cells = [
                Loop(7, attention=attention, change=40 if attention else 0, time_feature=attention) for _ in range(2)
            ]
            net, ref = Factored(cells), pulse.Packed(cells)
            self.assertEqual(list(net.state_dict()), ["mix_weight", "mix_bias", "read_weight", "read_bias"])
            opt = torch.optim.SGD(net.parameters(), lr=0.01)
            for _ in range(2):
                ref.load_state_dict(net.state_dict())
                actual, expected = net(*packet), ref(*packet)
                torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
                weights = tuple(torch.randn_like(v) for v in expected)
                derivatives = torch.autograd.grad(expected, (*packet, *ref.parameters()), weights)
                opt.zero_grad()
                torch.autograd.backward(actual, weights)
                for v, grad in zip((*packet, *net.parameters()), derivatives, strict=True):
                    torch.testing.assert_close(v.grad, grad, rtol=1e-11, atol=1e-12)
                for v in packet:
                    v.grad = None
                opt.step()
            self.assertIs(type(net.unpack(1)), Loop)
            ref.load_state_dict(net.state_dict())
            with torch.no_grad():
                torch.testing.assert_close(net(*packet), ref(*packet), rtol=0, atol=0)
            torch.testing.assert_close(net.eval()(*packet), ref(*packet), rtol=0, atol=0)

    def test_pretraining_and_control_match_independent_ordinary_cells(self):
        source = pulse.generate(pulse.Shape("base", 6, 3), 3, 9, "cpu")
        aux = pulse.Lesson("aux", refresh=0.1, twin=0.5, effect=1, couple=True)
        lessons = (pulse.Lesson("plain"), replace(aux, name="read", read_only=True), aux)
        base = Loop(7, attention=True, change=40)

        def run(net, group, objective, options):
            spec = pulse.LessonBatch(group, 3, "cpu")
            with torch.random.fork_rng(devices=[]):
                loss, rows = objective(net, source, spec, steps=8, **options)
            net.zero_grad()
            loss.backward()
            return loss.detach(), rows

        for objective, options in ((pulse.pretrain, {"stride": 2, "horizon": 2}), (pulse.control, {"bound": 0.2})):
            net = Factored([base] * len(lessons))
            total, rows = run(net, lessons, objective, options)
            losses = []
            base.groups = 1
            for i, lesson in enumerate(lessons):
                with self.subTest(objective=objective.__name__, lesson=lesson.name):
                    loss, row = run(base, [lesson], objective, options)
                    losses.append(loss)
                    torch.testing.assert_close(rows[i], row[0], rtol=1e-11, atol=1e-12)
                    for key, p in net.named_parameters():
                        ref = base.get_parameter(key.replace("_", "."))
                        torch.testing.assert_close(p.grad[i], ref.grad, rtol=1e-11, atol=1e-12)
            torch.testing.assert_close(total, torch.stack(losses).sum(), rtol=1e-11, atol=1e-12)
        # Readout-only refresh leaves the ordinary control gradient through memory intact.
        torch.testing.assert_close(net.mix_weight.grad[0], net.mix_weight.grad[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(net.mix_weight.grad[1], net.mix_weight.grad[2]))
        self.assertGreater(int(net.read_weight.grad[1, 1:4].count_nonzero()), 0)

    def test_two_training_phases_keep_the_same_draws_and_checkpoint_format(self):
        self.enterContext(redirect_stdout(StringIO()))
        cfg = local_study.Study(
            seed=2273001,
            lessons=(pulse.LESSONS[4], pulse.Lesson("read", refresh=0.2, read_only=True)),
            shapes=(local_study.BASIC,),
            batch=3,
            width=7,
            steps=8,
            pre=2,
            goals=2,
        )
        cells = [Loop(cfg.width, attention=True, change=40) for _ in cfg.lessons]
        net, ref = Factored(cells), pulse.Packed(cells)
        for physics in (True, False):
            expected = local_study.phase(ref, cfg, physics, graph=False, report=1)
            rng = torch.get_rng_state()
            actual = local_study.phase(net, cfg, physics, graph=False, report=1)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            for (_, row), (_, target) in zip(actual, expected, strict=True):
                torch.testing.assert_close(torch.tensor(row), torch.tensor(target), rtol=1e-10, atol=1e-11)
            for i in range(net.groups):
                torch.testing.assert_close(
                    net.unpack(i).state_dict(), ref.unpack(i).state_dict(), rtol=1e-9, atol=1e-10
                )

    def test_conditional_packets_keep_dense_semantics(self):
        cells = [Loop(7, attention=True, time_feature=True) for _ in range(2)]
        net, ref = Factored(cells), pulse.Packed(cells)
        packet = self.packet()
        pool = torch.randn_like(packet[0])
        torch.testing.assert_close(net(*packet, motor_pool=pool), ref(*packet, motor_pool=pool), rtol=0, atol=0)
        broadcast = [packet[0], packet[1][:, :1], packet[2][:, :1], *packet[3:]]
        torch.testing.assert_close(net(*broadcast), ref(*broadcast), rtol=0, atol=0)
        for indices in ((5, 6), (3, 4, 7)):
            values = list(packet)
            for i in indices:
                values[i] = torch.randn(6, 5, values[i].shape[1])
            torch.testing.assert_close(net(*values), ref(*values), rtol=0, atol=0)
