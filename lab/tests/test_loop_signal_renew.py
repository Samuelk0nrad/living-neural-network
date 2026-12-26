"""Renewed Walsh histories for pretraining on anonymous motor ports."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class Renew(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2218000)

    def test_seeded_prefixes_match_the_offline_redraw_protocol(self):
        for motors, period in ((2, 4), (4, 8), (6, 8)):
            commands = torch.randn(72, 16, motors)
            original = commands.clone()
            with torch.random.fork_rng(devices=[]):
                first = pulse.signals(commands, "balanced")
                gain = first[:1, :, :1].abs()
                blocks = [pulse.signals(commands[:period], "balanced") for _ in range(72 // period - 1)]
                reference = torch.cat([first[:period], torch.cat(blocks).sign() * gain])
            for n in (0, 1, period - 1, period, period + 1, 16, 19, 24, 27, 48, 64, 67, 72):
                with self.subTest(motors=motors, length=n), torch.random.fork_rng(devices=[]):
                    self.assertTrue(torch.equal(pulse.signals(commands[:n], "renew"), reference[:n]))
            self.assertTrue(torch.equal(commands, original))

    def test_each_complete_period_is_balanced_and_orthogonal_at_one_gain_per_life(self):
        for motors, period in ((2, 4), (4, 8), (6, 8)):
            with self.subTest(motors=motors):
                actions = pulse.signals(torch.zeros(51, 32, motors), "renew")
                gain = actions[0, :, :1].abs()
                self.assertTrue(((0.35 <= gain) & (gain <= 0.9)).all())
                self.assertGreater(gain.std().item(), 0)
                self.assertTrue(torch.equal(actions.abs(), gain.expand_as(actions)))
                signs = actions[:48].sign().unflatten(0, (-1, period)).transpose(1, 2)
                self.assertFalse(signs.sum(2).any())
                gram = signs.mT @ signs
                torch.testing.assert_close(gram, (period * torch.eye(motors)).expand_as(gram))

    def test_current_and_lagged_commands_span_both_sets_of_motor_columns(self):
        def rank(u):
            previous = torch.cat((torch.zeros_like(u[:1]), u[:-1]))
            return torch.linalg.matrix_rank(torch.cat((u, previous), 2).transpose(0, 1))

        for motors in (2, 4, 6):
            with self.subTest(motors=motors):
                commands = torch.zeros(48, 128, motors)
                with torch.random.fork_rng(devices=[]):
                    repeated = pulse.signals(commands, "balanced")
                fresh = pulse.signals(commands, "renew")
                for n in (24, 48):
                    renewed_rank = rank(fresh[:n])
                    self.assertGreater((renewed_rank == 2 * motors).float().mean().item(), 0.95)
                    self.assertGreater(renewed_rank.sum().item(), rank(repeated[:n]).sum().item())

    def test_signal_generation_needs_no_data_dependent_host_reads(self):
        commands = torch.empty(27, 4, 6, device="meta")
        actions = pulse.signals(commands, "renew")
        self.assertEqual((actions.shape, actions.device), (commands.shape, commands.device))

    def test_pretraining_backpropagates_through_multiple_periods(self):
        for motors in (2, 4, 6):
            with self.subTest(motors=motors):
                source = pulse.generate(pulse.Shape("arm", 2 * motors + 2, motors), 4, 27, "cpu")
                net = pulse.Packed([Loop(6, attention=True)])
                spec = pulse.LessonBatch([pulse.Lesson("paired", twin=0.5, effect=1)], 4, "cpu")
                loss, stats = pulse.pretrain(net, source, spec, steps=24, horizon=4, pattern="renew")
                self.assertTrue(stats.isfinite().all())
                loss.backward()
                for p in net.parameters():
                    self.assertTrue(p.grad.isfinite().all())
                    self.assertGreater(p.grad.norm().item(), 0)
