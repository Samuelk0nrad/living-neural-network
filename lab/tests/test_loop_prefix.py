"""Training-only motor histories, including changing schedules and matched probes."""

from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.factor_training import Factored


@skipUnless(TORCH, "Training checks require torch")
class Prefix(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5011100)

    def test_pretraining_and_faded_control_are_exactly_unchanged(self):
        source = pulse.generate(study.FAMILIES["base"], 4, 8, "cpu")
        model = Loop(8, attention=True, change=40)

        def run(prefix, physics):
            net = pulse.Packed([model])
            lesson = pulse.Lesson("one", refresh=0.1, effect=1)
            spec = pulse.LessonBatch([replace(lesson, prefix=prefix)], 4, "cpu")
            if prefix and not physics:
                spec.prefix.zero_()
            with torch.random.fork_rng(devices=[]):
                fn = pulse.pretrain if physics else pulse.control
                loss, rows = fn(net, source, spec, steps=8)
                loss.backward()
                return rows, loss.detach(), [p.grad for p in net.parameters()], torch.get_rng_state()

        for physics in (True, False):
            torch.testing.assert_close(run(0, physics), run(1, physics), rtol=0, atol=0)

    def test_exact_default_and_independent_lanes(self):
        for v in (-0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                pulse.Lesson("bad", prefix=v)
        for family in ("cold", "base", "arm"):
            source = pulse.generate(study.FAMILIES[family], 4, 10, "cpu")
            model = Loop(8, attention=True, change=40)
            params = {
                "smooth": 0.1,
                "power": 0.2,
                "packet": 0.01,
                "late": 0.6,
                "refresh": 0.1,
                "effect": 1,
                "twin": 0.5,
            }
            a, b = [pulse.Lesson(k, **params) for k in ("a", "b")]
            w = replace(b, prefix=0.9)
            rng = torch.get_rng_state()

            def run(group, model=model, source=source, rng=rng):
                net = Factored([model] * len(group))
                spec = pulse.LessonBatch(group, 4, "cpu")
                loss, rows = pulse.control(net, source, spec, steps=8, held_ticks=(1, 3))
                loss.backward()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                return loss.detach(), rows, [p.grad for p in net.parameters()]

            baseline = run([a, b])
            total, rows, gradients = run([a, w])
            torch.testing.assert_close(rows[0], baseline[1][0], rtol=0, atol=0)
            self.assertFalse(torch.equal(rows[0], rows[1]))
            for grad, old in zip(gradients, baseline[2], strict=True):
                torch.testing.assert_close(grad[0], old[0], rtol=0, atol=0)
            other, stats, grads = run([w])
            torch.testing.assert_close(total, baseline[0] / 2 + other)
            torch.testing.assert_close(rows[1], stats[0])
            for grad, solo in zip(gradients, grads, strict=True):
                torch.testing.assert_close(grad[1], solo[0], atol=2e-6, rtol=3e-5)

    def test_command_history_losses_and_private_targets(self):
        source = pulse.generate(study.FAMILIES["base"], 8, 10, "cpu")
        source.noise[1].fill_(-1)
        source.noise[1, :, 0] = (torch.arange(8) + 0.5) / 4 - 1
        net = pulse.Packed([Loop(6, attention=True)])
        spec = pulse.LessonBatch([pulse.Lesson("p", prefix=1, refresh=0.2, power=0.2, smooth=0.5)], 8, "cpu")
        for horizon, holds in ((1, ()), (3, ()), (1, (1, 3))):
            lengths = torch.arange(8)[:, None]
            calls = []
            with (
                net.register_forward_hook(
                    lambda m, args, pair, calls=calls: calls.append((args, pair)) if len(args[1]) == 8 else None
                ),
                patch.object(pulse, "shared_queries", wraps=pulse.shared_queries) as query,
                patch.object(spec, "terms", wraps=spec.terms) as terms,
            ):
                net.zero_grad()
                loss, row = pulse.control(net, source, spec, steps=8, refresh_horizon=horizon, held_ticks=holds)
            state, u, rewards, actions = source.start(), source.u, [], []
            branches = iter(zip(query.call_args_list, terms.call_args_list, strict=True))
            for t in range(8):
                packet, (memory, output) = calls[2 * t]
                output.retain_grad()
                torch.testing.assert_close(packet[5], u)
                torch.testing.assert_close(packet[1], source.observe(state, t))
                torch.testing.assert_close(calls[2 * t + 1][0][5], u)
                u = torch.where(t < lengths, source.commands[t], net.motor(output).detach())
                if (t + 1) % 4 == 0:
                    other = torch.where(t < lengths, -source.commands[t], source.commands[t])
                    for ticks in holds or (horizon,):
                        question, truth = next(branches)
                        _, past, *_, a, b, _joint = question.args
                        torch.testing.assert_close((past, a, b), (memory, u, other))
                        for issued, targets in zip((u, other), truth.args[1], strict=True):
                            torch.testing.assert_close(targets, pulse.consequence(source, state, issued, t, ticks))
                            self.assertFalse(any(x.requires_grad for x in targets))
                state, score = source.step(state, u, t)
                rewards.append(score)
                actions.append(u)
            self.assertIsNone(next(branches, None))
            values, commands = torch.stack(rewards), torch.stack(actions)
            variation = torch.diff(commands, dim=0, prepend=source.u[None]).square().mean()
            expected = torch.stack((values.mean(), values[4:].mean(), commands.square().mean(), variation))
            torch.testing.assert_close(row[0], expected)
            loss.backward()
            for t in range(8):
                raw_grad = calls[2 * t][1][1].grad
                self.assertEqual(raw_grad[t + 1 :].count_nonzero(), 0)
                self.assertGreater(raw_grad[: t + 1].abs().sum(), 0)

    def test_donors_replay_tape_and_fade_is_in_place(self):
        source = pulse.generate(study.FAMILIES["base"], 8, 8, "cpu")
        source.noise[1].fill_(-1)
        source.noise[1, :, 0] = 0.8
        lessons = [pulse.Lesson("one", prefix=1, wrong_history=1), pulse.Lesson("two", prefix=0.5, wrong_history=1)]
        net = pulse.Packed([Loop(6), Loop(6)])
        spec = pulse.LessonBatch(lessons, 8, "cpu")
        calls = []
        with net.register_forward_hook(lambda m, args, pair, calls=calls: calls.append((args[0], pair[0]))):
            pulse.control(net, source, spec, steps=8)
        torch.testing.assert_close(calls[-8][0][::4], calls[-1][1][1::4])
        cfg = study.Study(
            seed=5011101,
            width=6,
            lessons=tuple(lessons),
            shapes=(study.BASIC,),
            steps=8,
            goals=5,
            schedule=8,
            batch=8,
            pre=0,
        )
        seen = []
        control = pulse.control

        def check(net, source, spec, **kw):
            seen.append((spec.prefix.data_ptr(), spec.prefix.tolist()))
            return control(net, source, spec, **kw)

        with patch.object(pulse, "control", check):
            study.phase(net, cfg, False, False, 8)
        self.assertEqual(len({p for p, _ in seen}), 1)
        self.assertEqual([x for _, x in seen], [[u, u / 2] for u in (1, 0.75, 0.5, 0.25, 0)])
