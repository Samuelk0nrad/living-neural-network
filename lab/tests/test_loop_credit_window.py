"""Timing interventions preserve the physical history and the ordinary gradient."""

import unittest
from copy import copy
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.credit_window import MODES, CreditWindow
    from lab.continual.loop.motor_changes import apply_changes
    from lab.continual.loop.practice_stream import Visit


def without_replay(net, env, spec, **options):
    ref = copy(spec)
    ref.credit = None
    return pulse.control(net, env, ref, **options)


def exact(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def setup(batch=4, priority="", device="cpu"):
    rows = tuple(pulse.Lesson(mode, priority=priority, event_credit="" if mode == "plain" else mode) for mode in MODES)
    spec = pulse.LessonBatch(rows, batch, device)
    return spec


def gradients(net, loss):
    return torch.cat([x.flatten(1) for x in torch.autograd.grad(loss, tuple(net.parameters()))], 1)


@unittest.skipUnless(find_spec("torch"), "Torch training only")
class TestCreditWindow(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(6020600)

    def test_public_study_and_validation(self):
        import json
        from contextlib import redirect_stdout
        from dataclasses import replace
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from lab.continual.loop import local_study, screen_archive

        lessons = tuple(pulse.Lesson(mode, event_credit=mode if mode != "plain" else "") for mode in MODES)
        cfg = local_study.Study(
            seed=6020600,
            lessons=lessons,
            shapes=(local_study.LINKS,),
            steps=24,
            batch=4,
            width=6,
            pre=0,
            goals=4,
            windows=(2,),
            factored=True,
            event="change-reverse",
        )
        with self.assertRaises(ValueError):
            replace(cfg, event="none")
        with self.assertRaises(ValueError):
            replace(lessons[0], event_credit="now")
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            target = Path(root) / "credit"
            local_study.run(cfg, target, report=1)
            doc = json.loads((target / "manifest.json").read_text())
            self.assertEqual(screen_archive._study(doc)[0], ["control"])
            doc["study"]["event"] = "none"
            with self.assertRaises(ValueError):
                screen_archive._study(doc)

    def test_positions_mass_and_return_horizon(self):
        # Exhaust short windows, a full window and both sides of each truncation.
        for steps in (6, 24, 48):
            clocks = torch.arange(-23, steps + 1)
            n = len(clocks)
            src = pulse.generate(pulse.Shape("mechanism", 5, 2), n, steps + 3, "cpu")
            env = apply_changes(src, "steady")
            env._switch_at = clocks[:, None].repeat(2, 1)
            credit = setup(2 * n).credit
            weights = credit.weights(pulse.replicate(env, 4), steps)
            counts = credit.counts(weights)
            expected = torch.zeros(steps, 4, n)
            for i, t in enumerate(clocks.tolist()):
                for j, first in ((1, 3), (2, 13)):
                    expected[max(0, t + first) : max(0, t + first + 10), j, i] = 1
                if 0 <= t < steps:
                    expected[:, 3, i] = 10 / steps
            expected = expected.repeat(1, 1, 2)
            exact(weights.reshape_as(expected), expected)
            exact(counts[..., 0], expected.ne(0).sum(0).float())
            exact(counts[..., 1], expected.sum(0))
            torch.testing.assert_close(counts[..., 2], sum((steps - i) * v for i, v in enumerate(expected)))
            self.assertFalse(weights.requires_grad or counts.requires_grad)

    def test_boundary_preserves_forward_state_and_action_history(self):
        spec = setup()
        net = pulse.Packed([Loop(4, attention=2)] * 4)
        src = pulse.generate(pulse.Shape("cold", 12, 4), 2, 48, "cpu")
        src.lag.fill_(0.04)
        env = apply_changes(src, "delay", at=16)
        ref, visit = (Visit(env, net, 24, 2) for _ in range(2))
        for index, counts in enumerate(([0, 5, 0, 24], [0, 5, 10, 0])):
            base, trial = ref.window(env), visit.window(env)
            credit = spec.credit
            weights = credit.weights(pulse.replicate(trial, 4), 24)
            exact(credit.counts(weights)[..., 0], torch.tensor(counts).float()[:, None].expand(4, 4))
            exact(trial._switch_at, torch.full((4, 1), 16 - 24 * index))
            calls = []

            def record(model, packet, output, *, calls=calls):
                calls.append(tuple(x.detach().clone() for x in (*packet, model.motor(output[1]))))

            with net.register_forward_hook(record):
                loss, stats = without_replay(net, base, spec, steps=24, visit=ref)
                original = gradients(net, loss)
                changed, observed = pulse.control(net, trial, spec, steps=24, visit=visit)
                grad = gradients(net, changed)
            self.assertEqual(len(calls), 72)
            exact(calls[:24], calls[24::2])
            exact(calls[:24], calls[25::2])
            exact((loss, stats, ref.carry, ref.age), (changed, observed, visit.carry, visit.age))
            exact(original[0], grad[0])
            self.assertTrue(torch.isfinite(grad).all())

    def test_gradient_matches_fixed_packet_replay_with_and_without_clipping(self):
        # Obtain each command's adjoint from the original controller *after* its hooks.
        for priority, bound in (("", 0.0), ("delay", 0.001), ("shifted_difficulty", 0.004)):
            spec = setup(priority=priority)
            net = pulse.Packed([Loop(5)] * 4)
            src = pulse.generate(pulse.Shape("mechanism", 6, 3), 2, 28, "cpu")
            src.delay[:, 0] = torch.tensor([0.0, 1.0])
            env = apply_strength(src, "reverse", at=3, paired=True)
            packets, adjoints, results = [], {}, []
            step = type(env).step

            def observe(model, packet, output, *, packets=packets):
                packets.append(tuple(x.detach() for x in packet))

            def track(world, state, u, t, *, adjoints=adjoints, step=step, results=results):
                u.register_hook(lambda grad: adjoints.__setitem__(t, grad.detach()))
                state, result = step(world, state, u, t)
                results.append(result.detach().reshape(4, 4))
                return state, result

            with net.register_forward_hook(observe), patch.object(type(env), "step", track):
                loss, stats = without_replay(net, env, spec, steps=28, bound=bound)
                baseline = gradients(net, loss)
            if bound:
                caps = pulse._priorities(env, torch.stack(results), spec.priority) * (bound / (28 * 4))
                clipped = torch.stack([adjoints[t] for t in range(28)]).abs()
                self.assertTrue((clipped <= caps.reshape(16, 1)).all())
                self.assertTrue((clipped == caps.reshape(16, 1)).any())
            # Independent VJP. Recur from the actual first memory and hold all physical inputs fixed.
            memory = packets[0][0]
            terms = []
            for t, packet in enumerate(packets):
                memory, votes = net(memory, *packet[1:])
                weights = [0.0, float(6 <= t < 16), float(16 <= t < 26), 10 / 28]
                scale = torch.tensor(weights).repeat_interleave(4)[:, None]
                terms.append((net.motor(votes) * (scale * adjoints[t])).sum())
            extra = gradients(net, sum(terms))
            changed, observed = pulse.control(net, env, spec, steps=28, bound=bound)
            actual = gradients(net, changed)
            exact((loss, stats), (changed, observed))
            exact(actual[0], baseline[0])
            self.assertTrue((extra[1:].norm(dim=1) > 0).all())
            torch.testing.assert_close(actual, baseline + extra, atol=2e-7, rtol=2e-5)

    def test_no_inference_work_or_random_draws(self):
        spec = setup()
        net = pulse.Packed([Loop(4)] * 4)
        env = apply_changes(pulse.generate(pulse.Shape("mechanism", 6, 3), 2, 8, "cpu"))
        before = torch.get_rng_state()
        calls = []
        with net.register_forward_hook(lambda *args: calls.append(1)):
            with torch.no_grad():
                pulse.control(net, env, spec, steps=8)
            pulse.control(net.eval(), env, spec, steps=8)
            spec.credit = None
            pulse.control(net.train(), env, spec, steps=8)
        self.assertEqual(len(calls), 24)
        exact(before, torch.get_rng_state())

    def test_device_only_schedule_and_replay(self):
        spec = setup(device="meta")
        src = pulse.generate(pulse.Shape("mechanism", 6, 3), 2, 8, "meta")
        env = apply_changes(src)
        weights = spec.credit.weights(pulse.replicate(env, 4), 8)
        self.assertEqual(spec.credit.counts(weights).device.type, "meta")
        net = pulse.Packed([Loop(4)] * 4).to("meta")
        loss, stats = pulse.control(net, env, spec, steps=8)
        self.assertEqual(stats.device.type, "meta")
        self.assertEqual(gradients(net, loss).device.type, "meta")

    def test_invalid_combinations(self):
        row = pulse.Lesson("base")
        for modes, batch in (((), 4), (("late",), 4), (("early",), 3)):
            with self.assertRaises(ValueError):
                CreditWindow([row], batch, "cpu", modes=modes)
        for key in ("refresh", "jitter", "prefix", "teacher", "power", "packet", "differential", "imitate"):
            with self.assertRaisesRegex(ValueError, "reward"):
                CreditWindow([pulse.Lesson("base", **{key: 0.1})], 4, "cpu", modes=["early"])
        spec = setup()
        env = pulse.generate(pulse.Shape("mechanism", 6, 3), 2, 8, "cpu")
        with self.assertRaises(ValueError):
            spec.credit.weights(env, 8)
        with self.assertRaises(ValueError):
            spec.credit.weights(apply_changes(env), 8)
