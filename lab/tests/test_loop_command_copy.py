"""An augmentation can supply a training label, never a packet to the student."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.command_copy import Reference
    from lab.continual.loop.practice_stream import Visit


@unittest.skipUnless(TORCH, "Optional PyTorch experiments")
class CopyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(6016601)
        self.shape = pulse.Shape("cold", 12, 4)
        self.first = Loop(8, attention=True, change=40)
        self.lessons = (pulse.Lesson("reward"), pulse.Lesson("dual", imitate=1, recovery=20))
        self.config = study.Study(
            seed=1,
            pre=0,
            batch=4,
            goals=3,
            width=8,
            steps=8,
            shapes=(self.shape,),
            windows=(3,),
            event="motor-reverse",
            lessons=self.lessons,
        )
        self.spec = pulse.LessonBatch(self.lessons, 4, "cpu")

    def test_require_matched_input_space_and_explicit_change(self):
        with self.assertRaises(ValueError):
            pulse.Lesson("flags", imitate=True)
        for event in ("none", "motor-strength", "sensor-gain"):
            with self.assertRaises(ValueError):
                replace(self.config, event=event)
        with self.assertRaises(ValueError):
            replace(self.config, extra_readings=(0, 0, 1))
        with self.assertRaises(ValueError):
            Reference(pulse.Packed([self.first]), 4, self.shape, 3)

    def test_history_timing_and_gradient_separation(self):
        for event in ("motor-steady", "motor-swap", "motor-reverse"):
            env = study.training_world(replace(self.config, event=event), self.shape, 24, "cpu", windows=3)
            env._switch_at.fill_(8)
            student = pulse.Packed([self.first] * 2)
            guide = pulse.Packed([self.first] * 2).requires_grad_(False)
            saved = [p.clone() for p in guide.parameters()]
            ref = Reference(guide, 4, self.shape, 3)
            visit = Visit(env, student, 8, 3)
            differences = []
            for j in range(3):
                student.zero_grad()
                loss, stats = pulse.control(student, visit.window(env), self.spec, steps=8, visit=visit, reference=ref)
                loss.backward()
                # Both students act on exactly the same observations and commands.
                torch.testing.assert_close(stats[0], stats[1], rtol=0, atol=0)
                self.assertFalse(any(p.grad is not None for p in guide.parameters()))
                self.assertFalse(ref.carry.requires_grad)
                differences.append(max((p.grad[0] - p.grad[1]).abs().max().item() for p in student.parameters()))
                if j == 0 or event == "motor-steady":
                    torch.testing.assert_close(ref.carry, visit.carry[-1], rtol=0, atol=0)
            torch.testing.assert_close(saved, list(guide.parameters()), rtol=0, atol=0)
            self.assertLess(differences[0], 1e-6)
            if event == "motor-steady":
                self.assertLess(max(differences), 1e-6)
            else:
                self.assertGreater(max(differences), 1e-5)

    def test_original_coordinates_and_dead_time(self):
        env = pulse.replicate(study.training_world(self.config, self.shape, 24, "cpu", windows=3), 2)
        env._switch_at.fill_(4)
        u = torch.ones_like(env.u)
        for t in (3, 4, 5, 6, 17, 18):
            goal = env.transmit(u, t)
            torch.testing.assert_close(Reference.loss(env, u, goal, self.spec, t), torch.zeros(2, 2))
            overall, immediately = Reference.loss(env, u, u, self.spec, t)[0].tolist()
            self.assertEqual(overall, 0.5 if t >= 6 else 0)
            self.assertEqual(immediately, 0.5 if 6 <= t < 18 else 0)
            down = torch.zeros(len(u), dtype=torch.bool)
            torch.testing.assert_close(Reference.loss(env, u, u, self.spec, t, down), torch.zeros(2, 2))

    def test_deployment_uses_an_ordinary_network(self):
        from lab.continual.loop import policy

        with TemporaryDirectory() as d:
            folder = Path(d) / "course"
            study.run(replace(self.config, factored=True), folder)
            loaded, _ = study.load(folder, "control")
            self.assertEqual(loaded.groups, 2)
            self.assertEqual(sorted(loaded.state_dict()), ["mix_bias", "mix_weight", "read_bias", "read_weight"])
            for name in ("reward", "dual"):
                net, _ = policy.load(folder / f"control-{name}.npz")
                self.assertEqual(net.width, 8)
