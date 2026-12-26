"""Training-only motor combinations must not perturb the real action stream."""

import json
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import motor_forks, pulse, screen_archive
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class FourCommandStudy(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2493100)
        self.pair = pulse.Lesson("pair", corners=True, feedback=0, couple=True, relative=1, interaction=8)
        self.rows = (
            self.pair,
            replace(self.pair, name="null", balanced=True),
            replace(self.pair, name="once", couple=False),
        )
        self.cfg = study.Study(
            seed=2493100,
            lessons=self.rows,
            shapes=(study.LINKS, study.FLIGHT),
            width=7,
            batch=4,
            steps=8,
            pre=2,
            goals=2,
            held_ticks=(1, 4, 8),
            tape_extra=7,
            factored=True,
        )

    def test_four_questions_preserve_the_history_draws_and_the_real_commands(self):
        source = pulse.generate(study.LINKS, 4, 15, "cpu")
        original = Loop(7)
        all_states = []
        ending_rng = []
        for lessons in ((pulse.Lesson("pair"),), self.rows):
            model = pulse.Packed([original] * len(lessons))
            spec = pulse.LessonBatch(lessons, 4, "cpu")
            arguments = []

            def trace(_, args, *, lessons=lessons, arguments=arguments):
                if len(args[1]) == 4 * len(lessons):
                    arguments.append(tuple(item[:4].detach().clone() for item in args[1:]))

            torch.random.default_generator.manual_seed(1121)
            with (
                model.register_forward_pre_hook(trace),
                patch.object(motor_forks, "commands", wraps=motor_forks.commands) as select,
            ):
                loss, logs = pulse.pretrain(model, source, spec, steps=8, twins=True, held_ticks=(1, 4, 8))
            self.assertEqual(len(arguments), 8)
            self.assertEqual(logs.shape, (len(lessons), 4))
            if spec.four:
                self.assertEqual(select.call_count, 2)
                for call in select.call_args_list:
                    a, b, c, d = motor_forks.commands(*call.args, **call.kwargs)
                    for corner in (a, b, c, d):
                        self.assertTrue(torch.equal(corner[:2], corner[2:]))
                    self.assertTrue(((a != d).sum(1) == 2).all())
            self.assertTrue(torch.isfinite(loss))
            all_states.append(arguments)
            ending_rng.append(torch.get_rng_state())
        self.assertTrue(torch.equal(*ending_rng))
        for first, second in zip(*all_states, strict=True):
            for left, right in zip(first, second, strict=True):
                self.assertTrue(torch.equal(left, right))

    def test_fit_restore_and_archive(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "four"
        with redirect_stdout(StringIO()):
            study.run(self.cfg, root, report=1)
        doc = json.loads((root / "manifest.json").read_text())
        self.assertEqual(screen_archive._study(doc)[0], ["physics", "control"])
        self.assertEqual(doc["metrics"]["physics"][3], "mixed_objective")
        for stage in ("physics", "control"):
            study.load(root, stage)
        for key, value in (("corners", False), ("interaction", -1), ("feedback", 1), ("balanced", 0)):
            changed = deepcopy(doc)
            changed["study"]["lessons"][0][key] = value
            with self.assertRaises(ValueError):
                screen_archive._study(changed)

    def test_invalid_controls(self):
        for config in (
            {"lessons": (self.pair, pulse.Lesson("two"))},
            {"pre": 0},
            {"held_ticks": ()},
            {"shapes": (pulse.Shape("base", 3, 1),)},
            {"tape_extra": 6},
        ):
            with self.assertRaises(ValueError):
                replace(self.cfg, **config)
        for fields in (
            {"corners": False, "balanced": True},
            {"interaction": -1},
            {"exchange": True},
            {"feedback": 1},
            {"twin": 0.5},
        ):
            with self.assertRaises(ValueError):
                replace(self.pair, **fields)
