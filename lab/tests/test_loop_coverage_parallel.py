"""Resume grouped physical fits from ordinary checkpoints, including a partial group."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import coverage


@skipUnless(find_spec("torch"), "Training environment required")
class GroupedTraining(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop import coverage_parallel, independent, train

        self.runner, self.independent, self.train = coverage_parallel, independent, train
        self.root = Path(self.enterContext(TemporaryDirectory()))
        torch.set_num_threads(1)
        self.opts = {"device": "cpu", "graph": False, "report": 8}

    def member(self, case, i):
        import torch

        cfg = replace(coverage.schedule(case, i), width=12, steps=8, batch=16, updates=16)
        start = self.root / f"{case}-{i}.npz"
        torch.manual_seed(i)
        self.train.save(start, self.train.Loop(cfg.width, attention=True, change=cfg.change), cfg, 0, [])
        return self.independent.Member(case, i, self.root / case / str(i), cfg, start, physical=True)

    def test_interrupted_pair_preserves_weights_teacher_and_clipping(self):
        import torch

        for case in ("gpu_lag", "preserve"):
            with self.subTest(case=case):
                members = [self.member(case, i) for i in coverage.FITS[:2]]
                for i, member in enumerate(members):
                    args = {
                        **self.opts,
                        **member.options(),
                        "initial": member.initial,
                        "resume": True,
                        "record_clipping": True,
                    }
                    self.train.fit(member.recipe, member.folder / "reference", **args)
                    if i == 0:
                        self.train.fit(member.recipe, member.folder, stop=8, **args)
                self.runner.together(members, stop=16, **self.opts)
                for member in members:
                    ref = member.folder / "reference"
                    for step in (8, 16):
                        name = f"step-{step}.npz"
                        self.assertEqual((ref / name).read_bytes(), (member.folder / name).read_bytes())
                        name = f"norms-{step}.npy"
                        self.assertEqual((member.folder / name).exists(), member.limits)
                        if member.limits:
                            np.testing.assert_array_equal(np.load(ref / name), np.load(member.folder / name))
                    saved = torch.load(ref / "progress.pt", weights_only=True)["optimizer"]
                    actual = member.optimizer.state_dict()
                    self.assertEqual(saved["param_groups"], actual["param_groups"])
                    for p, slots in saved["state"].items():
                        for k, x in slots.items():
                            self.assertTrue(torch.equal(actual["state"][p][k], x))
                    if case == "preserve":
                        with np.load(member.initial, allow_pickle=False) as data:
                            for key, x in member.parent.state_dict().items():
                                np.testing.assert_array_equal(data[key], x.numpy())

    def test_device_and_group_boundaries(self):
        members = [self.member("gpu_lag", i) for i in coverage.FITS[:2]]
        a, b = members
        for other in (replace(b, physical=False), replace(b, case="split"), replace(b, case="lag"), replace(b, i=1242)):
            with self.assertRaises(ValueError):
                self.runner.together([a, other], stop=16, **self.opts)
        with self.assertRaises(ValueError):
            self.independent.check_group(members, 16, 4)
        self.assertFalse(any(m.folder.exists() for m in members))
        self.assertEqual(set(coverage.GPU) - set(self.runner.SUPPORTED), {"split", "blended"})
