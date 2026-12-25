"""Grouping fits must preserve the stand-alone checkpoints and all optimizer slots."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import lifetime


@skipUnless(find_spec("torch"), "Training environment required")
class Parallel(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop import lifetime_parallel as parallel
        from lab.continual.loop import train

        self.parallel = parallel
        self.root = Path(self.enterContext(TemporaryDirectory()))
        torch.set_num_threads(1)
        self.members = []
        for i in lifetime.FITS[:2]:
            torch.manual_seed(i)
            cfg = replace(lifetime.schedule("s64", i), width=12, steps=64, batch=4, updates=2, layouts="4x2,5x1")
            start = self.root / f"{i}.npz"
            train.save(start, train.Loop(cfg.width, attention=True, change=cfg.change), cfg, 0, [])
            self.members.append(parallel.Member("s64", i, self.root / str(i), cfg, start))

    def test_require_distinct_streams_files_and_equal_budgets(self):
        a, b = self.members
        self.parallel.check_group([a, b], 2, 1)
        for other in (
            a,
            replace(b, folder=a.folder),
            replace(b, case="clear"),
            replace(b, recipe=replace(b.recipe, stream=a.recipe.stream)),
            replace(b, recipe=replace(b.recipe, batch=16)),
        ):
            with self.assertRaises(ValueError):
                self.parallel.check_group([a, other], 2, 1)
        for stop, report in ((0, 1), (2, 3), (3, 1), (1, 2)):
            with self.assertRaises(ValueError):
                self.parallel.check_group([a, b], stop, report)

    def test_single_member_and_serial_training_match_across_a_restart(self):
        import torch

        from lab.continual.loop import lifetime_training, train

        member = self.members[0]
        opts = {"device": "cpu", "graph": False}
        cfg = member.recipe
        serial = self.root / "serial"
        with patch.object(lifetime, "PARTS", 2):
            settings = lifetime.setting(member.case)
            train.fit(
                cfg,
                serial,
                **opts,
                initial=member.initial,
                resume=True,
                record_clipping=True,
                report=1,
                lifetime=settings,
            )
            for j, (s, m, v) in enumerate(cfg.batches()):
                self.assertEqual(member.start(1, **opts), j)
                with self.assertRaises(ValueError):
                    member.checkpoint(j + 1, 1, **opts)
                layout = replace(cfg, sensors=s, motors=m, variety=v)
                batch = lifetime_training.StreamBatch(member.net, layout, "cpu", False, settings)
                member.advance(j, batch(j))
                member.checkpoint(j + 1, 1, **opts)
                name = f"step-{j + 1}.npz"
                self.assertEqual((serial / name).read_bytes(), (member.folder / name).read_bytes())
            saved = torch.load(serial / "progress.pt", weights_only=True)["optimizer"]
            self.assertEqual(member.start(1, **opts), 2)
            actual = member.optimizer.state_dict()
            self.assertEqual(saved["param_groups"], actual["param_groups"])
            for p, values in saved["state"].items():
                for key, x in values.items():
                    self.assertTrue(torch.equal(actual["state"][p][key], x))
            saved["state"][0]["step"].zero_()
            info = torch.load(member.folder / "progress.pt", weights_only=True)
            torch.save(dict(info, optimizer=saved), member.folder / "progress.pt")
            with self.assertRaisesRegex(ValueError, "step"):
                member.start(1, **opts)
