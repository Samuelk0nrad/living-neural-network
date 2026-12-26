"""AdamW recovery follows the active phase and the parameters actually updated."""

from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch"), "Training environment required")
class TrainRecovery(TestCase):
    def setUp(self):
        from lab.continual.loop import train

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.cfg = train.Recipe(width=8, batch=4, steps=4, updates=4, variety=2, stream=73)
        self.parent = self.root / "parent.npz"
        net, _ = train._initialize(self.cfg, None, "cpu")
        train.save(self.parent, net, replace(self.cfg, pretrain=8192), 8192, [])

    def fit(self, name, stop=None, *, cfg=None, **options):
        from lab.continual.loop import train

        train.fit(
            cfg or self.cfg, self.root / name, device="cpu", graph=False, report=1, resume=True, stop=stop, **options
        )

    def test_ordinary_resume_rejects_altered_counters_settings_and_moments(self):
        import torch

        self.fit("split", 2, initial=self.parent)
        path = self.root / "split/progress.pt"
        original = path.read_bytes()
        for field in ("step", "lr", "betas", "exp_avg", "exp_avg_sq", "missing"):
            with self.subTest(field=field):
                progress = torch.load(BytesIO(original), weights_only=True)
                opt = progress["optimizer"]
                if field == "step":
                    for record in opt["state"].values():
                        self.assertEqual(record["step"].item(), 2)
                        record["step"].fill_(17)
                elif field in ("lr", "betas"):
                    opt["param_groups"][0][field] = 0.1 if field == "lr" else (0.8, 0.999)
                elif field == "missing":
                    del opt["state"][0]
                else:
                    opt["state"][0][field].fill_(float("nan") if field == "exp_avg" else -1)
                torch.save(progress, path)
                with self.assertRaises(ValueError):
                    self.fit("split", initial=self.parent)
                self.assertFalse((path.parent / "step-3.npz").exists())
        path.write_bytes(original)
        self.fit("split", initial=self.parent)
        self.fit("direct", initial=self.parent)
        self.assertEqual((self.root / "direct/step-4.npz").read_bytes(), (path.parent / "step-4.npz").read_bytes())

    def test_combined_run_restarts_adam_after_the_pretraining_checkpoint(self):
        import torch

        cfg = replace(self.cfg, pretrain=3)
        self.fit("direct", cfg=cfg)
        path = self.root / "split/progress.pt"
        for stop, local in ((2, 2), (3, 3), (4, 1), (7, 4)):
            self.fit("split", stop, cfg=cfg)
            progress = torch.load(path, weights_only=True)
            self.assertEqual({v["step"].item() for v in progress["optimizer"]["state"].values()}, {local})
        self.assertEqual((self.root / "direct/step-7.npz").read_bytes(), (path.parent / "step-7.npz").read_bytes())
        progress["optimizer"]["state"][0]["step"].fill_(7)
        torch.save(progress, path)
        with self.assertRaisesRegex(ValueError, "step"):
            self.fit("split", cfg=cfg)

    def test_protected_group_has_no_state_until_its_first_update(self):
        import torch

        for release, skipped in (("freeze", 2), ("ramp", 1), ("full", 0)):
            with self.subTest(release=release):
                lesson = {"release": release, "prefix": 2, "rehearsal": 0.0}
                opts = {"initial": self.parent, "lesson": lesson}
                self.fit("direct-" + release, **opts)
                path = self.root / release / "progress.pt"
                for stop in (1, 2, 3, 4):
                    self.fit(release, stop, **opts)
                    progress = torch.load(path, weights_only=True)
                    opt = progress["optimizer"]
                    protected = opt["param_groups"][1]["params"]
                    steps = [opt["state"][i]["step"].item() for i in protected if i in opt["state"]]
                    self.assertEqual(steps, [] if stop <= skipped else [stop - skipped] * len(protected))
                direct = self.root / ("direct-" + release) / "step-4.npz"
                self.assertEqual(direct.read_bytes(), (path.parent / direct.name).read_bytes())
                opt["state"][protected[0]]["step"].add_(1)
                torch.save(progress, path)
                with self.assertRaisesRegex(ValueError, "step"):
                    self.fit(release, **opts)
