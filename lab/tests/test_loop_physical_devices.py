"""Paired device controls and the excluded CPU files have disjoint identities."""

from dataclasses import asdict
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import archive, coverage, policy
from lab.continual.loop import coverage_eval as trials


class PhysicalDevices(TestCase):
    @skipUnless(find_spec("torch"), "Training environment required")
    def test_resume_rejects_mismatched_moments_and_optimizer_device(self):
        import torch

        from lab.continual.loop import train

        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), fused=False)
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        data = opt.state_dict()
        train._check_coverage_optimizer(data, model, 1, "cpu")
        with self.assertRaisesRegex(ValueError, "optimizer"):
            train._check_coverage_optimizer(data, model, 1, "cuda")
        with self.assertRaisesRegex(ValueError, "step"):
            train._check_coverage_optimizer(data, model, 2, "cpu")
        data["state"][0]["exp_avg"].fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "moments"):
            train._check_coverage_optimizer(data, model, 1, "cpu")

    def test_only_followup_controls_are_redirected(self):
        for i in coverage.FITS:
            for k in ("lag", "focus"):
                gpu = "gpu_" + k
                self.assertEqual(coverage.schedule(gpu, i), coverage.schedule(k, i))
                self.assertEqual(coverage.setting(gpu), coverage.setting(k))
                self.assertNotEqual(coverage.folder(gpu, i), coverage.folder(k, i))
                self.assertNotEqual(coverage.path(gpu, i), coverage.path(k, i))
                self.assertEqual(trials.PLAN.checkpoint(k, i), coverage.path(k, i))
                for plan in (trials.REFINEMENT, trials.RECOVERY, trials.BATCHING, trials.CHANGING):
                    self.assertEqual(plan.checkpoint(k, i), coverage.path(gpu, i))
                    for case in plan.learned:
                        if case not in ("lag", "focus"):
                            self.assertEqual(plan.checkpoint(case, i), coverage.path(case, i))
                    with patch.object(coverage, "model") as model:
                        plan.model(k, i)
                        model.assert_called_once_with(gpu, i)
            self.assertEqual(len({coverage.folder(k, i) for k in coverage.GPU}), len(coverage.GPU))

    def test_unscored_prefix_cannot_enter_new_studies(self):
        for relative, digest in coverage.retired_files().items():
            file = coverage.cohort.FOLDER / relative
            case, number = file.stem.rsplit("-", 1)
            i = int(number)
            self.assertEqual(archive.digest(file), digest)
            self.assertNotEqual(coverage.path(case, i), file)
            with self.assertRaisesRegex(ValueError, "Unexpected coverage"):
                coverage.model(case, i, file=file)

    def test_training_backend_is_part_of_checkpoint_identity(self):
        i = 1240
        net, meta = policy.load(coverage.path("lag", i))
        self.assertEqual(meta["recipe"], asdict(coverage.schedule("gpu_lag", i)))
        with patch.object(policy, "load", return_value=(net, meta)):
            with self.assertRaisesRegex(ValueError, "Unexpected coverage"):
                coverage.model("gpu_lag", i)
            meta["source"]["threads"] = 1
            meta["source"]["execution"] = coverage.EXECUTION.copy()
            self.assertIs(net, coverage.model("gpu_lag", i))
            with self.assertRaisesRegex(ValueError, "Unexpected coverage"):
                coverage.model("lag", i)
            for name in ("graph", "tf32", "fused"):
                with (
                    patch.dict(meta["source"]["execution"], {name: False}),
                    self.assertRaisesRegex(ValueError, "Unexpected coverage"),
                ):
                    coverage.model("gpu_lag", i)
            meta["source"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Unexpected coverage"):
                coverage.model("gpu_lag", i)
