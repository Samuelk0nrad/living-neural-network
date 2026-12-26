"""Portable checks and small independent CPU replays for the shared sensor probe."""

from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from lab.continual.loop import frozen_probe as probe


class FrozenProbe(TestCase):
    def test_paired_held_out_scores(self):
        report = probe.summary()
        self.assertEqual(len(probe.validate()), 3)
        self.assertEqual((probe.cohort.FOLDER / "frozen-probe.md").read_text(), probe.results(report))
        records = probe.records(probe.ROOT)
        self.assertEqual(len({s for r in records for block in r["plan"].values() for s in block["seeds"]}), 21)
        self.assertEqual(len({h for r in records for h in r["targets"].values()}), 102)
        ordinary = report["iid"]["pooled"]
        for stage, expected in zip(probe.study.STAGES, ((0.622, 0.706), (0.095, 0.114), (0.078, 0.122)), strict=True):
            rows = ordinary[stage]
            fresh = rows["probe"]
            self.assertEqual(tuple(round(fresh[c]["skill"], 3) for c in probe.study.CASES), expected)
            self.assertEqual(set(rows), set(probe.METHODS + probe.CONTROLS))
            for case in probe.study.CASES:
                for control in ("shifted_train", "shifted_test", "probe_permuted"):
                    self.assertLess(rows[control][case]["skill"], 0)
                for i, record in enumerate(records):
                    ref = record["stages"][stage]["tests"]["iid"]["scores"]["pooled"]
                    self.assertEqual(fresh[case]["individual"][i], ref[case]["probe"]["skill"])
                    self.assertEqual(fresh["paired"][i], ref["long"]["probe"]["skill"] - ref["short"]["probe"]["skill"])
                    if stage == "goals":
                        self.assertGreater(ref[case]["probe"]["skill"], ref[case]["scalar"]["skill"])
                    if stage != "physics":
                        parent = ordinary["physics"]["probe"][case]["individual"][i]
                        self.assertLess(ref[case]["probe"]["skill"], parent)
            self.assertAlmostEqual(sum(fresh["paired"]) / 3, fresh["delta"])
        self.assertEqual(ordinary["online"]["probe"]["positive"], 2)

    def test_rejects_leakage_wrong_checkpoint_and_mismatched_results(self):
        fit = probe.FITS[0]
        record = probe.read(fit)
        stages = ("stages", "goals")
        scores = (*stages, "tests", "iid", "scores")
        for keys, value in (
            (("plan", "iid", "seeds"), record["plan"]["train"]["seeds"][:2]),
            (("targets", "2384003-base"), record["targets"]["2384000-base"]),
            ((*stages, "sources", "short", "sha256"), "0" * 64),
            ((*stages, "training", "fitted_rows"), [[0] * 128] * 2),
            ((*stages, "training", "max_error"), 1e-3),
            ((*scores, "arm", "long", "probe", "actual_rms"), 0.3),
            ((*scores, "pooled", "long", "probe", "skill"), 0.01),
            ((*scores, "base", "short", "shifted_test", "count"), 1),
        ):
            changed = deepcopy(record)
            node = changed
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                probe.check(changed, fit)


@skipUnless(find_spec("torch"), "Torch training only")
class FrozenProbeReplay(TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_private_queries_reproduce_original_pulse_scorer(self):
        import torch

        from lab.continual.loop import pulse, pulse_eval

        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1001)
            net = pulse.Packed([pulse.Loop(8, attention=True, change=40) for _ in range(2)]).eval()
            env = pulse.generate(pulse.Shape("base", 7, 3), 4, probe.STEPS, "cpu")
            z, p, y, control, _ = probe.samples(net, env, "white", True)
            self.assertEqual(z.shape, (2, 4 * 3 * 7, 8))
            actual = pulse_eval._totals(torch.stack((p, control[1]), 1), y)
            expected = pulse_eval._measure(net, env, probe.HISTORY, 1, "white", None)[:, :, 0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_one_fit_uses_only_training_rows_across_families(self):
        import torch

        from lab.continual.loop import pulse

        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1002)
            net = pulse.Packed([pulse.Loop(4) for _ in range(2)])
            x = torch.randn(2, 24, 4, dtype=torch.double)
            y = torch.randn(2, 3, 4, dtype=torch.double)
            draws = [
                (f, z, z[:, :, 0], target, None, 0)
                for f, z, target in zip(("arm", "base"), x.chunk(2, 1), y, strict=True)
            ]
            with patch.object(probe, "draw", return_value=draws) as draw:
                rows, _, _ = probe.train_row(net, 1240, {})
            draw.assert_called_once_with(net, "train", 1240, {})
            labels = torch.stack([y.flatten(), y.roll(1, 1).flatten()], 1)
            for i, design in enumerate(x):
                torch.testing.assert_close(rows[i], torch.linalg.lstsq(design, labels).solution)
