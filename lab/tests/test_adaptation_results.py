"""The registered comparisons with zero, a paired control and each matched reference."""

from itertools import product
from unittest import TestCase

import numpy as np

from lab.continual.adaptation import evaluate, model, results, study
from lab.continual.decisions import audit


class ProtocolTests(TestCase):
    def test_isolated_starts_and_identical_observers(self):
        p = evaluate.PROTOCOL
        this = evaluate.settings("decisions")
        prior = evaluate.settings("bridge")
        self.assertEqual(this["observers"], tuple(model.CASES))
        self.assertEqual(prior["observers"], (audit.DRIVER, evaluate.NEW_DRIVER, *this["observers"][1:]))
        self.assertEqual(tuple(p.CASES), tuple(model.CASES))
        self.assertEqual(p.INITS, tuple(range(900, 912)))
        for phase, start in ((this, 140000), (prior, 110000)):
            self.assertEqual(np.array(phase["seeds"]).ravel().tolist(), list(range(start, start + 96)))
            self.assertEqual(len(phase["bodies"]) * len(phase["delays"]) * len(phase["checks"]) * 96, 10752)
        self.assertEqual([list(p.seeds(i)) for i in study.INITS], this["seeds"])
        with self.assertRaises(ValueError):
            p.seeds(800)
        for k, r in model.CASES.items():
            self.assertEqual(p.CASES[k], (k + "/" + r.architecture, 4, "adaptive", "radius-square"))
            self.assertEqual(p.conditions(k), ("trials", "delayed", "long", "change"))

    def test_new_calibration_drivers_and_separate_adjustments(self):
        p = evaluate.Protocol("calibration", "original")
        self.assertFalse(set(p.INITS) & set(study.INITS))
        self.assertEqual(p.INITS, tuple(range(920, 932)))
        self.assertEqual(p.allocation, (920, 144000, 9219))
        cfg = evaluate.settings("decisions", p)
        self.assertEqual(np.array(cfg["seeds"]).ravel().tolist(), list(range(144000, 144096)))
        self.assertEqual(len(cfg["observers"]), 14)
        self.assertEqual(len(p.PRIMARY), 7)
        with self.assertRaises(ValueError):
            evaluate.settings("bridge", p)
        sample = results.resample(p.INITS, p.allocation[2])
        good = results.estimate([-0.02] * 12, sample)
        bad = results.estimate([0.01] * 12, sample)
        pairs = dict.fromkeys(results.comparisons(p), bad)
        for k, r in results.RECOVERY.items():
            pairs[k, r] = good
        tests = results.correction_checks(pairs)
        self.assertTrue(all(v["passed"] for v in tests["recovery"].values()))
        self.assertTrue(all(not v["passed"] for v in tests["replacement"].values()))
        self.assertTrue(all(v["holm"] == 4 / 4096 for v in tests["recovery"].values()))

    def test_sensor_study_separates_locations_and_capacity(self):
        p = evaluate.Protocol("sensors", "original")
        self.assertEqual(p.allocation, (940, 148000, 9409))
        self.assertEqual(len(p.PRIMARY), 8)
        cfg = evaluate.settings("decisions", p)
        self.assertEqual(cfg["observers"], tuple(p.CASES))
        self.assertEqual(np.array(cfg["seeds"]).ravel().tolist(), list(range(148000, 148096)))
        draws = results.resample(p.INITS, p.allocation[2])
        good = results.estimate([-0.01] * 12, draws)
        flat = results.estimate([0] * 12, draws)
        pairs = dict.fromkeys(results.comparisons(p), good)
        self.assertEqual(len(pairs), len(list(results.comparisons(p))))
        pairs["prior-pool", "prior-local"] = flat
        checks = results.choice_checks(pairs, p)
        self.assertEqual(set(checks), {"prior-cross", "prior-pool", "fit-cross"})
        self.assertTrue(checks["prior-pool"]["primary"])
        self.assertFalse(checks["prior-pool"]["attributed"])
        self.assertTrue(checks["fit-cross"]["attributed"])
        for k, r in p.recipes.items():
            self.assertEqual(r[:3], model.CASES["original"][:3])
            self.assertEqual(r.parameters, 4073 if k == "original" else 4649)

    def test_sensor_selection_requires_both_weighting_controls(self):
        p = evaluate.Protocol("selection", "original")
        self.assertEqual(p.allocation, (960, 152000, 9619))
        cfg = evaluate.settings("decisions", p)
        self.assertEqual(len(p.PRIMARY), 10)
        self.assertEqual(len(cfg["observers"]), 13)
        self.assertEqual(np.array(cfg["seeds"]).ravel().tolist(), list(range(152000, 152096)))
        draws = results.resample(p.INITS, p.allocation[2])
        good = results.estimate([-0.01] * 12, draws)
        flat = results.estimate([0] * 12, draws)
        pairs = dict.fromkeys(results.comparisons(p), good)
        self.assertEqual(len(pairs), 18)
        pairs["prior-select", "prior-uniform"] = flat
        pairs["fit-select", "fit-self"] = flat
        checks = results.choice_checks(pairs, p)
        self.assertTrue(all(c["primary"] for c in checks.values()))
        self.assertEqual([k for k, c in checks.items() if c["attributed"]], ["select"])
        self.assertEqual(set(evaluate.diagnostic_copies(p).values()), set(checks))

    def test_replication_keeps_extra_choices_and_drivers_separate(self):
        p = evaluate.Protocol("replication", "original")
        self.assertEqual(p.allocation, (980, 156000, 9817))
        self.assertEqual(tuple(p.CASES), ("original", "fit-local", "fit-cross"))
        self.assertEqual(p.recipes, {k: model.INTERACTIONS[k] for k in p.CASES})
        main, held = [evaluate.settings(phase, p) for phase in ("decisions", "transfer")]
        self.assertEqual(main["bodies"] + held["bodies"], p.BODIES)
        self.assertEqual(held["bodies"], ("tray", "crane", "tanks", "wheel"))
        self.assertEqual(main["seeds"], held["seeds"])
        self.assertEqual(len(held["bodies"]) * np.size(held["seeds"]) * len(held["checks"]) * len(held["delays"]), 6144)
        self.assertEqual(len(set(p.audits.values())), 2)
        with self.assertRaises(ValueError):
            evaluate.settings("transfer", evaluate.PROTOCOL)
        draws = results.resample(p.INITS, p.allocation[2])
        good = results.estimate([-0.01] * 10 + [0.01] * 2, draws)
        checks = results.choice_checks(dict.fromkeys(results.comparisons(p), good), p)
        self.assertTrue(checks["fit-cross"]["attributed"])
        self.assertEqual(checks["fit-cross"]["holm"], good["p"])

    def test_complete_factorial_and_contrasts(self):
        all_settings = set(product((0.01, 0.001), (False, True), (False, True)))
        self.assertEqual({model.CASES[k][:3] for k in model.ADAPTATION}, all_settings)
        contrasts = list(results.comparisons())
        self.assertEqual(len(set(contrasts)), len(contrasts))
        for factor, pairs in results.factors():
            self.assertEqual({k for pair in pairs for k in pair}, set(model.ADAPTATION))
            for a, b in pairs:
                self.assertIn((a, b), contrasts)
                x, y = model.CASES[a], model.CASES[b]
                self.assertEqual(x._replace(**{factor: getattr(y, factor)}), y)
                self.assertNotEqual(x, y)
        for case in ("cross", "matched-cross"):
            local = case.replace("cross", "local")
            self.assertIn((case, local), contrasts)
            self.assertEqual(model.CASES[case]._replace(features="local"), model.CASES[local])

    def test_sign_test_and_holm_family(self):
        self.assertEqual(results.sign_test(0, 0), 1)
        self.assertEqual(results.sign_test(10, 2), 79 / 4096)
        self.assertEqual(results.sign_test(10, 0), 1 / 1024)
        for value in results.holm({"x": 0.08, "y": 0.04, "z": 0.039}).values():
            self.assertAlmostEqual(value, 0.117)
        self.assertEqual(results.holm({"x": 1, "y": 0.01, "z": 0.02}), {"x": 1, "y": 0.03, "z": 0.04})
        with self.assertRaises(ValueError):
            results.holm({"x": -0.1})

    def test_bootstrap_whole_fits_excludes_ties_only_in_sign_test(self):
        draws = results.resample()
        self.assertEqual(draws.shape, (20000, 12))
        row = results.estimate([-1] * 10 + [0] * 2, draws)
        self.assertEqual(row["lower"], 10)
        self.assertEqual(row["p"], 1 / 1024)
        self.assertAlmostEqual(row["delta"], -10 / 12)
        self.assertEqual((row["low"], row["high"]), (-1, -7 / 12))
        with self.assertRaises(ValueError):
            results.estimate([0] * 10752, draws)
        with self.assertRaises(ValueError):
            results.estimate([0] * 11 + [np.nan], draws)

    def test_credit_requires_a_matched_control_and_correction(self):
        draws = results.resample()
        strong = results.estimate([-1] * 12, draws)
        tied = results.estimate([0] * 12, draws)
        marginal = results.estimate([-1] * 10 + [0.01] * 2, draws)
        contrasts = dict.fromkeys(results.comparisons(), marginal)
        self.assertTrue(results.reliable(marginal))
        self.assertTrue(all(not r["primary"] for r in results.criteria(contrasts).values()))
        contrasts["matched", "original"] = strong
        contrasts["cross", "local"] = tied
        contrasts["matched-cross", "matched"] = tied
        checks = results.criteria(contrasts)
        self.assertTrue(all(r["primary"] for r in checks.values()))
        self.assertTrue(checks["matched"]["attributed"])
        self.assertFalse(checks["cross"]["attributed"])
        self.assertFalse(checks["matched-cross"]["attributed"])

    def test_remove_each_body_and_keep_separate_old_driver(self):
        for phase in ("decisions", "bridge"):
            cfg = evaluate.settings(phase)
            shape = tuple(len(cfg[k]) for k in ("models", "inits", "bodies", "delays", "checks"))
            data = {k: np.zeros(shape) for k in audit.COMMON}
            data.update({k: np.zeros((*shape, len(cfg["observers"]))) for k in audit.SCORES})
            x = data["menu_regret"]
            x[..., cfg["observers"].index("cross")] = 0.1
            base = "original" if phase == "decisions" else evaluate.NEW_DRIVER
            x[:, :, 0, ..., cfg["observers"].index(base)] = 1
            m = results.decisions((cfg, data), results.resample())
            row = m["contrasts"]["cross", "original"]
            self.assertTrue(results.reliable(row))
            self.assertAlmostEqual(row["omitting"][cfg["bodies"][0]], 0.1)
            if phase == "bridge":
                self.assertAlmostEqual(m["contrasts"]["cross", "old"]["delta"], 0.1)
                self.assertFalse(m["tests"])
