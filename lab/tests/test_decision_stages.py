"""Audit staged comparisons without opening the real reserved results or starting training."""

import hashlib
import json
from itertools import product
from unittest import TestCase

import numpy as np

from lab.continual.decisions import audit, stages
from lab.continual.decisions import stage_results as results
from lab.tests.test_decision_study import fresh


def mock_stages(p, base):
    raw = fresh(p)
    raw["runs"] = [r for r in raw["runs"] if r["case"] in stages.PARENTS]
    example = {r["init"]: r for r in base["training"] if r["role"] == "candidate"}
    records = []
    hashes = {}
    kind, model, _ = p.gpu["candidate"]
    for role, i in product(stages.ROLES, p.INITS):
        digest = hashlib.sha256(f"{role}-{i}".encode()).hexdigest()
        parent = stages.PARENTS.get(role)
        seed = stages.new_seed(i) if role in stages.NEW else i
        pool = hashlib.sha256(f"goal-pool-{seed}".encode()).hexdigest() if role in stages.NEW else example[i]["data"]
        metadata = stages.metadata(
            role, kind, results.schedules(seed)[int(role not in stages.FIRST)], hashes[parent, i] if parent else None
        )
        timing = {
            "case": model,
            "init": i,
            "sha256": digest,
            "setup_s": 1,
            "train_s": 10,
            "peak_bytes": 100,
            "device": "gpu",
            "torch": "torch",
            "cuda": "cuda",
        }
        records.append(
            dict(example[i], **metadata, time=timing, sha256=digest, role=role, updates=4096, data_seed=seed, data=pool)
        )
        hashes[role, i] = digest
    raw["training"] = records
    return raw


def fake_probes(phase, p, new, base):
    model = p.gpu["candidate"][1]
    cfg = audit.settings(phase, p)
    weights = {(r["role"], r["init"]): r["sha256"] for r in [*new["training"], *base["training"]]}
    records = []
    drivers = {r["init"]: r for r in base["runs"] if r["case"] == "control"}
    for m, i, body in audit.keys(cfg):
        assert m == model
        sha = {}
        for k in cfg["observers"]:
            key = {"original": "control", "fixed8": "cpu", "adaptive": "cpu", p.gpu["candidate"][0]: "candidate"}.get(
                k, k
            )
            sha[k] = weights[key, i]
        rows = []
        for field in ("trials", "delayed"):
            digest = audit.fingerprint([v for v in drivers[i][field] if v["body"] == body])
            common = np.zeros((len(audit.CHECKS), len(audit.COMMON))).tolist()
            scores = np.zeros((len(audit.CHECKS), len(sha), len(audit.SCORES))).tolist()
            rows.append([digest, common, scores])
        records.append(
            {
                "phase": phase,
                "model": model,
                "init": i,
                "body": body,
                "seeds": list(p.seeds(i)),
                "sha256": sha,
                "rows": rows,
            }
        )
    return json.loads(json.dumps({**cfg, "runs": records}))


class TestStageControls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = stages.Protocol("menus", "soft-small-signed", False)
        cls.base = fresh(cls.p.original)
        cls.raw = mock_stages(cls.p, cls.base)

    def test_exact_parent_and_schedule_required_even_if_reward_results_match(self):
        for role, field, replacement in (
            ("world", "method", "soft"),
            ("physics", "parent", "f" * 64),
            ("physics", "weighting", [0.02, 0.045]),
            ("physics", "reward_input", "measured"),
            ("physicszero", "parent", None),
            ("restart", "parent", "e" * 64),
            ("cold", "phase", 1),
            ("cold", "schedule", "a" * 64),
            ("cold", "data", "d" * 64),
            ("jointfirst", "updates", 8192),
            ("jointfirst", "losses", [1.0] * 7 + [1.01]),
            ("reuse", "data", self.raw["training"][0]["data"]),
            ("reusejoint", "data_seed", 800),
            ("reusejoint", "parent", self.raw["training"][0]["sha256"]),
            ("reusestart", "schedule", results.schedules(800)[1]),
            ("reusestart", "data", "c" * 64),
        ):
            i = stages.ROLES.index(role) * 12
            records = self.raw["training"].copy()
            records[i] = {**records[i], field: replacement}
            with self.subTest(role=role, field=field), self.assertRaises(ValueError):
                results.validate({**self.raw, "training": records}, self.base, self.p)
        shortened = {**self.raw, "runs": self.raw["runs"][:-1]}
        with self.assertRaises(ValueError):
            results.validate(shortened, self.base, self.p)
        parsed = results.summarize(self.raw, self.base, self.p)
        self.assertIn("Physics first did not pass", results.report(parsed, self.p))
        self.assertEqual(parsed["train_seconds"]["physics"], 20)
        self.assertEqual(parsed["train_seconds"]["cold"], 10)
        self.assertEqual(list(parsed["checks"]), list(results.DISPLAY))
        self.assertAlmostEqual(parsed["comparisons"]["candidate"]["main"]["gain"], -0.1)
        self.assertEqual(parsed["comparisons"]["restart"]["main"]["gain"], 0)

    def test_sensitivity_excludes_exactly_one_body_per_row(self):
        comparison = results.summarize(self.raw, self.base, self.p)
        rows = comparison["comparisons"]["cold"]
        rows["delayed_polar"]["by_init"] = {str(i): 0.7 for i in self.p.INITS}
        rows["delayed"]["gain"] = 0.1
        table = results.sensitivity(comparison, self.p, "cold")
        self.assertIn("| Telescoping arm | +0.70000 | +0.00000 | [+0.00000, +0.00000] | 0 |", table)
        self.assertIn("| Rover | +0.00000 | +0.11667 | [+0.11667, +0.11667] | 12 |", table)

    def test_shared_driver_and_joint_forecasts_must_match(self):
        raw = fake_probes("stages", self.p, self.raw, self.base)
        original = fake_probes("fresh", self.p.original, self.raw, self.base)

        def observations():
            return results.observations(self.raw, self.base, self.p, raw, original)

        report = results.decision_report(observations())
        self.assertIn("10,752", report)
        self.assertIn("Before goal training", report)
        separate = results.summarize(self.raw, self.base, self.p, separate=True)
        self.assertEqual(list(separate["checks"]), list(results.REUSE))
        self.assertIn("Reuse physics did not pass", results.reuse_report(separate, observations(), self.p))
        self.assertEqual([stages.new_seed(i) for i in self.p.INITS], list(range(130000, 130012)))
        raw["runs"][0]["rows"][0][2][0][1][audit.SCORES.index("motion_mse")] = 0.1
        with self.assertRaisesRegex(AssertionError, "shared observers"):
            observations()
