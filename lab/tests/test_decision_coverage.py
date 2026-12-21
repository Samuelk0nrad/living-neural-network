"""The breadth comparison must preserve its paired batches and all three common observers."""

import hashlib
from unittest import TestCase

from lab.continual.decisions import additional, coverage, data, stages
from lab.tests.test_decision_stages import fake_probes, fresh


def mock_coverage(p):
    raw = fresh(p)
    raw["runs"] = [r for r in raw["runs"] if r["case"] in coverage.ALLOCATION]
    raw["training"] = [r for r in raw["training"] if r["role"] in coverage.ALLOCATION]
    for row in raw["training"]:
        i, role = row["init"], row["role"]
        size = coverage.ALLOCATION[role]
        digest = hashlib.sha256(f"{size}-data-{i}".encode()).hexdigest()
        plan = stages.fingerprint(data.schedule(i, allocation=size))
        timing = {k: row[k] for k in ("case", "init", "sha256")}
        timing.update(setup_s=1, train_s=1, peak_bytes=3, device="gpu", torch="torch", cuda="cuda")
        row.update(coverage.metadata(p, role, plan), data=digest, time=timing)
    return raw


class CoverageTests(TestCase):
    def test_schedules_generated_data_and_shared_audit_are_matched(self):
        p = coverage.Protocol("menus", "effects-small-attention", False)
        base = fresh(p.original)
        raw = mock_coverage(p)
        records = fake_probes("coverage", p, raw, base)
        baseline = fake_probes("fresh", p.original, raw, base)

        def audit():
            return additional.observations("coverage", raw, base, p, records, baseline)

        summary = coverage.compare(raw, base, p)
        self.assertIn("Seven did not pass", coverage.report(summary, audit(), p))
        for index, field, wrong in (
            (0, "method", "zero"),
            (1, "allocation", "expanded"),
            (12, "data", "e" * 64),
            (24, "schedule", "f" * 64),
            (36, "method", "pairs"),
        ):
            runs = raw["training"].copy()
            runs[index] = {**runs[index], field: wrong}
            with self.subTest(field=field), self.assertRaises(ValueError):
                coverage.validate({**raw, "training": runs}, base, p)
        records["runs"][0]["rows"][0][2][0][2][4] = 0.05
        with self.assertRaisesRegex(AssertionError, "shared observers"):
            audit()
