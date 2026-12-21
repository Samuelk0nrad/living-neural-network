"""Verify that the generated probe uses the same trained files as transfer."""

import json
from itertools import product
from unittest import TestCase

from lab.continual.attention import command_study
from lab.continual.decisions import generated, stage_results, stages
from lab.tests.test_decision_stages import fresh, mock_stages


class GeneratedWorldTests(TestCase):
    def test_external_seed_allocation_and_matching_world_outcomes(self):
        p = stages.Protocol("menus", "pairs-medium-signed", True)
        base = fresh(p.original)
        additional = mock_stages(p, base)
        samples = json.loads(command_study.SOURCE.read_text())["runs"]
        refs = {(r["case"], r["init"]): r["sha256"] for r in [*base["runs"], *additional["runs"]]}
        refs.update({("world", r["init"]): r["sha256"] for r in additional["training"] if r["role"] == "world"})
        rows = []
        for case, i in product(generated.CASES, p.INITS):
            example = samples[p.INITS.index(i) % 6]
            rows.append(
                {
                    "case": case,
                    "init": i,
                    "seed": generated.seed(i),
                    "sha256": refs[case, i],
                    "rows": example["rows"],
                    "summary": example["summary"],
                }
            )
        settings = json.loads(json.dumps(command_study.settings(generated.CASES)))
        raw = {**settings, "inits": list(p.INITS), "chosen": p.chosen, "runs": rows}
        self.assertEqual([generated.seed(i) for i in p.INITS], list(range(112000, 112012)))
        summary = stage_results.summarize(additional, base, p)
        values = generated.validate(raw, p, base, additional)
        self.assertIn("12,288", generated.report(values, summary))
        for change in (
            {"seed": 112012},
            {"sha256": "9" * 64},
            {"rows": samples[1]["rows"], "summary": samples[1]["summary"]},
        ):
            bad = {**raw, "runs": [{**rows[0], **change}, *rows[1:]]}
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                generated.validate(bad, p, base, additional)
