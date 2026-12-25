"""Matched goal training, visits and contrasts use different levels of replication."""

from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    archive,
    cohort,
    guards,
    post,
    pretraining,
    tables,
    utility,
)


def raw():
    n, b, l = len(utility.CASES), len(utility.FITS), cohort.LIVES
    f = len(guards.ring.FAMILIES)
    shape = (n, b, l)
    return {
        "values": np.zeros((n, b, len(archive.BODIES), 2, l, len(archive.RESULTS))),
        "lag": np.zeros((*shape, 2, len(guards.MAIN), 4)),
        "switch": np.zeros((*shape, len(guards.motor_switch.BODIES), 4)),
        "goals": np.zeros((*shape, f, len(guards.GOALS))),
        "moving": np.zeros((*shape, 2)),
        "reversal": np.zeros((*shape, f, 2, 3)),
        "cable": np.zeros((n - 1, b, l, 2, utility.CABLES, 3)),
    }


class GoalStudy(TestCase):
    def test_isolation_and_matching(self):
        streams, starts = set(), set()
        for i in utility.FITS:
            base = utility.schedule("visible", i)
            for k, code in utility.TREATMENTS.items():
                self.assertEqual(utility.schedule(k, i), replace(base, variety=code))
                utility.schedule(k, i).shapes()
            pre = pretraining.schedule(i)
            new = {pre.stream, pre.stream + 10000000, post.schedule(i).stream, base.stream}
            self.assertEqual(len(new), 4)
            self.assertTrue(streams.isdisjoint(new))
            streams.update(new)
            cells = {s + j for s, j in product(utility.seeds(i), (0, 1000))}
            self.assertTrue(starts.isdisjoint(cells))
            starts.update(cells)
        self.assertEqual(len(starts), len(utility.FITS) * cohort.LIVES * 2)
        self.assertEqual(len(utility.FITS), len(cohort.FITS))
        self.assertTrue(set(utility.FITS).isdisjoint(cohort.FITS))
        self.assertTrue(streams.isdisjoint(range(1200, 2000)))

    def test_contrasts_and_temporal_invariants(self):
        data = raw()
        x = np.linspace(0.09, 0.2, len(utility.FITS))
        for j, k in enumerate(utility.CASES):
            z = {"rank": 0.005, "parent": 0.02, "visible": 0.03, "fixed": 0.04, "mixed": 0.07, "changing": x}[k]
            z = np.asarray(z).reshape(-1, 1, 1)
            data["reversal"][j, ..., 0, 2] = z
            data["reversal"][j, ..., 1, 2] = z * 0.25
            data["goals"][j, ..., guards.GOALS.index("reversal")] = z
            if j:
                data["cable"][j - 1, ..., 0, :, 2] = z * 0.5
        with TemporaryDirectory() as tmp, patch.object(utility, "metadata", return_value={}):
            file = Path(tmp) / "test.npz"
            archive.output(file, **data)
            r = utility.summary(file)
            expected = {
                "changing-visible": x - 0.03,
                "changing-fixed": x - 0.04,
                "changing-rank": x - 0.005,
                "mixed-visible": np.full_like(x, 0.04),
                "feedback": (x - 0.03) * 0.75,
                "cable": (x - 0.03) * 0.5,
            }
            self.assertEqual(set(r["tests"]), set(expected))
            self.assertEqual(set(r["ordinary"]), set(utility.LEARNED))
            for k, row in r["ordinary"].items():
                self.assertEqual(row["blocks"], r["records"][k]["all"]["blocks"])
                self.assertNotIn("adjusted", r["records"][k]["all"])
            for k, truth in expected.items():
                np.testing.assert_allclose(r["tests"][k]["blocks"], truth, atol=1.0e-12, rtol=0.0)
            self.assertIn(str(utility.FITS[-1]), " ".join(tables.preferences(r)))
            for key, idx in (
                ("reversal", (0, 0, 0, 0, 1, 0)),
                ("cable", (2, 1, 2, 0, 1, 0)),
                ("goals", (4, 3, 2, 1, 3)),
            ):
                old = data[key][idx]
                data[key][idx] = 0.345
                with self.assertRaisesRegex(ValueError, "unmatched"):
                    utility.validate(data)
                data[key][idx] = old

    def test_replay_scope_is_disjoint(self):
        totals = set()
        for part in ("control", "timing", "goals"):
            group = archive.trials(part)
            self.assertTrue(totals.isdisjoint(group))
            totals.update(group)
        self.assertEqual(totals, archive.trials())
        self.assertEqual(archive.trials("goals"), {"utility.npz"})
