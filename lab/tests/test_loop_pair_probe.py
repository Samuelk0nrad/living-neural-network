"""Offline checks for the two-joint forecasts and the evidence reader."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lab.continual.loop import frozen_probe, pretrain_probe
from lab.continual.loop import pair_probe as probe


class PairProbe(TestCase):
    def test_report_and_evidence_round_trip(self):
        for module, name in ((probe, "pair"), (pretrain_probe, "pretrain"), (frozen_probe, "frozen")):
            with self.subTest(study=name):
                data = module.summary()
                read_back = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
                report = (probe.cohort.FOLDER / f"{name}-probe.md").read_text()
                self.assertEqual(module.results(read_back), report)
                if module is probe:
                    self.assertEqual(data["both"], 1.0)
                    self.assertEqual(len(probe.validate()), len(probe.MOTORS))
                    self.assertAlmostEqual(data["models"]["longer"]["direction"], 0.9135, places=4)
                    self.assertAlmostEqual(data["models"]["finer"]["direction"], 0.64, delta=0.02)
                    self.assertEqual(
                        [(r["amplitude"], r["ms"]) for r in data["physics"]],
                        [(a, 40 * t) for a in probe.AMPLITUDES for t in probe.CLOCK],
                    )

    def test_modified_labels_and_forecasts_rejected(self):
        with TemporaryDirectory() as work, np.load(probe.path(3), allow_pickle=False) as original:
            data = dict(original)
            for key, error in (("immediate", "hand labels"), ("forecasts", "evidence digest")):
                with self.subTest(key=key):
                    changed = data[key].copy()
                    changed.flat[-1] += 0.02
                    np.savez(probe.path(3, Path(work)), **{**data, key: changed})
                    with self.assertRaisesRegex(ValueError, error):
                        probe.read(3, Path(work))

    def test_missing_layout_rejected(self):
        with TemporaryDirectory() as work, self.assertRaisesRegex(ValueError, "record set"):
            probe.validate(Path(work))
