"""Crossed evaluation must preserve both the network and physical-start identities."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import crossed, external


class Serial:
    map = staticmethod(map)


class Crossed(TestCase):
    def test_isolate_each_axis_and_omitted_domain(self):
        shape = len(crossed.cohort.FITS), len(external.DOMAINS), len(crossed.STARTS)
        for dim in [0, 2]:
            values = np.linspace(0, 1, shape[dim])
            gap = np.broadcast_to(values.reshape((-1, 1, 1) if dim == 0 else (1, 1, -1)), shape)
            stats = crossed.contrast(gap)
            self.assertAlmostEqual(stats["gain"], 0.5)
            fixed, free = ("start", "fit") if dim == 0 else ("fit", "start")
            np.testing.assert_allclose(stats[fixed + "_interval"], 0.5)
            np.testing.assert_allclose(stats[free + "_interval"], stats["both_interval"])
            self.assertLess(stats[free + "_interval"][0], 0.48)
            self.assertGreater(stats[free + "_interval"][1], 0.52)
        gap = np.zeros(shape)
        gap[:, 0] = 1
        stats = crossed.contrast(gap)
        self.assertAlmostEqual(stats["omit"]["acrobot"], 0)
        self.assertAlmostEqual(stats["omit"]["reacher"], 1 / (shape[1] - 1))
        with self.assertRaises(ValueError):
            crossed.contrast(gap[:, :, :-1])

    def test_collection_checks_the_same_starts_across_every_network(self):
        def episode(key, s, d, case, net):
            self.assertIn(s, crossed.STARTS)
            self.assertIn(key, external.TASKS)
            return (
                ((s - crossed.STARTS[0]) / 100, 0, 0, 1),
                external.fingerprint([s]),
                external.fingerprint([s, d if case != "idle" else 0]),
            )

        with (
            TemporaryDirectory() as temp,
            patch.object(crossed, "ROOT", Path(temp)),
            patch.object(external, "episode", side_effect=episode),
            patch.object(external, "source", return_value=(None, "fake")),
        ):
            for case, i in (("idle", 1240), ("physics", 1241)):
                crossed.collect(Serial(), case, i, resume=False, replay=False)
                crossed.collect(Serial(), case, i, resume=False, replay=True)
                rows = crossed.read(case, i)
                for j, d in product(range(len(external.TASKS)), range(2)):
                    np.testing.assert_array_equal(rows["values"][j, d, :, 0], np.arange(len(crossed.STARTS)) / 100)
                with self.assertRaises(ValueError):
                    external.check(case, i, rows)
                rows["seeds"][0] += 1
                with self.assertRaises(ValueError):
                    external.check(case, i, rows, draws=crossed.STARTS)
            with self.assertRaises(ValueError):
                crossed.path("random", 1241)
