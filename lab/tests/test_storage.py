"""The live viewer must remain identical to the unmodified benchmark learner."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lab.brains.steady import RLS, Steady
from lab.watch.archive import LifeFile
from lab.watch.session import Session
from lab.watch.storage import Blocks, LiveRLS, LiveSession, SensorCovariance, prepare


class StorageTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "Saved sessions require POSIX locks")
    def test_return_after_a_save_with_overlapping_sensors(self):
        baseline = Session("belief:inner='steady'", "tracker", 5)
        with tempfile.TemporaryDirectory() as root:
            with LifeFile("overlap", root) as slot:
                compact = LiveSession(baseline.spec, "tracker", 5, archive=slot)
                for session in (baseline, compact):
                    session.advance(12)
                    session.event("plug:ears")
                    session.advance(14)
                    session.event("fail:camera")
                    session.advance(9)
                    session.event("unplug:ears")
                    session.enter("cartpole")
                    session.advance(8)
                compact.stop()
                self.assertFalse(compact.saved["error"])
            with LifeFile("overlap", root) as slot:
                restored = LiveSession(archive=slot)
                for session in (baseline, restored):
                    session.enter("tracker")
                    session.event("heal:camera")
                    session.event("plug:ears")
                for _ in range(24):
                    baseline.tick()
                    restored.tick()
                    self.assertFalse(restored.error or baseline.error)
                    self.assertEqual(restored.valence, baseline.valence)
                    for key in baseline.commands:
                        np.testing.assert_array_equal(restored.commands[key], baseline.commands[key])
                    for key in baseline.brain.tracks:
                        a, b = baseline.brain.tracks[key], restored.brain.tracks[key]
                        np.testing.assert_array_equal(a.W, b.W)
                        ids = np.arange(a.P.shape[1])
                        np.testing.assert_array_equal(a.P, b.P[:, ids[:, None], ids[None, :]])

    def test_returning_sensor_keeps_the_cross_terms_from_every_overlap(self):
        rng = np.random.default_rng(42)
        dense = np.stack([np.eye(20)] * 4)
        compact = SensorCovariance(dense, 1., fresh=True)
        for ids in ((3, 5), (1, 5, 6), (0, 3, 7), (0, 1), (2, 3, 5, 6, 7), (0, 3, 5)):
            cols = np.asarray(ids)
            key = slice(None), cols[:, None], cols[None, :]
            np.testing.assert_array_equal(compact[key], dense[key])
            data = rng.normal(size=dense[key].shape)
            dense[key] = data
            compact[key] = data
        self.assertLess(compact.nbytes, dense.nbytes)
        cols = np.arange(20)
        key = slice(None), cols[:, None], cols[None, :]
        np.testing.assert_array_equal(compact[key], dense)

    def test_covariance_replays_partial_overlap_unplug_return_and_growth(self):
        rng = np.random.default_rng(42)
        for ridge in (0., .2):
            dense, small = [model(.9985, 3., ridge=ridge, floor=1e-4, tidy=True) for model in (RLS, LiveRLS)]
            small.dense_limit = 0
            for n in (3, 5, 5, 6, 12, 14):
                dense.grow(4, n)
                small.grow(4, n)
                for i in range(24):
                    cols = np.flatnonzero(rng.random(n) < .75)
                    if i == 23 or not len(cols):
                        cols = np.arange(n)
                    outs = np.flatnonzero(rng.random(4) < .75)
                    if not len(outs):
                        outs = np.arange(4)
                    x, target = rng.normal(size=n), rng.normal(size=4)
                    # Reading arbitrary subsets for planning may not split the blocks.
                    picks = np.flatnonzero(rng.random(n) < .7)
                    subset = np.ix_(picks, picks)
                    np.testing.assert_array_equal(small.P[subset], dense.P[subset])
                    np.testing.assert_array_equal(x @ small.P, x @ dense.P)
                    old = dense.update(x, target, cols, outs)
                    new = small.update(x, target, cols, outs)
                    np.testing.assert_array_equal(new, old)
                    np.testing.assert_array_equal(np.asarray(small.P), dense.P)
                    np.testing.assert_array_equal(small.W, dense.W)
                    np.testing.assert_array_equal(small.noise, dense.noise)
                    self.assertEqual(small.turn, dense.turn)

    def test_inactive_features_are_not_allocated_or_updated(self):
        model = LiveRLS(.999, 4., floor=.0001, tidy=True)
        model.grow(1, 20000)
        self.assertIsInstance(model.P, Blocks)
        for cols in (np.arange(100), np.arange(500, 530), np.arange(50, 130)):
            model.update(np.ones(20000), np.array([3.]), cols, np.array([0]))
        self.assertLess(model.P.nbytes, 128 * 1024)
        ids = np.array([10, 87, 510, 718])
        sample = model.P[np.ix_(ids, ids)]
        np.testing.assert_array_equal(sample, np.diag(np.diag(sample)))
        self.assertEqual(sample[3, 3], 4.)

    def test_never_compact_a_model_that_keeps_cross_links(self):
        steady = Steady(tidy=False)
        prepare(steady)
        self.assertIs(type(steady.fwd), RLS)
        self.assertIs(type(steady.val), RLS)

    def test_stacked_brain_preserves_commands_across_unequal_layouts(self):
        with patch.object(LiveRLS, "dense_limit", 0):
            dense = Session("stack", "tracker", 9)
            small = LiveSession("stack", "tracker", 9)
            for name in ("tracker", "cartpole", "tracker", "arm", "tracker"):
                for life in (dense, small):
                    if name != life.body.key:
                        life.enter(name)
                for _ in range(13):
                    dense.tick()
                    small.tick()
                    self.assertFalse(dense.error or small.error)
                    self.assertEqual(dense.valence, small.valence)
                    for a, b in ((dense.commands, small.commands), (dense.brain.prediction, small.brain.prediction)):
                        self.assertEqual((a or {}).keys(), (b or {}).keys())
                        for key in a or {}:
                            np.testing.assert_array_equal(a[key], b[key])
