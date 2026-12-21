"""Audit nested synthetic examples and the original minibatch order without fitting weights."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import core, latency_training, rank_training, reached_branches
from lab.continual.attention import scale_data, streams
from lab.continual.data import SHAPES


class ScaleDataTests(unittest.TestCase):
    def assert_identical(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
            self.assertTrue(a.tobytes() == b.tobytes())

    def test_one_block_reproduces_the_original_fit_for_every_layout(self):
        for layout, (sensors, motors) in enumerate(SHAPES):
            original = reached_branches.labelled(
                341,
                layout,
                1024,
                8,
                variant="future",
                ticks=4,
                delay_ticks=latency_training.delays(341, layout, 1024, "ends"),
            )
            expected = rank_training.pack_branches(*original, 8, zero=True)
            actual = scale_data.dataset(341, layout, 1)
            self.assert_identical(actual, expected)
            self.assertEqual(actual[0].shape, (8192, 9, 2 * sensors + motors + 2))
            self.assertEqual(actual[1].shape, (8192, 2, motors))
            self.assertEqual(actual[2].shape, (8192, 2, 2, sensors + 1))

    def test_nested_blocks_resume_exactly_and_have_distinct_commands(self):
        init, layout, history = 6, 0, 5
        full = scale_data.dataset(init, layout, 4, history)
        prefix = scale_data.dataset(init, layout, 2, history)
        self.assert_identical(prefix, (column[:16384] for column in full))
        pieces = scale_data.blocks(init, layout, start=2, count=2, history=history)
        for block, arrays in enumerate(pieces, start=2):
            rows = slice(block * 8192, (block + 1) * 8192)
            self.assert_identical(arrays, (column[rows] for column in full))
            raw = streams.labelled(scale_data.block_seed(init, block), layout, 1024, 32)
            self.assert_identical(arrays, streams.pack(raw, history))
        self.assertEqual(len(np.unique(full[1][:, 0, 0])), 32768)
        self.assertFalse(full[1][:, 1].any())

    def test_addressed_seeds_and_timing_balance_for_all_32_blocks(self):
        seeds = set()
        for init in (0, 340, 341):
            self.assertEqual(scale_data.block_seed(init, 0), init)
            for block in range(32):
                seed = scale_data.block_seed(init, block)
                self.assertNotIn(seed, seeds)
                seeds.add(seed)
                self.assertEqual(seed, scale_data.block_seed(np.int64(init), np.int64(block)))
                for layout in range(4):
                    delays = latency_training.delays(seed, layout, 1024, "ends").reshape(4, 256)
                    self.assertTrue(np.all((delays == 0).sum(axis=1) == 128))
                    self.assertTrue(np.all((delays == 2).sum(axis=1) == 128))

    def test_schedule_matches_every_core_train_index_even_for_partial_batches(self):
        class Audit:
            def __init__(inner, iterator):
                inner.iterator = iterator
                inner.steps = 0

            def update(inner, layouts, rows, unused):
                layout, indices = next(inner.iterator)
                self.assertTrue(np.all(layouts == layout))
                self.assertTrue(np.array_equal(rows, indices))
                inner.steps += 1

        for count, passes, batch in ((1, 8, 32), (2, 3, 257), (4, 1, 40000)):
            n = count * 8192
            data = [(np.full(n, layout), np.arange(n), np.zeros(n)) for layout in range(4)]
            expected = scale_data.schedule(12, count, passes, batch)

            with patch.object(core, "Adam", return_value=Audit(expected)):
                steps = core.train(None, data, 12, epochs=passes, batch=batch)
            self.assertEqual(steps, passes * 4 * ((n + batch - 1) // batch))
            self.assertIsNone(next(expected, None))

    def test_larger_schedules_use_every_pair_once_per_pass(self):
        for factor in (4, 8, 16, 32):
            seen = np.zeros((4, factor * 8192), dtype=np.int32)
            for layout, rows in scale_data.schedule(731, factor, 1, 512):
                self.assertEqual(rows.shape, (512,))
                np.add.at(seen[layout], rows, 1)
            self.assertTrue(np.all(seen == 1))

    def test_invalid_inputs(self):
        for init, layout, start, count, history in (
            (-1, 0, 0, 1, 8),
            (0, 4, 0, 1, 8),
            (0, 0, -1, 1, 8),
            (0, 0, 0, 0, 8),
            (0, 0, 0, 1, True),
        ):
            with self.assertRaises(ValueError):
                next(scale_data.blocks(init, layout, start=start, count=count, history=history))
        for args in ((1, 0, 1, 1), (2, 1, -1, 1), (3, 1, 1, 2.5), (True, 1, 1, 1)):
            with self.assertRaises(ValueError):
                next(scale_data.schedule(*args))
