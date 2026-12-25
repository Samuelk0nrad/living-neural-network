"""State-only interventions must keep all external information and timing paired."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, policy, report, streaming
from lab.continual.loop import history_probe as p


def example():
    rng = np.random.default_rng(63901231)
    d = 8

    def draw(*shape):
        return rng.uniform(-0.45, 0.45, shape).astype(np.float32)

    return policy.Weights(draw(d * 2, 3 * d + 8), draw(2 * d), draw(8, d), draw(8), attention=True, change=40.0)


class State(TestCase):
    def test_receipt_reconstruction_and_noop_continuation(self):
        net = example()
        seeds = [63901238, 63901239]
        with patch.object(p, "TIMES", (32, 91)), patch.object(p, "FOLLOW", 44), patch.object(p.visits, "LENGTH", 140):
            for name, delay in (("polar", 0), ("cartpole", 40)):
                trace = p.visits.Trace()
                _, calls = streaming.rollout(net, name, seeds, delay, length=140, trace=trace)
                packed = np.packbits(calls == 2, axis=0, bitorder="little")
                args = (net, name, seeds, delay, packed, np.frombuffer(trace.digest.digest(), dtype=np.uint8))
                v, h = p.visit(args)
                self.assertEqual(v.shape, (2, 3, 2, 5))
                np.testing.assert_array_equal(v[0, 0], v[0, 2])
                np.testing.assert_array_equal(h[0, 0], h[0, 2])
                self.assertFalse(np.array_equal(h[0, 0], h[0, 1]))
                wrong = packed.copy()
                wrong[1, 0] ^= 1
                with self.assertRaisesRegex(ValueError, "requests"):
                    p.visit((*args[:-2], wrong, args[-1]))
                with self.assertRaisesRegex(ValueError, "archive"):
                    p.visit((*args[:-1], np.zeros(32, dtype=np.uint8)))

    def test_changing_only_h_retains_both_random_streams_and_queue(self):
        state = p.Running(example(), "arm", [63911238, 63911239], 40)
        for _ in range(53):
            state.step()
        a = state.driver.agent
        fresh = state.fork(np.zeros_like(a.h))
        clone = state.fork(a.h)
        b = fresh.driver.agent
        self.assertIsNot(a, b)
        self.assertIs(a.net, b.net)
        self.assertTrue(a.h.any())
        self.assertFalse(b.h.any())
        self.assertFalse(np.shares_memory(a.h, b.h))
        for k in ("x", "r", "u", "noise", "out", "calls"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        for k in ("pending", "feedback"):
            np.testing.assert_array_equal(getattr(fresh, k), getattr(state, k))
        np.testing.assert_array_equal(state.driver.elapsed, fresh.driver.elapsed)
        for _ in range(7):
            orig = state.step()
            other = clone.step()
            fresh.step()
            for u, v in zip(orig, other, strict=True):
                np.testing.assert_array_equal(u, v)
            np.testing.assert_array_equal(a.noise, b.noise)
            self.assertEqual([r.bit_generator.state for r in a.clock], [r.bit_generator.state for r in b.clock])

    def test_only_new_crashes_are_counted(self):
        state = p.Running(example(), "cartpole", [63911021, 63911022], 40)
        for _ in range(250):
            state.step()
        before = state.crashes()
        self.assertGreater(before.sum(), 0)
        with patch.object(p, "FOLLOW", 48):
            v, h = p.continuation(state, state.driver.agent.h)
            np.testing.assert_array_equal(state.crashes(), before)
            for _ in range(48):
                state.step()
            np.testing.assert_array_equal(v[:, -1], state.crashes() - before)
            self.assertEqual(h.shape, (32,))

    def test_equal_block_weight_and_paired_signs(self):
        shape = (len(archive.BODIES), 2, 4, 3, 8)
        x = np.zeros((*shape, len(p.FIELDS)))
        digests = np.ones((*shape[:-1], 32), dtype=np.uint8)
        x[:7, :, 1:, 2, :, 1] = 0.17
        x[7:, :, 1:, 2, :, 1] = -0.08
        p.check(x, digests)
        v = np.stack([x] * 8)
        v[0, ..., 1] *= -1
        rows = p.describe(v)
        self.assertAlmostEqual(rows["main"]["recent"]["mean"][-1], 0.17 * 0.75)
        self.assertAlmostEqual(rows["extra"]["recent"]["mean"][-1], -0.08 * 0.75)
        self.assertEqual(rows["main"]["recent"]["change"]["mean"][-1]["positive"], 7)
        self.assertEqual(rows["extra"]["recent"]["change"]["mean"][-1]["positive"], 1)
        self.assertEqual(rows["extra"]["recent"]["change"]["mean"][0]["positive"], 0)
        self.assertNotIn("passed", rows["extra"]["recent"]["change"]["mean"][0])
        data = {"records": {k: rows for k in p.CASES}, "age": [n * 0.08 for n in p.TIMES]}
        self.assertIn("Recent", p.results(data))
        self.assertEqual(
            report.history_chart(data)["records"]["expanded"]["main"]["recent"]["mean"], rows["main"]["recent"]["mean"]
        )
        wrong = x.copy()
        wrong[0, 0, 0, 2, 0, 1] = 0.2
        with self.assertRaisesRegex(ValueError, "beginning"):
            p.check(wrong, digests)
        wrong = digests.copy()
        wrong[0, 0, 0, 2, 3] += 1
        with self.assertRaisesRegex(ValueError, "beginning"):
            p.check(x, wrong)
        with self.assertRaisesRegex(ValueError, "Missing"):
            p.describe(v[:-1])
