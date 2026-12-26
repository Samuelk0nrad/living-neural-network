"""Public cold launches, motor-axis statistics and the mean-command intervention."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import hover_check as hover
from lab.continual.loop import policy

if __package__ or not Path(__file__).with_name("motor_diversity.py").is_file():
    from lab.continual.loop import motor_diversity as md
else:  # Also runnable directly alongside the staged diagnostic.
    import motor_diversity as md

START = 2330000


def example(*, zero=False):
    rng = np.random.default_rng(59123)
    arrays = [rng.normal(0, 0.2, shape).astype(np.float32) for shape in ((4, 14), 4, (8, 2), 8)]
    return policy.Weights(*(np.zeros_like(x) if zero else x for x in arrays))


class EnergyTests(unittest.TestCase):
    def test_pooled_ratio_is_energy_weighted_and_zero_is_defined(self):
        x = np.array([[1, 1, 1, 1], [0.5, -0.5, 0.5, -0.5]])
        entries = md._energy(x, 1)
        result = md._metrics(entries.sum(0))
        self.assertEqual(
            result,
            {"centered_energy": 1, "common_energy": 4, "total_energy": 5, "share": 0.2, "count": 8, "mean_abs": 0.75},
        )
        np.testing.assert_array_equal(entries, md._energy(x[:, [2, 1, 3, 0]], 1))
        rows = [dict.fromkeys(md.SIGNALS, md._metrics(row)) for row in entries]
        self.assertEqual(md._pool(rows)["command"], result)
        self.assertIsNone(md._pool([]))
        self.assertEqual(md._metrics(md._energy(np.zeros_like(x), 1).sum(0))["share"], 0)

    def test_hidden_state_centered_per_sensor_feature_and_life(self):
        h = np.ones((2, 3, 4, 2))
        h[0, 0] *= -1
        h[0, 1, :, 0] = 0
        h[1, :, 1::2] *= -1
        a, b = md._energy(h, 2)
        self.assertEqual(md._metrics(a)["share"], 0)
        self.assertEqual(md._metrics(b)["share"], 1)
        self.assertEqual(md._metrics(b)["count"], 24)

    def test_matched_time_uses_complete_holds_and_no_empty_votes(self):
        signal = md._energy(np.ones((100, 4)), 1)
        windows = md._windows(dict.fromkeys(md.SIGNALS, signal), 39)
        self.assertEqual(windows["0-1"]["command"]["count"], 100)
        self.assertEqual(windows["1-2"]["command"]["count"], 56)
        self.assertIsNone(windows["2-4"])


class PublicVisitTests(unittest.TestCase):
    def test_motion_filter_preserves_signed_and_shuffled_wires_and_physics(self):
        full, motion = hover._Hover(START), md._Launch(START, 12)
        keep = full._order < 12
        self.assertFalse(np.array_equal(keep, np.arange(38) < 12))
        rng = np.random.default_rng(START)
        for _ in range(5):
            np.testing.assert_array_equal(motion.observation, full.observation[keep])
            command = rng.uniform(-1, 1, 4)
            with patch.object(full._world, "step", wraps=full._world.step) as step:
                self.assertEqual(full.apply(command), motion.apply(command))
            actual = step.call_args.args[0]["rotors"]
            np.testing.assert_array_equal(np.sort(motion.rotors[-1]), np.sort(actual))

    def test_ordinary_arm_reproduces_native_observer_with_odd_last_call(self):
        net, seeds = example(), (START + 1, START)
        visits = hover.evaluate(net, seeds, 40, seconds=5)
        pairs = md.evaluate(net, iter(seeds), 40)
        self.assertEqual([p["seed"] for p in pairs], list(seeds))
        for expected, pair in zip(visits, pairs, strict=True):
            for key, value in expected.items():
                if key not in ("seed", "delay_ms", "seconds"):
                    self.assertEqual(pair["ordinary"][key], value)
            for k, delta in pair["tied_minus_ordinary"].items():
                self.assertEqual(delta, pair["tied"][k] - pair["ordinary"][k])
            for w, packets in (("0-1", 25), ("1-2", 25), ("2-4", 50)):
                signal = pair["ordinary"]["windows"][w]
                self.assertEqual(signal["command"]["count"], 4 * packets)
                self.assertEqual(signal["state"]["count"], 38 * 4 * net.width * packets)
                self.assertEqual(pair["tied"]["windows"][w]["command"]["share"], 0)
            self.assertGreater(pair["tied"]["windows"]["0-1"]["rotor"]["share"], 0)
            self.assertGreater(pair["tied"]["windows"]["0-1"]["state"]["share"], 0)

    def test_mean_is_sent_and_remembered_on_both_clock_phases_even_after_four_seconds(self):
        advance, motor, apply = policy.Weights.advance, policy.Weights.motor, md._Launch.apply
        proposals, history, delivered = [], [], []

        def observe_history(net, h, x, dx, reward, dr, u, *args, **kwargs):
            history.append(u[0].copy())
            return advance(net, h, x, dx, reward, dr, u, *args, **kwargs)

        def observe_proposal(net, out):
            u = motor(net, out)
            proposals.append(u[0].copy())
            return u

        def observe_delivery(body, command):
            delivered.append(command.copy())
            return apply(body, command)

        for delay in (0, 40):
            proposals.clear()
            history.clear()
            delivered.clear()
            with (
                patch.object(policy.Weights, "advance", observe_history),
                patch.object(policy.Weights, "motor", observe_proposal),
                patch.object(md._Launch, "apply", observe_delivery),
            ):
                list(md._run(example(), [START], delay, 5, 12, True))
            self.assertEqual(len(proposals), 125)
            self.assertGreater(np.ptp(proposals, axis=1).min(), 0)
            sent = np.broadcast_to(np.mean(proposals, axis=1, keepdims=True), (125, 4))
            previous = np.vstack((np.zeros(4), sent[:-1]))
            np.testing.assert_array_equal(history, previous)
            np.testing.assert_array_equal(delivered, previous if delay else sent)


class CommandLineTests(unittest.TestCase):
    def zero_checkpoint(self):
        root = self.enterContext(TemporaryDirectory())
        path = Path(root) / "arbitrary.npz"
        names = ("mix.weight", "mix.bias", "read.weight", "read.bias")
        arrays = dict(zip(names, example(zero=True).arrays, strict=True))
        np.savez(path, meta=json.dumps({"recipe": {"width": 2}}), **arrays)
        return path

    def test_real_npz_cli_zero_policy_and_full_visits_through_relaunch(self):
        path = self.zero_checkpoint()
        output = io.StringIO()
        with redirect_stdout(output):
            md.main([str(path), "--start", str(START), "--n", "1", "--sensors", "12", "38", "--delay", "0"])
        rows = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([r["sensors"] for r in rows], [12, 38])
        for record in rows:
            self.assertEqual(record["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            (pair,) = record["pairs"]
            self.assertEqual(pair["ordinary"], pair["tied"])
            self.assertEqual(pair["ordinary"]["first_s"], 2.0)
            self.assertFalse(pair["ordinary"]["clear_2s"])
            self.assertGreaterEqual(pair["ordinary"]["crashes"], 1)
            self.assertIsNone(record["summary"]["ordinary"]["matched"]["2-4"])
            self.assertEqual(pair["ordinary"]["windows"]["2-4"]["command"]["count"], 200)
            self.assertEqual(pair["ordinary"]["windows"]["2-4"]["state"]["share"], 0)
            self.assertTrue(all(v == 0 for v in pair["tied_minus_ordinary"].values()))

    def test_twenty_second_summary_uses_full_horizon(self):
        path = self.zero_checkpoint()
        output = io.StringIO()
        with redirect_stdout(output):
            md.main([str(path), "--seconds", "20", "--delay", "40", "--summary-only"])
        record = json.loads(output.getvalue())
        self.assertNotIn("pairs", record)
        self.assertEqual(record["seconds"], 20)
        self.assertEqual(record["delay_ms"], 40)
        self.assertEqual(record["summary"]["pairs"], 1)
        self.assertGreater(record["summary"]["ordinary"]["crashes"], 2)
        self.assertNotEqual(record["summary"]["ordinary"]["reward"], record["summary"]["ordinary"]["reward_5s"])

    def test_reject_invalid_protocol_before_loading(self):
        for seeds in (None, (), (1, 1), (-1,), (True,), (1.0,)):
            with self.assertRaises(ValueError):
                md.evaluate("missing.npz", seeds)
        for kw in ({"delay": True}, {"delay": 20}, {"seconds": 4}, {"sensors": 13}):
            with self.assertRaises(ValueError):
                md.evaluate("missing.npz", [1], **kw)
        for key, value in (("--start", "-1"), ("--n", "0"), ("--delay", "1"), ("--sensors", "4")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                md.main(["missing.npz", key, value])


if __name__ == "__main__":
    unittest.main()
