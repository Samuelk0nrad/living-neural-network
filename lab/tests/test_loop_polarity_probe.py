"""Public cold-launch motor readouts and controls. Archive checks require only NumPy."""

import json
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import polarity_probe as probe


class PolarityProbeTest(TestCase):
    def test_compact_scores_preserve_ties_and_reveal_body_majority_shortcut(self):
        y = np.array([[1, 1, 1, -1], [1, -1, -1, -1], [1, 1, 1, 1]])
        majority = np.repeat(y.mean(1, keepdims=True), 4, axis=1)
        np.testing.assert_equal(probe.accuracy(majority, y), [0.75, 0.75, 1])
        np.testing.assert_equal(probe.paired(majority, y), [0.5, 0.5])
        np.testing.assert_equal(probe.paired(y, y), [1, 1])
        np.testing.assert_equal(probe.paired(np.roll(y, 1, axis=1), y), [1 / 3, 1 / 3])
        v = np.array([[0, -0.5, 0.5, 1], [0.9, -1, -1, 0], [1, 0.1, 0.5, 0]])
        encoded = probe.encode(v)
        np.testing.assert_equal(np.sign(encoded), np.sign(v))
        np.testing.assert_equal(probe.paired(encoded, y), probe.paired(v, y))
        with self.assertRaises(ValueError):
            probe.encode(v * np.nan)

    def test_shared_fit_never_uses_test_labels_or_cross_life_normalization(self):
        rng = np.random.default_rng(5011701)
        x = rng.normal(size=(20, 4, 6))
        y = np.sign(x[..., 0] - x[..., 2])
        trained = probe.fit(x, y)
        test = rng.normal(size=(10, 4, 6))
        original = trained(test)
        np.testing.assert_allclose(trained(test[:1]), original[:1])
        np.testing.assert_allclose(trained(np.roll(test, 1, axis=1)), np.roll(original, 1, axis=1))
        np.testing.assert_allclose(trained(x).mean(), y.mean())

        # Only the fitting labels are permitted in either fitted map.
        def features():
            return {k + "_" + c: x for k in ("normal", "donor") for cols in probe.HEADS.values() for c in cols}

        train = dict(features(), labels=y)
        test = dict(features(), labels=-y, ids=y, normal_true_flow=y, lag=y, active=y, first_correct=y, lag_guess=y)
        for k in ("normal", "donor"):
            for field in ("command", "predicted_flow", "cos"):
                test[k + "_" + field] = y
        with patch.object(probe, "fit", wraps=probe.fit) as spy:
            probe.decode(train, test)
        perm = np.random.default_rng(5011399).permutation(len(y))
        for i, call in enumerate(spy.call_args_list):
            np.testing.assert_equal(call.args[1], y if i % 2 == 0 else y[perm])

    def test_archive_rejects_split_overlap_bad_hash_wiring_and_queued_effects(self):
        with np.load(probe.RESULT, allow_pickle=False) as archive:
            data = dict(archive)
        cfg = probe.validate(data)
        self.assertTrue(set(cfg["fit"]).isdisjoint(cfg["test"]))
        self.assertEqual(len(list(probe.summary(data))), 440)
        for field, value in (("test", cfg["fit"]), ("sha256", ["wrong"] * len(cfg["cases"]))):
            with self.assertRaises(ValueError):
                probe.validate(dict(data, protocol=json.dumps({**cfg, field: value})))
        bad = data["labels"].copy()
        bad[0, 0] *= -1
        with self.assertRaises(ValueError):
            probe.validate(dict(data, labels=bad))
        bad = data["normal_true_flow"].copy()
        bad[data["lag"]] = 1
        with self.assertRaises(ValueError):
            probe.validate(dict(data, normal_true_flow=bad))

    def test_replication_uses_fresh_lives_for_the_same_frozen_weights(self):
        import hashlib

        seen = set()
        for path, start in ((probe.RESULT, probe.START), (probe.RESULT.with_name("polarity-repeat.npz"), 5011700)):
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            cfg = probe.validate(data)
            self.assertEqual(cfg, probe.protocol(start, tuple(probe.HASHES)))
            seeds = set(cfg["fit"] + cfg["test"])
            self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
            scores = {(name, mode, metric): n for name, mode, metric, n, *_ in probe.summary(data)}
            for name in probe.HASHES:
                self.assertEqual(scores[name, "auto", "moments_pair"], scores[name, "balanced", "moments_pair"])
        for name in ("reward", "both"):
            path = probe.COLD / f"control-{name}.npz"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), probe.HASHES[name])

    @skipUnless(find_spec("torch"), "Optional CPU simulator")
    def test_real_checkpoint_commits_queries_before_forks_and_replays_held_packet(self):
        import torch

        from lab.continual.loop import pulse

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(torch.inference_mode())
        net = probe.checkpoint("physics")
        calls = []
        net.register_forward_pre_hook(lambda module, args: calls.append(args))
        with patch.object(pulse, "consequence", wraps=pulse.consequence) as forks:
            net.register_forward_pre_hook(lambda module, args: self.assertFalse(forks.called))
            row = probe.simulate(net, probe.START + probe.HALF, "balanced", test=True)
        self.assertEqual(forks.call_count, 8)
        actual, donor = calls[probe.STEPS : probe.STEPS + 2]
        torch.testing.assert_close(donor[0], actual[0].roll(1, 0))
        for received, held in zip(actual[1:], donor[1:], strict=True):
            self.assertIs(received, held)
        for t in range(1, probe.STEPS + 1):
            torch.testing.assert_close(calls[t][2], calls[t][1] - calls[t - 1][1])
        with np.load(probe.RESULT, allow_pickle=False) as archive:
            for field in ("labels", "lag", "normal_true_flow"):
                np.testing.assert_equal(row[field], archive[field][0, : probe.BATCH])
            np.testing.assert_equal(probe.encode(row["ids"]), archive["raw"][0, : probe.BATCH])
