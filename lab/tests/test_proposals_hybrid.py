"""Deployment, pilot controls and training invariants for the hybrid proposal generator."""

import importlib.util
import unittest

import numpy as np

from lab.continual.proposals import dataset, hybrid, hybrid_pilot, hybrid_swaps


def fixture(motors=3, rows=8):
    rng = np.random.default_rng([8102, rows, motors])
    history = rng.normal(0, 0.1, (rows, 16, 8))
    history[..., 0] = 1
    history[0] = 0
    history[1, :-1] = 0
    commands = rng.uniform(-1, 1, (rows, 16, motors)) * history[..., :1]
    positive = rng.uniform(-1, 1, (rows, 4, motors))
    actions = rng.uniform(-1, 1, (rows, 65, motors))
    actions[:, 0] = 0
    actions[:, 1:5] = positive
    actions[:, 5:9] = -positive
    wide = rng.normal(0, 0.1, (rows, 65, 4))
    scored = wide[:, :9].mean(2)
    scored[0] = 0
    returns = -np.square(actions - commands[:, -1:]).mean(-1)
    return {
        "history": history,
        "commands": commands,
        "actions": actions,
        "probes": actions[:, :9].copy(),
        "forecasts": wide[:, :9].copy(),
        "probe_scores": scored,
        "returns": returns,
        "wide_forecasts": wide,
    }


def inputs(block):
    return [block[k] for k in dataset.FIELDS[:5]]


def weights():
    return dict(**hybrid._init(111, 14, 40), mean=np.zeros(40), scale=np.ones(40))


class Generator(unittest.TestCase):
    def test_permutation_and_sign_equivariance_with_unseen_motor_counts(self):
        rng = np.random.default_rng(411)
        for m in (1, 2, 4, 7, 18):
            h, u, p, f, s = inputs(fixture(m))
            z = rng.uniform(-1, 1, (len(h), 12, m))
            order = rng.permutation(m)
            signs = rng.choice([-1, 1], size=m)
            for case in hybrid.CASES:
                y = hybrid.propose(case, weights(), h, u, p, f, s, z)
                result = hybrid.propose(
                    case, weights(), h, u[..., order] * signs, p[..., order] * signs, f, s, z[..., order] * signs
                )
                self.assertEqual(y.shape, z.shape)
                self.assertTrue((abs(y) <= 1).all())
                np.testing.assert_allclose(result, y[..., order] * signs, atol=1e-14, rtol=0)

    def test_probe_order_ties_batch_and_noise_order(self):
        h, u, p, f, s = inputs(fixture())
        s[2] = s.max()
        rng = np.random.default_rng(182)
        z = rng.uniform(-1, 1, (len(h), 10, p.shape[-1]))
        call = lambda *xs: hybrid.propose("hybrid-utility", weights(), *xs)
        expected = call(h, u, p, f, s, z)
        order = rng.permutation(9)
        np.testing.assert_allclose(expected, call(h, u, p[:, order], f[:, order], s[:, order], z), atol=1e-14, rtol=0)
        np.testing.assert_array_equal(expected[:, ::-1], call(h, u, p, f, s, z[:, ::-1]))
        separate = np.concatenate([call(*(v[i : i + 1] for v in (h, u, p, f, s, z))) for i in range(len(h))])
        np.testing.assert_allclose(expected, separate, rtol=0, atol=1e-14)

    def test_padding_is_ignored_and_static_never_receives_explicit_history(self):
        h, u, p, f, s = inputs(fixture())
        noise = np.ones((len(h), 10, 3))
        for case in hybrid.CASES:
            expected = hybrid.propose(case, weights(), h, u, p, f, s, noise)
            a, b = h.copy(), u.copy()
            a[..., 1:][h[..., 0] == 0] = np.nan
            b[h[..., 0] == 0] = np.nan
            np.testing.assert_array_equal(expected, hybrid.propose(case, weights(), a, b, p, f, s, noise))
            blank = hybrid.propose(case, weights(), np.zeros_like(h), np.zeros_like(u), p, f, s, noise)
            self.assertEqual(np.array_equal(expected, blank), case == "hybrid-static")

    def test_generation_never_reads_training_labels(self):
        block = fixture()
        w = weights()
        noise = np.ones((len(block["history"]), 12, 3))
        x = hybrid.propose("hybrid-utility", w, *inputs(block), noise)
        for key in ("actions", "wide_forecasts", "returns"):
            block[key][:] = np.nan
        np.testing.assert_array_equal(x, hybrid.propose("hybrid-utility", w, *inputs(block), noise))

    def test_reassignment_preserves_pairs_counts_and_original_inputs(self):
        block = fixture(rows=32)
        original = inputs(block)
        for case, shifted in (("swap-history", {0, 1}), ("swap-probes", {2, 3, 4})):
            actual = hybrid_pilot.substitute(case, *original)
            for j, (x, y) in enumerate(zip(original, actual, strict=True)):
                np.testing.assert_array_equal(y, x[(np.arange(32) - 2) % 32] if j in shifted else x)
        with self.assertRaises(ValueError):
            hybrid_pilot.substitute("swap-probes", *(x[:2] for x in original))

    def test_all_offsets_move_one_record_preserving_twin_position_and_noise(self):
        block = fixture(rows=32)
        original = inputs(block)
        noise = block["actions"][:, 9:19]
        self.assertEqual(hybrid_swaps.SHIFTS, tuple(range(0, 32, 2)))
        for condition, shifted in (("history", {0, 1}), ("probes", {2, 3, 4})):
            for offset in hybrid_swaps.SHIFTS:
                indices = (np.arange(32) - offset) % 32
                args = [x[indices] if j in shifted else x for j, x in enumerate(original)]
                expected = hybrid.propose("hybrid-utility", weights(), *args, noise)
                result = hybrid_swaps.extra(f"{condition}-{offset}", weights(), *original, noise)
                np.testing.assert_array_equal(result, expected)
        with self.assertRaises(ValueError):
            hybrid_swaps.extra("history-1", weights(), *original, noise)

    def test_offset_archive_matches_original_pilots_and_report(self):
        data = hybrid_pilot.read()
        offsets = hybrid_swaps.read(data)
        self.assertEqual(offsets["values"].shape, (5, 2, 16, 2, 128))
        with self.assertRaises(ValueError):
            hybrid_swaps.validate({**offsets, "shifts": offsets["shifts"][::-1]}, data)
        with self.assertRaises(ValueError):
            hybrid_swaps.validate({**offsets, "source": np.array("different")}, data)
        self.assertTrue(hybrid_pilot.NOTE.read_text().endswith(hybrid_pilot.report(data)))

    def test_validation(self):
        args = inputs(fixture()) + [np.zeros((8, 10, 3))]
        for i in range(len(args)):
            bad = [v.copy() for v in args]
            bad[i] = bad[i][:-1]
            with self.assertRaises(ValueError):
                hybrid.propose("hybrid-utility", weights(), *bad)
            bad = [v.copy() for v in args]
            bad[i][-1].flat[0] = np.nan
            with self.assertRaises(ValueError):
                hybrid.propose("hybrid-utility", weights(), *bad)
        with self.assertRaises(ValueError):
            hybrid.propose("hybrid-missing", weights(), *args)
        for key in ("actions", "wide_forecasts", "returns"):
            block = fixture()
            block[key][0, 0] += 0.01 if key != "returns" else np.inf
            with self.assertRaises(ValueError):
                hybrid._prepare(block, "hybrid-utility")

    def test_training_proxy_exact_when_blend_is_common(self):
        block = fixture()
        f = block["wide_forecasts"]
        q = 0.3 * f[..., :2].mean(2) + 0.7 * f[..., 2:].mean(2)
        q -= q[:, :9].mean(1, keepdims=True)
        np.testing.assert_allclose(hybrid._proxy(f, q[:, :9]), q / q.std(1, keepdims=True), atol=1e-13, rtol=0)
        self.assertTrue(np.all(hybrid._proxy(f * 0, q[:, :9] * 0) == 0))

    def test_pilot_record_rejects_mismatched_labels(self):
        data = hybrid_pilot.read()
        bad = dict(data, methods=data["methods"][::-1])
        with self.assertRaises(ValueError):
            hybrid_pilot.validate(bad)
        bad = dict(data, selected=data["best"] + 1)
        with self.assertRaises(ValueError):
            hybrid_pilot.validate(bad)
        bad = dict(data, motors=data["motors"] + 1)
        with self.assertRaises(ValueError):
            hybrid_pilot.validate(bad)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
class Training(unittest.TestCase):
    def test_inference_matches_autograd_graph(self):
        import torch

        w = weights()
        block = fixture()
        a, b = hybrid._inputs(*inputs(block))
        z = block["actions"][:, 9:19]
        actual = hybrid._generate(
            {k: torch.from_numpy(v) for k, v in w.items()},
            torch.from_numpy(a),
            torch.from_numpy(b),
            torch.from_numpy(z),
            torch,
        )
        np.testing.assert_allclose(
            actual.numpy(), hybrid.propose("hybrid-utility", w, *inputs(block), z), atol=1e-14, rtol=0
        )

    def test_each_loss_trains_the_same_architecture_on_mixed_widths(self):
        import torch

        torch.set_num_threads(1)
        blocks = [fixture(motors=i) for i in (1, 2, 3)]
        target = fixture(motors=5)
        net = {}
        for case in hybrid.CASES:
            w = hybrid.fit(case, blocks, seed=921, device="cpu")
            self.assertEqual(set(w), set(weights()))
            self.assertEqual(sum(v.size for k, v in w.items() if k not in ("mean", "scale")), 1969)
            noise = target["actions"][:, 9:19]
            row = hybrid.propose(case, w, *inputs(target), noise)
            self.assertTrue((abs(row) <= 1).all())
            self.assertFalse(any(np.array_equal(row, other) for other in net.values()))
            net[case] = row
        altered = []
        for b in blocks:
            altered.append({**b, "commands": -b["commands"], "history": b["history"].copy()})
            altered[-1]["history"][..., 1:] += 1
        static = hybrid.fit("hybrid-static", altered, seed=921, device="cpu")
        for key in w:
            np.testing.assert_array_equal(static[key], w[key])
