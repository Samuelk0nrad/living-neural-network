"""Round 9. Cross-check the differentiable training path against the independent live estimator."""

import importlib.util
import unittest

import numpy as np

from lab.continual import adaptive_reward, context_learning
from lab.continual.adaptation import evaluate, model
from lab.continual.attention import streams


def fixture(recipe):
    rng = np.random.default_rng(4332)
    net = model.factory(342, recipe.architecture)
    for w in [net.readout[2], net.importance[2]]:
        w[:] = rng.normal(0, 0.19, w.shape)
    if recipe.features != "plain":
        net.matrix[:] = rng.normal(0, 0.11, net.matrix.shape)
    net.penalty = recipe.ridge
    net.window, net.held = (16, 2) if recipe.window else (8, 0)
    # Include every cold-start length and a range of non-trivial full histories.
    memory = rng.normal(size=(64, 18, 7))
    memory[..., -1] = 1
    for i in range(18):
        memory[i, : 18 - i] = 0
    past = rng.normal(size=(64, 8, 7))
    past[memory[:, -8:, -1] == 0] = 0
    return net, memory if recipe.window else memory[:, -8:], past, rng.normal(size=(64, 4, 5))


def deployed(net, recipe, memory, past, readings):
    if recipe.slope:
        coefficients = net.adjust(memory, past)
    else:
        fit = super(context_learning.CalibratedProbe, net).adjust
        coefficients = adaptive_reward.adjusted(net, memory, past, fit)
    return net.score(readings, coefficients), (net.last_mix or 0) if recipe.window else 0


class FeaturesTests(unittest.TestCase):
    def test_retaining_more_outcomes_preserves_every_original_example(self):
        for layout in range(4):
            path = streams.labelled(342, layout, 8, 32)
            long, *target = streams.pack(path, 18)
            short, *expected = streams.pack(path, 8)
            np.testing.assert_array_equal(long[:, -9:], short)
            for x, y in zip(target, expected, strict=True):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(long[:8, :-1, -1].sum(axis=1), [3, 7, 11, 15, 18, 18, 18, 18])

    def test_only_bypass_slope_on_diagnostic_copy(self):
        recipe = model.CASES["matched"]
        net, m, p, x = fixture(recipe)
        alt = evaluate.bypass(net)
        self.assertEqual(
            (alt.penalty, net.penalty, net.variant, alt.window, alt.held), (0.001, 0.001, "full-slope", 16, 2)
        )
        self.assertIs(net.weights, alt.weights)
        for i in (0, 11, 18, 42):
            actual = alt.score(x[i], alt.adjust(m[i], p[i]))
            expected, _ = deployed(net, model.CASES["ridge-window"], m[i], p[i], x[i])
            np.testing.assert_array_equal(actual, expected)

    def test_equal_start_and_capacity(self):
        for kind in ("local", "cross"):
            net = model.factory(32, model.CASES[kind].architecture)
            self.assertEqual(sum(w.size for w in net.weights), 4649)
            base = model.factory(32, model.BASE)
            _, memory, past, readings = fixture(model.CASES[kind])
            self.assertFalse(net.matrix.any())
            a = net.score(readings[0], net.adjust(memory[3], past[3]))
            b = base.score(readings[0], base.adjust(memory[3], past[3]))
            np.testing.assert_array_equal(a, b)

    def test_only_cross_shares_the_instant_between_sensors(self):
        h = np.random.default_rng(215).normal(size=(2, 4, 3, 24))
        probe = h.copy()
        probe[0, 1, 1] += 1
        for kind in ("local", "cross"):
            before, after = [model.modulate(x, np.eye(24), kind) for x in (h, probe)]
            changed = np.any(before != after, axis=-1)
            expected = np.zeros_like(changed)
            expected[0, 1, 1 if kind == "local" else slice(None)] = True
            np.testing.assert_array_equal(expected, changed)
        np.testing.assert_array_equal(h[:, :, :1], model.modulate(h[:, :, :1], np.eye(24), "cross"))

    def test_selection_start_controls_and_inference_copy(self):
        for k, spec in model.SELECTION.items():
            if k == "original":
                continue
            net = model.factory(32, spec.architecture)
            self.assertEqual(sum(w.size for w in net.weights), 4649)
            np.testing.assert_array_equal(net.matrix, model.selection_matrix(32))
            base = model.factory(32, model.BASE)
            _, m, p, x = fixture(spec)
            a = net.score(x[0], net.adjust(m[6], p[6]))
            b = base.score(x[0], base.adjust(m[6], p[6]))
            np.testing.assert_array_equal(a, b)
            if k.endswith("select"):
                net, _, _, _ = fixture(spec)
                copy = evaluate.uniform(net)
                self.assertIs(net.weights, copy.weights)
                self.assertEqual(net.kind, k)
                self.assertEqual(copy.kind, k.replace("select", "uniform"))
                pair = [n.score(x[0], n.adjust(m[6], p[6])) for n in (net, copy)]
                self.assertFalse(np.array_equal(*pair))

    def test_selection_locality_and_known_two_sensor_result(self):
        rng = np.random.default_rng(413)
        h = rng.normal(size=(2, 4, 5, 24))
        w = rng.normal(size=(24, 24))
        probe = h.copy()
        probe[0, 1, 1] += 1
        for kind in model.WEIGHTING:
            before, after = [model.modulate(x, w, kind) for x in (h, probe)]
            changed = np.any(before != after, axis=-1)
            mask = np.zeros_like(changed)
            mask[0, 1, 1 if kind == "self" else slice(None)] = True
            np.testing.assert_array_equal(changed, mask)
        # One other wire has probability one, independently of the content.
        for n in (1, 2):
            subset = h[:, :, :n]
            np.testing.assert_allclose(
                model.select(subset, w, "select"), model.select(subset, w, "uniform"), atol=1e-13
            )
        self.assertFalse(np.allclose(model.select(h, w, "select"), model.select(h, w, "uniform")))
        with np.errstate(over="raise", invalid="raise"):
            self.assertTrue(np.isfinite(model.select(h * 100, w, "select")).all())

    def test_renaming_wires_and_queries(self):
        for kind in ("matched-local", "matched-cross", *tuple(model.INTERACTIONS)[1:], *tuple(model.SELECTION)[1:]):
            recipe = model.RECIPES[kind]
            net, memory, past, readings = fixture(recipe)
            p = [4, 2, 0, 3, 1]
            for i in (0, 5, 11, 22, 44):
                a, w = deployed(net, recipe, memory[i], past[i], readings[i])
                b, v = deployed(
                    net,
                    recipe,
                    memory[i][:, p + [-2, -1]],
                    past[i][:, [0, 1] + [2 + k for k in p]],
                    readings[i][::-1, p],
                )
                self.assertAlmostEqual(w, v, places=9)
                np.testing.assert_allclose(a, b[::-1], atol=1e-10, rtol=1e-10)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.adaptation import training
        from lab.continual.attention import accelerated

        cls.a, cls.torch, cls.t = accelerated, torch, training
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.eyes = tuple(torch.eye(n, dtype=torch.float64) for n in (8, 16))

    def test_match_live(self):
        for case, recipe in model.RECIPES.items():
            with self.subTest(case=case):
                net, memory, past, readings = fixture(recipe)
                expected, ratios = zip(
                    *(deployed(net, recipe, *row) for row in zip(memory, past, readings, strict=True)), strict=True
                )
                w = self.a.parameters(net, "cpu", self.torch.float64)
                data = self.a.tensors((memory, past, readings), "cpu", self.torch.float64)
                result, ratio = self.t.scores(*data, w, recipe, self.eyes)
                np.testing.assert_allclose(result.detach().numpy(), expected, atol=1e-9, rtol=1e-9)
                if recipe.window:
                    np.testing.assert_allclose(ratio.detach().numpy().ravel(), ratios, atol=1e-9, rtol=1e-9)
                    self.assertTrue(any(0 < x < 1 for x in ratios))
                    self.assertIn(1, ratios)
                else:
                    self.assertIsNone(ratio)
                if case in ("original", "ridge"):
                    old = self.a.scores(*data, w, self.eyes[0], recipe.ridge)
                    self.torch.testing.assert_close(result, old, atol=1e-11, rtol=1e-11)

    def test_32_bit_training_preserves_command_gaps_on_real_frozen_features(self):
        """Use the first training block and the files we ship, including near-ties in history selection."""
        from lab.continual.adaptation import live_files, study
        from lab.continual.attention import scale_data

        torch = self.torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        previous = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, previous)
        torch.set_float32_matmul_precision("highest")
        eyes = tuple(torch.eye(n, device=device, dtype=torch.float32) for n in (8, 16))
        rows = np.arange(scale_data.PAIRS).reshape(scale_data.EPISODES, -1)[::32].ravel()
        self.assertEqual(len(rows), study.BATCH)
        for case in ("matched", "matched-cross"):
            net = live_files.load("r9-" + case)
            recipe = model.CASES[case]
            weights = self.a.parameters(net, device, torch.float32)
            errors = []
            for layout in range(len(study.SHAPES)):
                data = streams.labelled(live_files.INIT, layout, scale_data.EPISODES)
                batch = streams.pack(data, study.HISTORY, rows=rows)
                packed, actions, y = self.a.tensors(batch, device, torch.float32)
                with torch.no_grad():
                    _, past, readings, _, _ = self.a.forecast_pair(
                        weights, packed[:, -study.MOTION - 1 :], actions, y, "attention"
                    )
                    memory = packed[:, :-1, past.shape[-1] :]
                    predicted, _ = self.t.scores(memory, past, readings, weights, recipe, eyes)
                # Isolate the scorer. Give the independent NumPy implementation these exact inputs.
                inputs = (t.cpu().numpy().astype(np.float64) for t in (memory, past, readings))
                expected = np.array([deployed(net, recipe, *row)[0] for row in zip(*inputs, strict=True)])
                difference = predicted.cpu().numpy().astype(np.float64) - expected
                errors.extend(np.abs(difference[:, :2].mean(1) - difference[:, 2:].mean(1)))
            with self.subTest(case=case):
                self.assertLess(np.mean(errors), 1e-5)
                self.assertLess(np.max(errors), 5e-4)

    def test_differentiates_interior_fit(self):
        recipe = model.CASES["matched-cross"]
        net, memory, past, readings = fixture(recipe)
        w = self.a.parameters(net, "cpu", self.torch.float64)
        data = self.a.tensors((memory, past, readings), "cpu", self.torch.float64)
        result, ratio = self.t.scores(*data, w, recipe, self.eyes)
        i = int(((ratio[:, 0] > 0.05) & (ratio[:, 0] < 0.95)).nonzero()[0].item())
        self.assertGreater(i, 10)
        result[i, 0].backward()
        for value, parameter in zip(net.weights[-8:], w[-8:], strict=True):
            grad = parameter.grad.numpy()
            j = np.unravel_index(abs(grad).argmax(), grad.shape)
            self.assertGreater(abs(grad[j]), 1e-10)

            def observed(delta, value=value, j=j):
                original = value[j]
                value[j] += delta
                score = deployed(net, recipe, memory[i], past[i], readings[i])[0][0]
                value[j] = original
                return score

            epsilon = 1e-5
            fd = (observed(epsilon) - observed(-epsilon)) / (2 * epsilon)
            self.assertAlmostEqual(grad[j], fd, delta=1e-6 * (1 + abs(fd)))

    def test_mix_boundary_gradients(self):
        torch = self.torch
        short = torch.zeros((5, 2), requires_grad=True)
        long = torch.tensor([[0.0, 0.0], [1, 1], [1, 1], [1, 1], [1, 1]], requires_grad=True)
        target = torch.tensor([[1.0, 1.0], [-1, -1], [2, 2], [0.2, 0.8], [1, 1]], requires_grad=True)
        weight = self.t.mix(short, long, target, torch.arange(5)[:, None] < 4)
        torch.testing.assert_close(weight[:, 0], torch.tensor([0.0, 0.0, 1.0, 0.5, 0.0]))
        weight.sum().backward()
        for a in (short, long, target):
            self.assertTrue(torch.isfinite(a.grad).all())
            self.assertEqual(a.grad[[0, 1, 2, 4]].abs().sum(), 0)
            self.assertGreater(a.grad[3].abs().sum(), 0)

    def test_only_real_history_affects_predictions(self):
        from lab.transfer.model import SCALE

        recipe = model.CASES["matched-cross"]
        net, *_ = fixture(recipe)
        weights = self.a.parameters(net, "cpu", self.torch.float64)
        for layout in range(4):
            data = streams.pack(streams.labelled(17, layout, 8, 32), 18)
            groups = self.a.tensors(data, "cpu", self.torch.float64)
            loss, forecasts, score = self.t.objective(weights, groups, "attention", recipe, self.eyes, details=True)
            packed, commands, target = data
            motors = commands.shape[-1]
            split = motors + target.shape[-1] - 1
            movements = packed[:, -9:-1, :split]
            queries = packed[:, -1, None, motors:split] + SCALE * forecasts.detach().numpy()
            actual = [
                deployed(net, recipe, record, past, reads)[0]
                for record, past, reads in zip(packed[:, :-1, split:], movements, queries, strict=True)
            ]
            np.testing.assert_allclose(score.detach().numpy(), actual, rtol=1e-8, atol=1e-8)

            # These slots include unseen future labels and movements older than the motion window.
            history, actions, labels = groups
            labels = labels + 7
            history[:, :-9, :split] = 12
            other, f, s = self.t.objective(
                weights, (history, actions, labels), "attention", recipe, self.eyes, details=True
            )
            self.assertNotEqual(loss.item(), other.item())
            self.torch.testing.assert_close(f, forecasts, atol=0, rtol=0)
            self.torch.testing.assert_close(s, score, atol=0, rtol=0)

    def test_layout_reset(self):
        net = model.factory(32, model.CASES["local"].architecture)
        cross = model.factory(32, model.CASES["cross"].architecture)
        trainer = self.t.Trainer(net, model.CASES["local"], device="cpu")
        with self.assertRaises(ValueError):
            trainer.reset(cross)
        with self.assertRaises(ValueError):
            self.t.Trainer(cross, model.CASES["local"], device="cpu")

    def test_interactions_affect_only_the_registered_features_and_gradients(self):
        t = self.torch
        for k, recipe in (model.INTERACTIONS | model.SELECTION).items():
            if k == "original":
                continue
            with self.subTest(case=k):
                net, memory, past, _ = fixture(recipe)
                w = self.a.parameters(net, "cpu", t.float64)
                x, h = self.a.tensors((memory[..., :-2], past), "cpu", t.float64)
                out = self.t.features(x, h, w, k)
                baseline = self.t.features(x, h, w, "plain")
                w_shared = [w[-7], w[-6], *w[-3:]]
                for i, branch in enumerate(("fit", "prior")):
                    if not k.startswith(branch + "-"):
                        self.assertFalse(t.equal(out[i], baseline[i]))
                        continue
                    self.assertTrue(t.equal(out[i], baseline[i]))
                    actual = t.autograd.grad(out[i].sum(), w_shared, retain_graph=True)
                    expected = t.autograd.grad(baseline[i].sum(), w_shared, retain_graph=True)
                    for a, b in zip(actual, expected, strict=True):
                        self.assertTrue(t.equal(a, b))
                    self.assertIsNone(t.autograd.grad(out[i].sum(), w[-8], allow_unused=True, retain_graph=True)[0])
                # At zero the added map must have no effect on either branch.
                w[-8] = t.zeros_like(w[-8])
                for actual, expected in zip(self.t.features(x, h, w, k), baseline, strict=True):
                    self.assertTrue(t.equal(actual, expected))

    def test_selection_gradients_and_mask(self):
        t = self.torch
        rng = np.random.default_rng(901)
        w = t.tensor(rng.normal(scale=0.25, size=(24, 24)), dtype=t.float64, requires_grad=True)
        for n in (1, 2, 7):
            h = t.tensor(rng.normal(size=(2, 5, n, 24)), dtype=t.float64)
            for mode in model.WEIGHTING:
                result = self.t.modulate(h, w, mode)
                expected = model.modulate(h.numpy(), w.detach().numpy(), mode)
                np.testing.assert_allclose(result.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
                if n > 2:
                    grad = t.autograd.grad(result.square().mean(), w)[0]
                    for part in t.tensor_split(grad, (6, 12), dim=1):
                        self.assertGreater(t.linalg.norm(part).item(), 1e-7)

                    def transform(matrix, h=h, mode=mode):
                        return self.t.modulate(h, matrix, mode)

                    self.assertTrue(t.autograd.gradcheck(transform, (w,), fast_mode=True))

    def test_gradient_controls(self):
        torch = self.torch
        r = model.CALIBRATION
        for base, stopped in (("slope", "stop-slope"), ("matched", "stop-matched"), ("stop-matched", "stop-both")):
            net, m, p, x = fixture(r[base])
            w = self.a.parameters(net, "cpu", torch.float64)
            batch = self.a.tensors((m, p, x), "cpu", torch.float64)
            a, wa = self.t.scores(*batch, w, r[base], self.eyes)
            b, wb = self.t.scores(*batch, w, r[stopped], self.eyes)
            self.assertTrue(torch.equal(a, b))
            if wa is not None:
                self.assertTrue(torch.equal(wa, wb))
                self.assertTrue(wa.requires_grad)
                self.assertEqual(wb.requires_grad, stopped != "stop-both")
            g, h = (torch.autograd.grad(score.sum(), w[-7:]) for score in (a, b))
            self.assertTrue(all(torch.isfinite(y).all() for y in h))
            self.assertTrue(any(not torch.allclose(ga, gb) for ga, gb in zip(g, h, strict=True)))

    def test_anchor_averages_entire_losses_and_gradients(self):
        t = self.torch
        r = model.CALIBRATION
        net, *_ = fixture(r["matched"])
        w = self.a.parameters(net, "cpu", t.float64)
        batch = self.a.tensors(streams.pack(streams.labelled(23, 1, 8, 32), 18), "cpu", t.float64)
        a, b, c = [
            self.t.objective(w, batch, "attention", r[k], self.eyes) for k in ("original", "matched", "anchored")
        ]
        t.testing.assert_close(c, 0.5 * (a + b), rtol=1e-12, atol=1e-12)
        for actual, expected in zip(t.autograd.grad(c, w), t.autograd.grad(0.5 * (a + b), w), strict=True):
            t.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_cuda_replay(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        data = streams.labelled(342, 1, 16, 32)
        plan = [(0, np.arange(i, i + 16)) for i in range(0, 8, 2)]
        for case, recipe in model.RECIPES.items():
            with self.subTest(case=case):
                packed = [streams.pack(data, 18 if recipe.window else 8)]

                def run(capture, recipe=recipe, packed=packed):
                    net = model.factory(341, recipe.architecture)
                    trainer = self.t.Trainer(net, recipe)
                    trainer.prepare(packed, plan, capture=capture)
                    trace = trainer.train()
                    self.assertTrue(np.all(np.isfinite(trace)))
                    if recipe.features != "plain":
                        self.assertTrue(np.any(net.matrix))
                    return np.r_[trace, trainer.vector.detach().cpu().numpy()]

                np.testing.assert_allclose(run(False), run(True), rtol=1e-5, atol=1e-6)
