"""Deployment invariants and the difference between search and model accuracy."""

import unittest
from itertools import pairwise, product

import numpy as np

from lab.continual.proposals import refine, spec
from lab.continual.proposals import refine_audit as audit
from lab.continual.trust import scenes


def fixture(motors, k=10):
    rng = np.random.default_rng([11160, motors, k])
    x = rng.uniform(-1, 1, (5, 4, motors))
    x *= np.max(abs(x), axis=2, keepdims=True)
    probes = np.concatenate((np.zeros((5, 1, motors)), x, -x), axis=1)
    forecasts = rng.normal(size=(5, 9, 4))
    scores = forecasts.mean(-1)
    noise = rng.uniform(-1, 1, (5, k, motors))
    return probes, forecasts, scores, noise


class CommandRefinement(unittest.TestCase):
    def test_equivariance_with_unknown_counts_motor_signs_and_probe_order(self):
        for case, motors, k in product(refine.CASES, (1, 2, 4, 9, 17), (10, 12)):
            x, f, s, u = fixture(motors, k)
            for a in (x, f, s, u):
                a.setflags(write=False)
            with self.subTest(case=case, motors=motors, k=k):
                out = refine.propose(case, x, f, s, u)
                self.assertEqual(out.shape, u.shape)
                self.assertTrue((abs(out) <= 1).all())
                signs = np.where(np.arange(motors) % 2, 1, -1)

                def remap(a, signs=signs):
                    return a[..., ::-1] * signs

                other = refine.propose(case, remap(x), f, s, remap(u))
                np.testing.assert_allclose(remap(out), other, rtol=0, atol=1e-13)
                p = (8, 2, 4, 0, 3, 5, 6, 1, 7)
                other = refine.propose(case, x[:, p], f[:, p], s[:, p], u)
                np.testing.assert_allclose(out, other, rtol=0, atol=1e-13)

    def test_each_row_uses_only_its_own_scores_and_given_random_draws(self):
        x, f, s, u = fixture(3)
        for case in refine.CASES:
            out = refine.propose(case, x, f, s, u)
            for i, row in enumerate(out):
                one = refine.propose(case, x[[i]], -f[[i]], s[[i]], u[[i]])
                np.testing.assert_allclose(row, one[0], rtol=0, atol=1e-14)
            transformed = refine.propose(case, x, f, 3 * s + 1, u)
            np.testing.assert_allclose(out, transformed, rtol=0, atol=1e-14)

    def test_moment_updates_include_mean_and_preserve_ties(self):
        x, f, s, u = fixture(3)
        s[0] = (2, 2, 1, 1, 0, 0, 0, 0, 0)
        out = refine.propose("refine-elite", x, f, s, u)
        np.testing.assert_allclose(out[0, 0], np.mean(x[0, :4], axis=0))
        out = refine.propose("refine-soft", x, f, s, u)
        for row, probes, values in zip(out, x, s, strict=True):
            expected = np.average(probes, axis=0, weights=np.exp(values / np.std(values)))
            np.testing.assert_allclose(row[0], expected, atol=1e-14, rtol=0)

    def test_bounded_controls_keep_the_baseline_when_there_is_no_direction(self):
        x, f, s, u = fixture(3)
        v = u[:, :5] * abs(u[:, :5]).max(axis=2, keepdims=True)
        for case in ("refine-bounded", "refine-slope"):
            out = refine.propose(case, x, f, s * 0, u)
            np.testing.assert_allclose(out, np.concatenate((v, -v), axis=1), rtol=0, atol=1e-14)
            out = refine.propose(case, x, f, s, np.ones_like(u))
            self.assertTrue((out[:, :5] == 1).all() and (out[:, 5:] == -1).all())
            self.assertTrue(np.isfinite(refine.propose(case, 0 * x, f, s, u)).all())

    def test_bad_evidence_and_unmatched_counts_rejected(self):
        args = fixture(2)
        with self.assertRaises(ValueError):
            refine.propose("refine-test", *args)
        for i, values in enumerate(args):
            broken = values.copy()
            broken.flat[0] = np.nan
            for value in (broken, values[:-1], values[:, 1:]):
                with self.assertRaises(ValueError):
                    refine.propose("refine-soft", *args[:i], value, *args[i + 1 :])
        for i in (0, 3):
            with self.assertRaises(ValueError):
                refine.propose("refine-soft", *args[:i], args[i] + 2, *args[i + 1 :])

    def test_optimizing_an_inverted_model_can_strictly_worsen_the_outcome(self):
        x, f, _, u = fixture(1)
        s = x[..., 0]
        u[:] = 0.9
        for case in ("refine-slope", "refine-bounded"):
            out = refine.propose(case, x, f, s, u)
            pred = out[:, :, 0].max(axis=1)
            better = pred > s.max(axis=1)
            self.assertTrue(better.any())
            # The two possible worlds agree on all commands and forecasts.
            # Only the direction of their as-yet-unseen goals differs.
            self.assertTrue((-pred[better] < -s.max(axis=1)[better]).all())


class Audit(unittest.TestCase):
    def test_matched_mechanics_and_nested_motor_axes(self):
        for family in audit.worlds.FAMILIES:
            panels = [audit.Fan(np.random.default_rng(42), family, m) for m in audit.PORTS]
            for smaller, larger in pairwise(panels):
                x, y = smaller.body, larger.body
                for field in ("observation", "_delay", "_gravity", "_inverse_mass", "_response", "_drag"):
                    np.testing.assert_array_equal(getattr(x, field), getattr(y, field))
                for field in ("event", "goal", "kind", "factor", "pull", "noise", "offset"):
                    np.testing.assert_array_equal(getattr(smaller, field), getattr(larger, field))
                a = x._axes * np.sqrt(x.motors / 2)
                b = y._axes * np.sqrt(y.motors / 2)
                np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1)
                phase = np.sort(np.arctan2(a[:, 1], a[:, 0]) % np.pi, axis=1)
                np.testing.assert_allclose(np.diff(phase, axis=1), np.pi / x.motors)
                rows = np.arange(len(a))
                np.testing.assert_allclose(a[rows, :, smaller.motor], b[rows, :, larger.motor])
                for i in rows:
                    which = np.argmin(((a[i, :, :, None] - b[i, :, None, :]) ** 2).sum(axis=0), axis=1)
                    np.testing.assert_allclose(a[i], b[i][:, which])
                    np.testing.assert_array_equal(x._gain[i], y._gain[i, which])
        for family, m in ((audit.worlds.HOLDOUT, 4), ("slide", 3)):
            with self.assertRaises(ValueError):
                audit.Fan(np.random.default_rng(42), family, m)

    def test_reconstruct_all_nine_alternatives_on_a_delayed_sixteen_motor_visit(self):
        # Replay the first sampled checkpoint with the single-agent CPU code.
        init, slot, layout = audit.FITS[0], 1, len(audit.LAYOUTS) - 1
        data = audit.checked()
        family = audit.worlds.FAMILIES[slot]
        n, m = audit.COUNT, audit.LAYOUTS[layout][1]
        world = audit.Fan(np.random.default_rng([audit.PORT_STREAM, init, slot]), family, m)
        row = np.flatnonzero(world.body._delay[:, 0] == 2)[0]
        world = world.fork(np.array([row]))
        rng = np.random.default_rng([audit.PORT_STREAM, init, layout, slot])
        rank, _ = spec.rank(init)
        agent = rank.make_agent(0)
        obs = np.append(world.body.observation[0], 0.0)
        agent.connect(len(obs), m)
        t = scenes.CUTS[0]
        for j in range(t):
            base = scenes.proposals(rng, n, m, j)[row]
            issued = agent.choose(obs, base, horizon=2)
            observed, report, _ = world.step(issued[None])
            after = np.append(observed[0], report[0])
            agent.observe(issued, after - obs, before=obs)
            obs = after
        base = scenes.proposals(rng, n, m, t)[row]
        k = len(base)
        probes = base[[0, 1, 2, 3, 4, *(k // 2 + i for i in range(1, 5))]]
        menu, _, _ = agent.predict(obs, probes)
        scores = rank.rule.scores(agent.history[None], menu[None])[0, :9]
        private = np.random.default_rng([audit.PORT_STREAM, init, layout, slot, t, 1])
        noise = private.uniform(-1, 1, (n // 2, k - 9, m))[row // 2]
        order = private.random((n // 2, 9)).argsort(axis=1)[row // 2]
        for i, method in enumerate(audit.RULES):
            if i == 0:
                u = noise[: (k - 9) // 2]
                u = u * abs(u).max(axis=1, keepdims=True)
                extra = np.concatenate((u, -u))
            else:
                values = scores[order] if method.startswith("shuffled-") else scores
                extra = refine.propose(
                    method.removeprefix("shuffled-"), probes[None], menu[None, :9, 1:], values[None], noise[None]
                )[0]
            options = np.concatenate((probes, extra))
            prediction, _, _ = agent.predict(obs, options)
            judged = rank.rule.scores(agent.history[None], prediction[None])[0, :k]
            winner = judged.argmax()
            returns = []
            for option in options:
                trial = world.fork(np.array([0]))
                returns.append(np.mean([trial.step(option[None])[2][0] for _ in range(2)]))
            key = (0, layout, slot, 0, row, i)
            with self.subTest(method=method):
                self.assertEqual(data["winner"][key], winner)
                self.assertAlmostEqual(data["selected"][key], returns[winner], places=12)
                self.assertAlmostEqual(data["retained"][key], returns[judged[:9].argmax()], places=12)
                self.assertAlmostEqual(data["best"][key], max(returns), places=12)
                self.assertAlmostEqual(data["margin"][key], judged[9:].max() - judged[:9].max(), places=12)

    def test_archive_has_complete_conditions_and_consistent_rewards(self):
        panel = audit.checked()
        self.assertTrue(audit.PAGE.read_text().endswith(audit.report(panel) + "\n"))
        for key, bad in (("delay", 3), ("winner", 255), ("selected", 10), ("dev_gain", np.nan)):
            modified = panel[key].copy()
            modified.flat[0] = bad
            with self.assertRaises(ValueError):
                audit.validate({**panel, key: modified})
