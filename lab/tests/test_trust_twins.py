"""Causal reward twins use forced actions and private held outcomes."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual.adaptation import deployment, model
from lab.continual.attention import scale
from lab.continual.context import ContextAgent
from lab.continual.trust import generate, scenes, scoring, twins


def _tape():
    event = np.array([18, 19, 20, 21])
    shape = (4, 2, 7, 2)
    h = np.zeros((*shape, 16, 8))
    h[..., 0] = 1
    m = np.zeros((*shape, 21, 5))
    count = 19 + 2 * ((event[:, None] + twins.REPORTS) % 2)
    m[..., 0] = np.arange(21) < count[:, None, :, None, None]
    return {
        "history": h,
        "menu": m,
        "first": np.full((4, 2), 2),
        "rewards": np.zeros((*shape, 21)),
        "event": event,
        "delay": np.repeat([20, 60], 2),
        "draws": np.zeros(32, dtype=np.uint8),
    }


class Twins(unittest.TestCase):
    def test_strata_and_physical_equality_are_enforced_separately_from_observations(self):
        scene, rng = twins.paired(665, 0)
        self.assertEqual(len(scene.kind), 128 * 4)
        for delay in (1, 3):
            for parity in (0, 1):
                pick = (scene.body._delay[::4, 0] == delay) & (scene.event[::4] % 2 == parity)
                self.assertEqual(pick.sum(), 32)
        command = rng.uniform(-1, 1, (128, scene.body.motors))
        scene.step(np.repeat(command, 4, axis=0))
        twins._physical(scene.body)
        # A perturbation to the second node may leave visible channels unchanged.
        scene.body._x[1, 0, 0] += 1e-8
        twins._same(scene.body.observation)
        with self.assertRaises(ValueError):
            twins._physical(scene.body)

    def test_first_signal_and_uninformative_reports(self):
        tape = _tape()
        twins.validate(tape, per_cell=1)
        for key, index, value in (
            ("history", (0, 0, 0, 0, -1, 1), 0.1),
            ("menu", (0, 0, 0, 0, 0, 4), -0.3),
            ("menu", (0, 0, 3, 0, 0, 1), 0.3),
            ("menu", (0, 0, 3, 0, 0, 0), 0.5),
            ("rewards", (0, 0, 1, 0, 0), 0.4),
            ("first", (0, 0), 1),
        ):
            modified = _tape()
            modified[key][index] = value
            with self.assertRaises(ValueError):
                twins.validate(modified, per_cell=1)
        tape["first"][:] = 0
        twins.validate(tape, per_cell=1)
        tape["history"][1, 0, -1, 0, -1, 1] = 0.5
        with self.assertRaises(ValueError):
            twins.validate(tape, per_cell=1)

    def test_pairing_benefit_is_distinct_from_absolute_cost(self):
        m = np.zeros((2, 4, 5))
        m[:, :3, 0] = 1
        # Correctly paired actions 1 and 0, but both worlds would prefer action 2.
        y = np.array([[0.2, 0.9, 1, 5], [0.5, -0.4, 0.8, 5]])
        a = np.array([1, 0])
        v = twins.metrics(m, y, a, a[::-1])
        np.testing.assert_allclose(v, [0.2, 0.8, 0.1, 0.3, 1, 1, -0.8, 1, 0.8])
        np.testing.assert_allclose(twins.metrics(m, y[::-1], a[::-1], a), v[[0, 1, 3, 2, 4, 5, 6, 7, 8]])
        for bad in (-1, 3):
            with self.assertRaises(ValueError):
                twins.metrics(m, y, np.array([0, bad]), a)
        self.assertEqual(twins.metrics(m, y, np.array([2, 2]), a)[1], 0)

    def test_swap_only_moves_the_sixteen_rows(self):
        tape = _tape()
        h, m = tape["history"], tape["menu"]
        # Both menus are unchanged while the recent-error rule follows the
        # one member that observed the larger prior error after report one.
        h[:, :, 1:, 0, -1, 2] = 1
        h[:, :, 1:, 1, -1, 3] = 1
        m[..., 0, 1:3] = 1
        m[..., 1, 3:5] = 1
        a, b = twins.select(scoring.Rule("recent", {}), h, m)
        self.assertTrue(np.all(a[:, :, 1:, 0] == 1))
        self.assertTrue(np.all(a[:, :, 1:, 1] == 0))
        np.testing.assert_array_equal(a, b[..., ::-1])
        for case in ("prior", "original"):
            first, second = twins.select(scoring.Rule(case, {}), h, m)
            np.testing.assert_array_equal(first, second)
        # An action whose payoff is altered after the fact remains selected.
        tape["rewards"][..., 1] = -1
        np.testing.assert_array_equal(twins.select(scoring.Rule("recent", {}), h, m)[0], a)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_independent_numpy_replay_after_delayed_commands(self):
        import torch

        torch.set_num_threads(1)
        net = deployment.configure(scale.model(411, model.BASE), "original")
        seed, layout, group, driver = 550, 1, 2, 1
        tape = twins.collect(net, seed, layout, "cpu", per_cell=1)
        twins.validate(tape, per_cell=1)
        bank, rng = twins.paired(seed, layout, per_cell=1)
        world = bank.fork(4 * group + 2 * driver + np.arange(2))
        self.assertEqual(world.body._delay[0, 0], 3)
        motors = world.body.motors
        observers = [ContextAgent(net, "frozen", seed) for _ in range(2)]
        before = np.column_stack((world.body.observation, np.zeros(2)))
        for observer in observers:
            observer.connect(before.shape[1], motors)
        for t in range(int(world.event[0]) + 25):
            options = scenes.proposals(rng, 8, motors, t)[2 * group]
            forecasts = np.stack(
                [obs.forecasts(x, options, horizon=2) for obs, x in zip(observers, before, strict=True)]
            )
            age = t - world.event[0]
            if age in twins.REPORTS:
                loc = group, driver, twins.REPORTS.index(age)
                np.testing.assert_allclose(tape["menu"][loc][:, : len(options), 3:], forecasts, atol=1e-10, rtol=1e-9)
                np.testing.assert_array_equal(tape["history"][loc][:, -1, 1], before[:, -1])
                for j, action in enumerate(options):
                    alternative = world.fork(np.arange(2))
                    request = np.stack((action, action))
                    reward = (alternative.step(request)[2] + alternative.step(request)[2]) / 2
                    np.testing.assert_array_equal(tape["rewards"][loc][:, j], reward)
            cmd = options[forecasts[driver].mean(1).argmax()]
            x, report, _ = world.step(np.stack((cmd, cmd)))
            after = np.column_stack((x, report))
            for j, obs in enumerate(observers):
                obs.observe(cmd, after[j] - before[j], before=before[j])
            before = after

    def test_archive_roundtrip_and_paired_fit_bootstrap(self):
        runs = []
        for group, fits in twins.FITS.items():
            cases = twins.CASES[group]
            for pos, seed in enumerate(fits):
                x = np.zeros((len(cases), 2, 2, 2, 7, len(twins.FIELDS)))
                x[..., 8] = 1
                x[..., [0, 2, 3, 5]] = pos / 16
                x[2, ..., 1:, [0, 2, 3, 5]] += 1 / 8
                runs.append(
                    {
                        "init": seed,
                        "values": x.tolist(),
                        "sha256": generate.digest({"values": x}),
                        "weights": dict.fromkeys(cases, "00" * 32),
                        "at_two": [128, 128],
                        "hashes": [dict.fromkeys(("draws", "tape", "choices"), "11" * 32)] * 2,
                    }
                )
        doc = {"protocol": twins.protocol(), "runs": runs}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "study.json.gz"
            twins.publish(doc, path)
            curves = twins.summarize(twins.read(path))
            draws = np.random.default_rng(10042).integers(12, size=(20000, 12))
            lo, hi = np.percentile((draws / 16).mean(1), [2.5, 97.5])
            for group, cases in twins.CASES.items():
                np.testing.assert_allclose(curves[group]["original"]["cost"][-1], [5.5 / 16, lo, hi])
                np.testing.assert_array_equal(curves[group][cases[2]]["cost_vs_live"][-1], [1 / 8] * 3)
            doc["runs"][0]["values"][1][0][0][0][1][0] = 5
            with self.assertRaises(ValueError):
                twins.publish(doc, path)
