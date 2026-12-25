"""Purpose diagnostics on synthetic arrays and short visits outside the evaluation seeds."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import goals, worlds
from lab.continual.loop import archive, cohort, external, policy, utility
from lab.continual.loop import purposes as p


def off_study(_i, family):
    j = p.FAMILIES.index(family)
    return 7491000 + j, tuple(range(7492000 + 10 * j, 7492000 + 10 * j + cohort.LIVES)), 7493000 + j


class Purposes(TestCase):
    def test_seed_ranges_and_reflection(self):
        schedules = [p.seeds(i, f) for i in p.FITS for f in p.FAMILIES]
        self.assertEqual(len(schedules), 60)
        self.assertEqual([s for s, _, _ in schedules], list(range(861000, 861060)))
        self.assertEqual([s for _, a, _ in schedules for s in a], list(range(862000, 862480)))
        self.assertEqual([s for _, _, s in schedules], list(range(863000, 863060)))
        self.assertIn(worlds.HOLDOUT, p.FAMILIES)
        x = np.array([[0.45, 0.45], [0.15, 0.15], [-0.45, -0.45], [1.2, 0.45]])
        t = np.full_like(x, 0.45)
        row = p.measure(x, t, np.zeros(4))
        seek, reflect, avoid, ring, combined = row[:, :5].T
        np.testing.assert_array_equal(seek, goals._score(x, t))
        np.testing.assert_array_equal(reflect, goals._score(x, -t))
        np.testing.assert_array_equal(avoid, -seek)
        np.testing.assert_array_equal(combined, (seek - reflect) / 2)
        self.assertEqual(ring[3], 1)
        # Near can be true while Clear is false. Both should require both.
        np.testing.assert_array_equal(row[:2, 8:11], [[1, 1, 1], [1, 0, 0]])

    def test_independent_commands_feedback_and_lag(self):
        # Reconstruct a fresh world and use the lower-level Stream without Rhythm, Batch.fork or measure.
        family = "cable"
        draws = off_study(0, family)
        seed, starts, offset = draws
        n = len(starts)
        target = np.random.default_rng(offset).choice([-0.45, 0.45], (n, 2))
        net = utility.model("mixed", p.FITS[0])
        for delay in archive.DELAYS:
            trial = p.visit("mixed", net, family, draws, delay, packets=10)
            for j, name in enumerate(p.SIGNALS):
                world = worlds.Batch(np.random.default_rng(seed), n, family=family, sensors=5, motors=3, ticks=2)
                actor = policy.Stream(net, 5, 3, starts)
                feedback = np.zeros(n)
                scores = []
                last = np.zeros((n, 3))
                initial = world.observation.copy()
                for t in range(10):
                    actor.receive(
                        world.observation,
                        feedback,
                        elapsed=0.5 if t else 1,
                        price=0.25,
                        noise=actor.noise if t % 2 else None,
                    )
                    command = actor.issue()
                    if not t:
                        self.assertEqual(external.fingerprint(initial, feedback, command), trial["first"][j])
                    world.step(last if delay else command)
                    last = command
                    x = world.observation[:, :2]
                    a, b = goals._score(x, target), goals._score(x, -target)
                    e = np.sqrt(((x - target) ** 2).sum(1)) - 0.75
                    ring = 2 / (1 + e**2 / 0.36) - 1
                    score = np.stack((a, b, -a, ring, (a - b) / 2), axis=-1)
                    scores.append(score)
                    if name != "muted":
                        feedback = score[:, j]
                expected = np.stack(scores).reshape(2, 5, n, 5).mean(1)
                np.testing.assert_allclose(trial["values"][j, ..., :5], expected, atol=1e-12, rtol=0)

    def test_passive_references_are_same_trajectory_under_each_message(self):
        for ref in p.BASELINES:
            cases = [p.visit(ref, None, "slide", off_study(0, "slide"), d, packets=8) for d in archive.DELAYS]
            for r in cases:
                self.assertEqual(len(set(r["trace"])), 1)
            self.assertEqual(cases[0]["trace"][0] == cases[1]["trace"][0], ref == "idle")
        with self.assertRaises(ValueError):
            p.visit("mixed", None, "slide", off_study(0, "slide"), 40, packets=8)

    def test_archive_replay_and_guards(self):
        i = p.FITS[0]
        with (
            TemporaryDirectory() as work,
            patch.object(p, "ROOT", Path(work)),
            patch.object(p, "seeds", off_study),
            patch.object(p, "ProcessPoolExecutor"),
            redirect_stdout(StringIO()),
            patch.object(p, "collect") as collect,
        ):
            data = p.identity(i)
            shape = (len(p.CASES), len(p.FAMILIES), len(archive.DELAYS), len(p.SIGNALS))
            data["values"] = np.zeros((*shape, 2, cohort.LIVES, len(p.FIELDS)))
            for field in ("first", "prefix", "trace", "layout"):
                data[field] = np.full(shape, "a" * 64)
            for j, f in enumerate(p.FAMILIES):
                w, t = p.setup(f, p.seeds(i, f))
                data["layout"][:, j] = external.fingerprint(w.observation, t)
            collect.return_value = data
            p.evaluate([i], 1, resume=False, replay=False)
            before = archive.digest(p.path(i))
            p.evaluate([i], 1, resume=True, replay=False)
            p.evaluate([i], 1, resume=False, replay=True)
            self.assertEqual(collect.call_count, 2)
            data["trace"][0, 0, 0, 0] = "b" * 64
            with self.assertRaisesRegex(ValueError, "replay differs"):
                p.evaluate([i], 1, resume=False, replay=True)
            self.assertEqual(archive.digest(p.path(i)), before)
            with self.assertRaises(ValueError):
                p.evaluate([i], 1, resume=False, replay=False)
            for key, idx, v in (
                ("layout", 0, "b" * 64),
                ("first", (0, 0, 1), "b" * 64),
                ("prefix", (0, 0, 0, 1), "b" * 64),
                ("trace", (-1, 0, 0, 1), "b" * 64),
                ("sources", 0, "b" * 64),
                ("values", (0, 0, 0, 0, 0, 0, 10), 1),
                ("values", (0, 0, 0, 0, 0, 0, 0), 0.5),
            ):
                broken = p.read(i)
                broken[key][idx] = v
                with self.subTest(key=key), self.assertRaises(ValueError):
                    p.check(i, broken)

    def test_score_the_same_objective_on_different_histories(self):
        values = np.random.default_rng(42).uniform(-1, 1, (12, len(p.CASES), 5, 2, 6, 2, 8, len(p.FIELDS)))
        z = p.summarize(values)
        result = z["records"]["mixed"]
        rows = result["targets"]["combined"]
        x = values[:, p.CASES.index("mixed")]
        own = x[:, :, :, 4, :, :, 4]
        compare = x[:, :, :, 0, :, :, 4]
        self.assertAlmostEqual(result["matrix"]["seek"]["combined"], float(compare.mean()))
        self.assertAlmostEqual(rows["early"], float(own[:, :, :, 0].mean()))
        self.assertAlmostEqual(rows["families"]["cable"], float(own[:, -1].mean()))
        self.assertAlmostEqual(rows["delays"]["40"], float(own[:, :, 1].mean()))
        np.testing.assert_allclose(rows["comparisons"]["wrong"]["blocks"], (own - compare).mean((1, 2, 3, 4)))
        for field in ("near", "clear", "both"):
            j = p.FIELDS.index(field)
            delta = x[:, :, :, 4, :, :, j] - x[:, :, :, 0, :, :, j]
            np.testing.assert_allclose(result["joint"][field]["blocks"], delta.mean((1, 2, 3, 4)))
        expected = own - x[:, :, :, 5, :, :, 4]
        visible = values[:, p.CASES.index("visible")]
        effect = expected - (visible[:, :, :, 4, :, :, 4] - visible[:, :, :, 5, :, :, 4])
        np.testing.assert_allclose(z["feedback_effect"]["mixed"]["combined"]["blocks"], effect.mean((1, 2, 3, 4)))
        report = p.results(z)
        self.assertIn("Over muted", report)
        self.assertIn("Combined", report)
        json.dumps(z, allow_nan=False)
        with self.assertRaises(ValueError):
            p.summarize(values[:-1])
