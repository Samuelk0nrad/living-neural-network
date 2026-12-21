"""Verify that the reached-state probes preserve causal histories and physical control outcomes."""

import json
import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from lab.continual import goals
from lab.continual.attention import motion, reached
from lab.continual.attention import reached_results as results
from lab.continual.attention import reached_study as study
from lab.continual.attention.reached import DRIVERS, STARTS, STEPS, audit
from lab.continual.context import ContextAgent


class ReachedTests(unittest.TestCase):
    def test_exact_recorded_paths_targets_and_counterfactuals(self):
        for layout, delay in product(range(4), audit.DELAYS):
            slot = (layout + 1) % len(audit.FAMILIES)
            draw = reached.draw(121, layout, slot, delay)
            for history in audit.HISTORIES:
                benchmark = list(audit.states(121, layout, slot, history, delay))
                replay = reached.path(draw, commands=draw.forced[history])
                for j, prefix in enumerate(audit.PREFIXES):
                    fork = replay[prefix]
                    menus = [bank[prefix] for bank in draw.menus]
                    actual = audit._branches(fork.world, menus + [menus[0][:1]] * (audit.WORLDS - STARTS))
                    for i in range(STARTS):
                        x, u, menu, y, targets, order = benchmark[j * audit.WORLDS + i]
                        np.testing.assert_array_equal(draw.order[i], order)
                        np.testing.assert_array_equal(draw.targets[i], targets["independent"])
                        np.testing.assert_array_equal(menus[i], menu)
                        np.testing.assert_array_equal(actual[i], y)
                        np.testing.assert_array_equal(fork.readings[:, i], x[:, order])
                        np.testing.assert_array_equal(fork.actions[:, i], u)
                        np.testing.assert_array_equal(fork.rewards[:, i], goals._score(x[1:], targets["independent"]))

    def test_matched_menus_and_whole_vector_replays(self):
        a, b = [reached.draw(62, 2, 1, d) for d in audit.DELAYS]
        np.testing.assert_array_equal(a.world.observation, b.world.observation)
        np.testing.assert_array_equal(a.targets, b.targets)
        np.testing.assert_array_equal(a.order, b.order)
        np.testing.assert_array_equal(a.shuffle, b.shuffle)
        rng = np.random.default_rng(42)
        commands = rng.normal(size=(STEPS, STARTS, 3))
        permuted = a.permute(commands)
        for i in range(STARTS):
            for step, menu in enumerate(a.menus[i]):
                np.testing.assert_array_equal(menu, b.menus[i][step])
                self.assertEqual(len(menu), 19 + 2 * ((i + step) % 2))
                if step < STEPS:
                    self.assertTrue(np.any(np.all(a.forced["random"][step, i] == menu, axis=1)))
            for prefix in audit.PREFIXES:
                self.assertCountEqual(map(tuple, commands[:prefix, i]), map(tuple, permuted[:prefix, i]))
                self.assertFalse(np.array_equal(commands[:prefix, i], permuted[:prefix, i]))
        for history in a.forced:
            np.testing.assert_array_equal(a.forced[history], b.forced[history])
        with self.assertRaises(ValueError):
            reached.path(a)

    def test_full_history_frozen_continuation_matches_short_restoration(self):
        draw = reached.draw(114, 3, 1, 40)
        models = {case: motion.model(98, case) for case in study.MODELS}
        owner = "long-signed-32"
        live = reached.path(draw, net=models[owner])
        for t, fork in live.items():
            action = live[STEPS].actions[t] if t < STEPS else None
            recorded = reached.probe(draw, fork, models, owner=owner, next_action=action)
            world = deepcopy(fork.world)
            untouched = world.observation.copy()
            agents = [ContextAgent(models["original"], "frozen", 0) for _ in range(STARTS)]
            chosen = []
            previous = []
            for i, agent in enumerate(agents):
                agent.connect(7, 2)
                before = np.append(fork.readings[0, i], 0)
                for j in range(t):
                    after = np.append(fork.readings[j + 1, i], fork.rewards[j, i])
                    agent.observe(fork.actions[j, i], after - before, before=before)
                    before = after
                previous.append(before)
                _, predicted = audit.predict(
                    models[owner], fork.readings[:, i], fork.actions[:, i], fork.rewards[:, i], draw.menus[i][t]
                )
                chosen.append(draw.menus[i][t][predicted.sum(1).argmax()])
            independent = np.empty((10, STARTS))
            for j in range(10):
                commands = np.zeros((world.count, world.motors))
                for i, agent in enumerate(agents):
                    commands[i] = chosen[i] if j == 0 else agent.choose(previous[i], draw.menus[i][t + j], horizon=2)
                world.step(commands)
                for i, agent in enumerate(agents):
                    independent[j, i] = goals._score(world.observation[i], draw.targets[i])
                    after = np.append(world.observation[i, draw.order[i]], independent[j, i])
                    agent.observe(commands[i], after - previous[i], before=previous[i])
                    previous[i] = after
            np.testing.assert_array_equal(
                reached.continuation(draw, fork, np.stack(chosen), models["original"]), independent
            )
            for i, row in enumerate(recorded[owner]):
                self.assertEqual(row["first"], independent[0, i])
                self.assertEqual(row["replan2"], independent[:2, i].mean())
                self.assertEqual(row["replan10"], independent[:, i].mean())
            np.testing.assert_array_equal(fork.world.observation, untouched)
            if t < STEPS:
                np.testing.assert_array_equal(live[STEPS].rewards[t], independent[0])


class SavedReachedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())
        cls.data = results.summarize(cls.raw)

    def test_fit_means_and_live_cross_scoring(self):
        self.assertEqual(len(self.raw["runs"]), 6)
        self.assertEqual(self.raw["starts_per_cell"], 32)
        self.assertEqual(len(self.raw["cells"]), 44)
        self.assertEqual(results.report(self.raw), results.OUTPUT.read_text())
        for i, owner in enumerate(DRIVERS):
            for delay in audit.DELAYS:
                indices = [j for j, (src, d, _) in enumerate(self.raw["cells"]) if src in DRIVERS and d == delay]
                self.assertEqual(len(indices), 8)
                fields = self.raw["metrics"] + self.raw["live_extra"]
                for key in ("menu_regret", "first", "replan10", "motion_rmse"):
                    raw = np.array(
                        [[r["rows"][j][i + 1][fields.index(key)] for j in indices] for r in self.raw["runs"]]
                    )
                    expected = np.sqrt((raw**2).mean(1)) if key == "motion_rmse" else raw.mean(1)
                    np.testing.assert_allclose(results.scores(self.data, DRIVERS, key, owner, delay=delay), expected)

    def test_unmatched_physics_and_continuations_fail(self):
        for fault in ("seed", "weight", "condition", "gain", "null", "replan", "support"):
            raw = {**self.raw, "runs": list(self.raw["runs"])}
            run = raw["runs"][0] = deepcopy(self.raw["runs"][0])
            if fault == "seed":
                run["seed"] += 1
            elif fault == "weight":
                run["sha256"]["original"] = "0" * 64
            elif fault == "condition":
                raw["cells"] = raw["cells"][::-1]
            elif fault == "gain":
                run["rows"][0][1][study.METRICS.index("held")] += 0.0001
            elif fault == "null":
                run["rows"][0][1][study.METRICS.index("random_regret")] += 0.0001
            elif fault == "replan":
                i = next(i for i, key in enumerate(study.CELLS) if key[0] in DRIVERS)
                run["rows"][i][1][-1] = 2
            elif fault == "support":
                run["rows"][0][0][1] += 0.001
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                results.summarize(raw)
