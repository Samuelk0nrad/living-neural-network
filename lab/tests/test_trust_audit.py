"""Independent checks on Round 10 timing, counterfactual labels and fit-level inference.

Use synthetic arrays, random networks and development starts only. No result file is read.
"""

import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from itertools import permutations
from math import comb
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval, motion_check
from lab.continual.adaptation import deployment, model
from lab.continual.attention import scale
from lab.continual.context import ContextAgent
from lab.continual.trust import (
    choices,
    common,
    fit,
    generate,
    horizon,
    scenes,
    scoring,
    spec,
    visits,
)
from lab.worlds.base import DT


def _observer(net, before, motors):
    agent = ContextAgent(net, "frozen", 0)
    agent.connect(len(before), motors)
    return agent


def _tape():
    n = int(np.prod(choices.SHAPE))
    k = np.arange(n)
    history = np.zeros((n, 16, 8))
    history[:, -2:, 0] = 1
    history[k, -2, 2 + (k // 8 + k) % 2] = 1
    menu = np.zeros((n, 21, 5))
    width = np.tile([19, 21, 19, 21, 19, 21, 19, 21], n // 8)
    menu[:, :, 0] = np.arange(21) < width[:, None]
    menu[:, 0, 1:3] = 1
    live = (k % 3 != 0).astype(int)
    menu[k, live, 3:] = 1
    # A dummy zero in a padded slot would beat every actual command.
    rewards = np.random.default_rng(42).uniform(-1, -0.1, (n, 21)) * menu[..., 0]
    return {"history": history, "menu": menu, "rewards": rewards, "live": live, "cross": np.zeros(n, dtype=int)}


class Audit(unittest.TestCase):
    def test_native_labels_and_observer_inputs_on_ordinary_and_delayed_visits(self):
        self.assertEqual(DT, 0.02)
        seed = 42031
        live = deployment.configure(scale.model(411, model.BASE), "original")
        cross = deployment.configure(model.factory(87, model.RECIPES["fit-cross"].architecture), "original")
        nets = {"original": live, "fit-cross": cross}
        # At command 124 the tanks change target between the two held intervals.
        for name, delay, checks in (("rover", 0, (8, 31)), ("tanks", 40, (124, 125))):
            cells, stats = common.replay(nets, name, seed, delay, checks=checks)
            body = motion_check.body(name, seed)
            previous = np.zeros(body.motors)
            before = np.append(body.observation, 0)
            agents = [_observer(net, before, body.motors) for net in (deployment.configure(live, "prior"), live, cross)]
            rewards, budget = [], 0
            for step, raw in enumerate(command_interval.proposals(seed, body.motors, 4, "budget")):
                options = raw * np.abs(raw).max(1, keepdims=True)
                budget += len(options)
                action = agents[1].choose(before, options, horizon=2)
                if step in checks:
                    row = cells[checks.index(step)]
                    self.assertEqual(len(options), 19 + 2 * (step % 2))
                    prior, corrected, alt = [a.forecasts(before, options, horizon=2) for a in agents]
                    np.testing.assert_allclose(
                        row["menu"][: len(options), 1:], np.column_stack((prior, corrected)), atol=1e-14, rtol=0
                    )
                    self.assertEqual(row["menu"][: len(options), 1:3].sum(1).argmax(), prior.sum(1).argmax())
                    np.testing.assert_array_equal(action, options[row["live"]])
                    self.assertEqual(row["cross"], alt.sum(1).argmax())
                    np.testing.assert_allclose(row["history"][-min(step, 16) :, 1], rewards[-16:], atol=1e-14)
                    for j, candidate in enumerate(options):
                        # Reconstruct the physical queue manually, one 20 ms tick at a time.
                        trial = deepcopy(body)
                        ticks = [trial.step(previous if t < delay // 20 else candidate, ticks=1) for t in range(8)]
                        self.assertAlmostEqual(row["rewards"][j], sum(ticks) / 8, places=14)
                if delay:
                    reward = (body.step(previous, ticks=2) + body.step(action, ticks=2)) / 2
                else:
                    reward = body.step(action, ticks=4)
                rewards.append(reward)
                after = np.append(body.observation, reward)
                for a in agents:
                    a.observe(action, after - before, before=before)
                previous, before = action, after
            self.assertEqual((stats["decisions"], budget), (250, 5000))
            self.assertEqual(stats["mean"], np.mean(rewards))
            self.assertEqual(stats["crashes"], body.crashes)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_replanning_against_separate_numpy_agents_on_false_and_real_reversals(self):
        import torch

        from lab.continual.trust.batched import BatchAgent

        torch.set_num_threads(1)
        n = 16
        rng = np.random.default_rng(8648)
        net = deployment.configure(scale.model(411, model.BASE), "original")
        world = scenes.Scene(rng, n, 2, "contact")
        motors = world.body.motors
        i = int(np.flatnonzero((world.kind == "outlier") & (world.event == 8))[0])
        self.assertEqual(world.kind[i + 1], "reversal")
        before = np.append(world.body.observation[i], 0)
        agents = [_observer(a, before, motors) for a in (deployment.configure(net, "prior"), net)]
        with torch.inference_mode():
            batch = BatchAgent(net, world.body.observation, motors, "cpu")
            for t in range(8):
                options = scenes.proposals(rng, n, motors, t)
                choice = batch.forecast(options)[:, : options.shape[1], 3:].sum(2).argmax(1)
                action = options[np.arange(n), choice]
                reading, report, _ = world.step(action)
                batch.observe(choice, reading, report)
                after = np.append(reading[i], report[i])
                for a in agents:
                    a.observe(action[i], after - before, before=before)
                before = after
            candidates = scenes.proposals(rng, n, motors, world.time)
            menu = batch.forecast(candidates)
            held, _, _, first = generate.branch(world, candidates)
            tails = horizon.continuation(world, batch, candidates, menu, first, np.random.default_rng(993))

        pair = [a.forecasts(before, candidates[i], horizon=2).sum(1).argmax() for a in agents]
        self.assertNotEqual(*pair)
        self.assertEqual(world.time, 8)
        for j in (i, i + 1):
            np.testing.assert_array_equal(tails["indices"][j], pair)
            for side, index in enumerate(pair):
                branch = world.fork(np.array([j]))
                agent = deepcopy(agents[1])
                obs = before
                stream = np.random.default_rng(993)
                track = []
                action = candidates[j, index]
                for t in range(10):
                    if t:
                        future = scenes.proposals(stream, n, motors, branch.time)[j]
                        action = agent.choose(obs, future, horizon=2)
                    x, reported, true = branch.step(action[None])
                    track.append(true[0])
                    if t == 0:
                        self.assertEqual(bool(true[0] != reported[0]), j == i)
                        second = deepcopy(branch).step(action[None])[2][0]
                        self.assertAlmostEqual(held[j, index], (true[0] + second) / 2, places=14)
                    # In this replay only the simulator's reported value reaches the controller.
                    new = np.append(x[0], reported[0])
                    agent.observe(action, new - obs, before=obs)
                    obs = new
                for length in (2, 10):
                    self.assertAlmostEqual(tails[f"return{length}"][j, side], np.mean(track[:length]), places=14)

    def test_history_and_binary_controls_against_exhaustive_permutations(self):
        shape = (2, 2, 4, 8)
        rules = {k: scoring.Rule(k, {}) for k in ("original", "prior", "recent")}
        with patch.object(choices, "SHAPE", shape):
            data = _tape()
            recent = choices.projections(data, rules)["recent"]
        rows = np.arange(np.prod(shape)).reshape(shape)
        live, rewards = data["live"], data["rewards"]
        best = np.where(data["menu"][:, :, 0], rewards, -np.inf).max(1)
        prior_loss, live_loss = best - rewards[:, 0], best - rewards[np.arange(len(best)), live]
        take_live = data["history"][:, -2, 2] == 1
        for body, delay, check in np.ndindex(shape[0], shape[1], shape[-1]):
            group = rows[body, delay, :, check]
            varied = group[live[group] != 0]
            for label, block in (("shuffle", group), ("assignment", varied)):
                expected = np.mean(
                    [np.where(bits, live_loss[block], prior_loss[block]) for bits in permutations(take_live[block])],
                    axis=0,
                )
                np.testing.assert_allclose(recent[label][block], expected, atol=1e-15)
            same = group[live[group] == 0]
            np.testing.assert_allclose(recent["assignment"][same], prior_loss[same], atol=1e-15)

    def test_bad_indices_masks_and_broadcast_labels_fail_closed(self):
        rules = {k: scoring.Rule(k, {}) for k in ("original", "prior")}
        with patch.object(choices, "SHAPE", (1, 1, 2, 8)):
            data = _tape()
            choices.projections(data, rules)
            for field in ("cross", "live"):
                for bad in (data[field].astype(float), data[field][:, None], np.full(16, 21)):
                    with self.assertRaises(ValueError):
                        choices.projections({**data, field: bad}, rules)
            for bad in (data["rewards"][:, :1], data["rewards"][:1]):
                with self.assertRaises(ValueError):
                    choices.projections({**data, "rewards": bad}, rules)
            data["cross"][1] = -1  # Otherwise NumPy silently picks the valid last command.
            with self.assertRaises(ValueError):
                choices.projections(data, rules)
            data["cross"][1] = 0
            data["menu"][0, -1, 0] = 0.5
            with self.assertRaises(ValueError):
                choices.projections(data, rules)

    def test_changed_continuation_payload_requires_a_new_digest(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(generate, "folder", return_value=Path(temp)):
            data = _tape()
            h, m, y = (data[key][:2] for key in ("history", "menu", "rewards"))
            indices = np.array([[0, 0], [0, 1]])
            values = np.array([[0.2, 0.2], [0.1, -0.5]])
            arrays = {"indices": indices, "return2": values, "return10": values.copy(), "source": np.array("source")}
            info = {"init": 12, "rows": 2, "source": "source", "sha256": generate.digest(arrays)}
            (Path(temp) / "tails.json").write_text(json.dumps(info))
            np.savez(Path(temp) / "tails.npz", **arrays)
            (_, _, labels), _ = fit.targets(12, "switch-replan2", (h, m, y), "source")
            np.testing.assert_array_equal(labels[np.arange(2)[:, None], indices], values)
            values[1, 1] = 0.4  # Still finite, agreement preserved, same menus, wrong label.
            np.savez(Path(temp) / "tails.npz", **arrays)
            with self.assertRaises(ValueError):
                fit.targets(12, "switch-replan2", (h, m, y), "source")

    def test_fits_ties_bootstrap_and_holm_family(self):
        self.assertEqual(spec.FITS, tuple(range(1000, 1012)))
        self.assertEqual([s for i in spec.FITS for s in common.P.seeds(i)], list(range(170000, 170096)))
        self.assertEqual(choices.SHAPE, (11, 2, 8, 8))
        cases = ("switch-value", "sequence-value", "relative-regret")
        self.assertEqual(visits.NOMINATED, cases)
        shape = (12, *choices.SHAPE)
        baseline = (np.arange(12) / 64 + 0.25).reshape(-1, 1, 1, 1, 1) + np.zeros(shape)

        def block(x):
            return {"cost": x, "shuffle": x, "index": np.zeros(shape, dtype=int)}

        records = {k: block(baseline) for k in ("original", "prior")}
        # Independent binary fractions ensure exact ties, even after aggregation.
        draws = np.random.default_rng(10109).integers(12, size=(20000, 12))
        for counts in (((10, 1), (9, 0), (10, 2)), ((10, 2),) * 3):
            expected, p = {}, {}
            for case, (wins, losses) in zip(cases, counts, strict=True):
                n = wins + losses
                delta = np.array([-1] * wins + [1] * losses + [0] * (12 - n)) / 16
                x = baseline + delta[:, None, None, None, None]
                x[:, [choices.BODIES.index(k) for k in choices.EXTRA]] = 1
                records[case] = block(x)
                expected[case] = delta
                p[case] = sum(comb(n, k) for k in range(losses + 1)) / 2**n
            table = choices.group(records, choices.MAIN)
            order = sorted(cases, key=p.get)
            for case, (wins, losses) in zip(cases, counts, strict=True):
                row = table[case]
                contrast = row["contrasts"]["original"]
                self.assertEqual((contrast["lower"], contrast["higher"], contrast["p"]), (wins, losses, p[case]))
                np.testing.assert_array_equal(contrast["diff"], expected[case])
                interval = np.percentile(expected[case][draws].mean(1), [2.5, 97.5])
                np.testing.assert_allclose([contrast["low"], contrast["high"]], interval)
                adjusted = max((3 - j) * p[k] for j, k in enumerate(order[: order.index(case) + 1]))
                self.assertEqual(row["holm"], adjusted)
                self.assertEqual(row["pass"], wins >= 10 and interval[1] < 0 and adjusted < 0.05)
