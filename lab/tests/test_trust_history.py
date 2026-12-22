"""Audit what the shared scorer can know before taking an action."""

import importlib.util
import unittest

import numpy as np

from lab.continual import screen
from lab.continual.adaptation import deployment, model
from lab.continual.attention import scale, transfer_audit
from lab.continual.context import ContextAgent
from lab.continual.proposal_sampling import menus
from lab.continual.trust import fit, generate, scenes, scoring, spec


def predictor(seed=431):
    base = scale.model(seed, model.BASE)
    return deployment.configure(base, "original")


class History(unittest.TestCase):
    def test_equal_observations_until_evidence_diverges(self):
        rng = np.random.default_rng(9521)
        for family in ("contact", "rotors"):
            world = scenes.Scene(rng, 64, 2, family)
            for t in range(25):
                actions = scenes.proposals(rng, 64, 3, t)[:, 1]
                obs, report, true = world.step(actions)
                first = world.kind[::2]
                twins = (t <= world.event[::2]) & np.isin(first, ("sensor-blip", "outlier"))
                for value in (obs, report):
                    np.testing.assert_array_equal(value[::2][twins], value[1::2][twins])
                onset = (t == world.event) & (world.kind == "outlier")
                if onset.any():
                    self.assertTrue(np.all(true[onset] != report[onset]))
                event = (t == world.event + 1) & (world.kind == "outlier")
                np.testing.assert_array_equal(true[event], report[event])

    def test_future_copies_do_not_change_original(self):
        rng = np.random.default_rng(11)
        scene = scenes.Scene(rng, 16, 3, "lattice")
        control = scene.fork(np.arange(16))
        i = np.arange(16)
        for t in range(24):
            options = scenes.proposals(rng, 16, 2, t)
            y, obs, report, actual = generate.branch(scene, options)
            cmd = options[i, i]
            after = scene.step(cmd)
            check = control.step(cmd)
            for a, b, values in zip(after, check, (obs, report, actual), strict=True):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, values[i, i])
            self.assertTrue(np.all(y[:, len(options[0]) :] == 0))

    def test_agent_agrees_with_original_and_fits_before_reward(self):
        net = predictor()
        for case in ("original", "prior"):
            agent = scoring.Agent(net, scoring.Rule(case, {}), 78)
            reference = ContextAgent(deployment.configure(net, case), "frozen", 78)
            body = screen.body("rover", 78)
            before = np.append(body.observation, 0)
            for side in (agent, reference):
                side.connect(len(before), body.motors)
            for t, options in enumerate(menus(78, body.motors, "radius-square")):
                if t == 33:
                    break
                x, old = transfer_audit.forecast(agent, before, options)
                action = agent.choose(before, options, horizon=2)
                np.testing.assert_array_equal(action, reference.choose(before, options, horizon=2))
                chosen = np.flatnonzero((options == action).all(axis=1))[0]
                reward = body.step(action, ticks=4)
                after = np.append(body.observation, reward)
                old_forecast = net.score(x[[chosen], 0], old)[0]
                for side in (agent, reference):
                    side.observe(action, after - before, before=before)
                row = agent.history[-1]
                self.assertAlmostEqual(row[3], old_forecast)
                self.assertAlmostEqual(row[5], net.score(after[None, :-1], old)[0])
                self.assertEqual(agent.history[:, 0].sum(), min(t + 1, spec.PAST))
                before = after
            agent.connect(len(before) + 1, body.motors)
            self.assertFalse(agent.history.any())

    def test_observation_must_follow_prediction_for_that_action(self):
        agent = scoring.Agent(predictor(), scoring.Rule("original", {}), 1)
        agent.connect(4, 2)
        obs, options = np.zeros(4), np.ones((3, 2))
        with self.assertRaises(ValueError):
            agent.observe(options[0], obs, before=obs)
        action = agent.choose(obs, options, horizon=2)
        with self.assertRaises(ValueError):
            agent.choose(obs, options, horizon=2)
        with self.assertRaises(ValueError):
            agent.observe(-action, obs, before=obs)

    def test_fixed_ties_and_recent_control(self):
        h = np.zeros((2, spec.PAST, len(spec.FIELDS)))
        menu = np.zeros((2, spec.WIDTH, len(spec.COLUMNS)))
        menu[:, :2, 0] = 1
        menu[:, 0, 1:3] = 1
        menu[:, 1, 3:] = 1
        over = np.ones(menu.shape[:2])
        self.assertEqual(fit.constant(menu, over)[0]["weight"], 0)
        h[:, -2:, 0] = 1
        h[0, -1, 2] = 1
        h[1, -1, 3] = 1
        np.testing.assert_array_equal(scoring.Rule("recent", {}).index(h, menu), [1, 0])
        np.testing.assert_array_equal(scoring.choose(menu, -np.ones_like(over)), [0, 0])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_generator_matches_independent_single_agent(self):
        import torch

        from lab.continual.trust.batched import BatchAgent

        torch.set_num_threads(1)
        rng = np.random.default_rng(8617)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        with torch.inference_mode():
            for device in devices:
                for layout in range(4):
                    scene = scenes.Scene(rng, 16, layout, "contact")
                    net = predictor()
                    before = np.append(scene.body.observation[0], 0)
                    batch = BatchAgent(net, scene.body.observation, scene.body.motors, device)
                    agent = scoring.Agent(net, scoring.Rule("original", {}), 42)
                    agent.connect(len(before), scene.body.motors)
                    for t in range(22):
                        options = scenes.proposals(rng, 16, scene.body.motors, t)
                        menu = batch.forecast(options)
                        m, _, _ = agent.predict(before, options[0])
                        np.testing.assert_allclose(m, menu[0], rtol=2e-9, atol=2e-10)
                        chosen = scoring.choose(menu, scoring.endpoints(menu)[1])
                        action = agent.choose(before, options[0], horizon=2)
                        np.testing.assert_array_equal(action, options[0, chosen[0]])
                        x, r, _ = scene.step(options[np.arange(16), chosen])
                        batch.observe(chosen, x, r)
                        after = np.append(x[0], r[0])
                        agent.observe(action, after - before, before=before)
                        np.testing.assert_allclose(agent.history, batch.history[0], rtol=2e-9, atol=2e-10)
                        before = after
