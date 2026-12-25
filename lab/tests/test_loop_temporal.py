"""Temporal objectives stay private, match fixed horizons and receive actual next-batch credit."""

import json
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import temporal as t


class Design(TestCase):
    def test_matched_schedules_and_separate_starts(self):
        used, visits = set(), set()
        for i in t.cohort.FITS:
            cfg = t.recipe("learned", i)
            self.assertEqual((cfg.batch, cfg.steps, cfg.updates, cfg.auxiliary), (24, 64, 512, 0.065))
            for k in t.ARMS:
                self.assertEqual(t.recipe(k, i), replace(cfg, clock="motor_only", auxiliary=0) if k == "motor" else cfg)
            seeds = set(range(cfg.stream, cfg.stream + cfg.updates))
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)
            self.assertEqual(len(t.starts(i)), 8)
            self.assertTrue(visits.isdisjoint(t.starts(i)))
            visits.update(t.starts(i))
        self.assertTrue(used.isdisjoint(visits))
        with self.assertRaises(ValueError):
            t.path("learned", 1200)

    def test_fixed_impulses_and_layout_preserving_controls(self):
        cfg = t.recipe("learned", 1240)
        p = np.random.default_rng(174).dirichlet(np.ones(32), size=cfg.updates).astype("f")
        p[0] = 1 / 32
        shuffled = t.fixed("shuffled", cfg, p)
        mean = t.fixed("mean", cfg, p)
        for control in (shuffled, mean):
            np.testing.assert_array_equal(control[0], p[0])
            np.testing.assert_allclose(control[1:].astype(float).mean(0), p[1:].astype(float).mean(0), atol=1e-8)
        np.testing.assert_array_equal(mean[1:], np.broadcast_to(mean[1], mean[1:].shape))
        self.assertFalse(np.array_equal(shuffled, p))
        np.testing.assert_array_equal(shuffled, t.fixed("shuffled", cfg, p))
        for j in range(1, 9):
            self.assertCountEqual(map(tuple, p[j::8]), map(tuple, shuffled[j::8]))
        for k, size in (("short", 4), ("long", 32)):
            fixed = t.fixed(k, cfg)
            expected = np.zeros(32)
            expected[:size] = 1 / size
            info = t.profile(fixed[0])
            np.testing.assert_array_equal(info["impulse"], expected)
            self.assertEqual(info["duration_ms"], size * 40)
            self.assertEqual(info["reward_ms"], (size + 1) * 20)
        uniform = t.profile(t.fixed("uniform", cfg)[0])
        self.assertEqual(uniform["duration_ms"], 660)
        self.assertAlmostEqual(uniform["reward_ms"], 350)
        self.assertTrue((np.diff(uniform["impulse"]) < 0).all())
        self.assertAlmostEqual(sum(uniform["impulse"]), 1)
        with self.assertRaises(ValueError):
            t.fixed("mean", cfg)
        with self.assertRaises(ValueError):
            t.profile(np.ones(32))

    def test_trial_validation_resampling_and_markdown(self):
        values = np.zeros((len(t.METHODS), 11, 2, 8, len(t.streaming.FIELDS)))
        values[..., 5] = 2
        j = t.METHODS.index("learned")
        values[j, :7, ..., 0] = 0.125
        values[j, 7:, ..., 0] = -0.25
        meta = {"bodies": t.archive.BODIES}
        t.check({"values": values, **meta}, meta)
        with self.assertRaises(ValueError):
            t.check({"values": values, **meta}, {"bodies": t.archive.BODIES[::-1]})
        with self.assertRaises(ValueError):
            t.check({"values": values[:-1], **meta}, meta)
        schedule = {
            "applied": np.full((t.STEPS, t.EVENTS), 1 / t.EVENTS),
            "derivatives": np.zeros((t.STEPS - 1, t.EVENTS)),
            "packets": np.arange(t.STEPS) % 33,
        }
        study = t.summarize([values] * 12, [schedule] * 12)
        self.assertEqual(sum(study["packet_counts"]), t.STEPS * 12)
        self.assertEqual(set(study["tests"]), set(t.METHODS) - {"learned"})
        for key, test in study["tests"].items():
            self.assertEqual(test["gain"], 0.125)
            self.assertTrue(test["passed"])
            self.assertEqual(test["positive"], 12)
            self.assertAlmostEqual(test["adjusted"], 7 / 4096)
            self.assertEqual(study["transfer"][key]["gain"], -0.25)
        self.assertIn("0.1250", t.results(json.loads(json.dumps(study, allow_nan=False))))
        with self.assertRaises(ValueError):
            t.summarize([values] * 11, [schedule] * 11)


@skipUnless(find_spec("torch"), "Training environment required")
class TimeWeights(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop

        self.cfg = replace(t.recipe("learned", 1240), stream=1053000, batch=3, width=8, updates=5)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(319)
            self.net = Loop(self.cfg.width, attention=True, change=40.0)

    def test_ages_cover_endpoints_and_pair_members_reuse_the_same_noise(self):
        import torch

        from lab.continual.loop import effect_learning
        from lab.continual.loop import temporal_learning as learn

        sample = t.interference.draw(self.cfg, (6, 3), 1053333)
        env, _, alternatives = sample
        original = alternatives[0].clone()
        for j in range(33):
            alternatives[1, 0, 0, 0] = 2 * (j + 0.5) / 33 - 1
            self.assertEqual(learn.packet_index(alternatives, 64), j)
        for j in (0, 1, 31, 32):
            alternatives[1, 0, 0, 0] = 2 * (j + 0.5) / 33 - 1
            at, reward, raw, bounded, query = learn.question(self.net, self.cfg, sample)
            self.assertEqual(at, j)
            inputs, commands, motion, trace = query
            torch.testing.assert_close(commands[1:], original[:2], atol=0, rtol=0)
            torch.testing.assert_close(inputs[6], env.noise[j - j % 2], atol=0, rtol=0)
            self.assertFalse(any(v.requires_grad for v in (*inputs, commands, motion, trace)))
            self.assertEqual(tuple(trace.shape), (6, 32, 3, 1))
            values, _, scores = t.interference.gradients(self.net, self.cfg, sample)
            torch.testing.assert_close(raw, values[0], atol=0, rtol=0)
            torch.testing.assert_close(bounded, values[1], atol=0, rtol=0)
            torch.testing.assert_close(reward, scores[0], atol=0, rtol=0)
            weights = torch.as_tensor(t.fixed("short", self.cfg)[0])
            fixed, win = effect_learning.targets(trace[:, :4], inputs[3], 4, True)
            torch.testing.assert_close(learn.labels(trace, weights), (fixed, win), atol=0, rtol=0)
            terms, _ = t.interference.forecasts(self.net, (*inputs, win, commands, motion, fixed))
            expected = t.interference.vector_gradient(self.net, terms[2] + 63 * terms[1])
            gradient, _ = learn.auxiliary(self.net, query, weights)
            torch.testing.assert_close(gradient, expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            learn.packet_index(alternatives, 31)

    def test_tied_wins_and_mixture_at_a_sampled_duration(self):
        import torch

        from lab.continual.loop import temporal_learning as learn

        trace = torch.zeros(6, 32, 1, 1, requires_grad=True)
        with torch.no_grad():
            trace[0, 0] = 1
            trace[0, 1] = -1
            trace[0, 2] = -1
        weights = torch.tensor([0.25, 0.5, 0.25] + [0.0] * 29, requires_grad=True)
        change, win = learn.labels(trace, weights)
        self.assertAlmostEqual(change[0].detach().item(), 0.25 - 0.25 / 3)
        self.assertAlmostEqual(win.detach().item(), 0.5)
        win.sum().backward()
        torch.testing.assert_close(weights.grad[:3], torch.tensor([1.0, 0.5, 0.0]))
        self.assertIsNone(trace.grad)

    def test_replay_applied_weights_matches_every_parameter(self):
        import torch

        from lab.continual.loop import temporal_learning as learn

        clone = deepcopy(self.net)
        info = learn.optimize(self.net, self.cfg)
        same = learn.optimize(clone, self.cfg, info["applied"])
        self.assertEqual(info["history"], same["history"])
        self.assertEqual(info["packets"], same["packets"])
        self.assertEqual(np.shape(info["derivatives"]), (self.cfg.updates - 1, t.EVENTS))
        self.assertGreater(np.std(info["applied"]), 0)
        for a, b in zip(self.net.parameters(), clone.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            learn.optimize(self.net, self.cfg, [])

    def test_full_meta_gradient_matches_numerical_next_batch_steering(self):
        import torch
        from torch.nn.utils import parameters_to_vector, vector_to_parameters

        from lab.continual.loop import temporal_learning as learn

        original_dtype = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original_dtype)
        torch.set_default_dtype(torch.float64)
        net = self.net.double()
        sample = t.interference.draw(self.cfg, (6, 3), 1053300)
        probe = t.interference.draw(self.cfg, (4, 2), 1053301)
        _, _, _, motor, query = learn.question(net, self.cfg, sample)
        theta = parameters_to_vector(net.parameters()).detach().clone()
        logits = torch.linspace(-0.2, 0.3, t.EVENTS, requires_grad=True)
        moments = (motor * 0.1, 0.001 * motor.square() + 1e-12)
        frozen = deepcopy(net)

        def candidate(actor, levels):
            forecast, _ = learn.auxiliary(actor, query, levels.softmax(0))
            gradient = motor + self.cfg.auxiliary * forecast
            return t.teaching.step(theta, gradient, moments, 2, 0.0004)[0]

        updated = candidate(net, logits)
        vector_to_parameters(updated.detach(), net.parameters())
        outer_loss = -t.interference.rollout(net, *probe[:2])[0]
        raw = t.interference.vector_gradient(net, outer_loss)
        derivative = torch.autograd.grad(updated, logits, grad_outputs=raw)[0]
        self.assertGreater(derivative.norm().item(), 1e-9)
        self.assertAlmostEqual(derivative.sum().item(), 0, places=12)

        def measured(levels):
            actor = deepcopy(frozen)
            vector_to_parameters(candidate(actor, levels), actor.parameters())
            with torch.no_grad():
                return -t.interference.rollout(actor, *probe[:2])[0]

        for j in (0, 3, 12, 31):
            step = torch.zeros_like(logits)
            step[j] = 1e-4
            fd = (measured(logits.detach() + step) - measured(logits.detach() - step)) / 2e-4
            torch.testing.assert_close(derivative[j], fd, rtol=1e-5, atol=2e-11)

    def test_archive_replay_and_prior_weights(self):
        original = t.recipe

        def short(arm, i):
            return replace(original(arm, i), stream=1053600, updates=2, batch=3)

        with TemporaryDirectory() as root, patch.object(t, "ROOT", Path(root)), patch.object(t, "recipe", short):
            for k in ("learned", "mean"):
                t.fit((k, 1240, False, False))
                t.fit((k, 1240, True, False))
                t.fit((k, 1240, False, True))
            with self.assertRaises(FileExistsError):
                t.fit(("learned", 1240, False, False))
            with np.load(t.path("learned", 1240), allow_pickle=False) as src:
                changed = dict(src)
            changed["mix.bias"][0] += 1
            t.archive.output(t.path("learned", 1240), **changed)
            with self.assertRaises(ValueError):
                t.model("mean", 1240)
            with self.assertRaises(ValueError):
                t.fit(("learned", 1240, False, True))
