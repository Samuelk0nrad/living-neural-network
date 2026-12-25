"""Invariant checks for closed-loop proposal studies, extended forecasts and intervention labels."""

from importlib.util import find_spec
from itertools import islice
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check, proposal_sampling, worlds
from lab.continual.attention import transfer_audit
from lab.continual.proposals import (
    analysis,
    budget,
    cable,
    controller,
    dataset,
    fit,
    followup,
    headroom,
    horizon,
    paired,
    policy,
    rerank,
    selection,
    spec,
    timing,
    visits,
)
from lab.continual.trust import integrated, scenes


class ProposalActions(TestCase):
    def test_every_proposed_candidate_is_forecast_once_and_only_issued_actions_enter_memory(self):
        for name in (*fit.CASES, "split", *budget.CASES):
            with self.subTest(case=name):
                seed = 230003
                a = budget.load(1020, name)[0].make_agent(seed)
                body = motion_check.body("quad", seed)
                before = np.append(body.observation, 0.0)
                a.connect(len(before), body.motors)
                for menu in islice(proposal_sampling.menus(seed, body.motors, "radius-square"), 2):
                    saved = menu.copy()
                    with patch.object(transfer_audit, "forecast", wraps=transfer_audit.forecast) as predict:
                        issued = a.choose(before, menu, horizon=2)
                    self.assertEqual(
                        predict.call_count,
                        2 if a.case in ("split", "refine-slope", "hybrid-utility", "hybrid-static") else 1,
                    )
                    self.assertEqual(sum(len(call.args[2]) for call in predict.call_args_list), len(a.last_options))
                    if predict.call_count == 2:
                        self.assertEqual(len(predict.call_args_list[0].args[2]), 9)
                        self.assertIs(predict.call_args_list[1].kwargs["adjustment"], a.pending[-1])
                    np.testing.assert_array_equal(menu, saved)
                    np.testing.assert_array_equal(issued, a.last_options[a.last_index])
                    self.assertGreaterEqual(a.last_index, 0)
                    self.assertFalse(a.last_menu[len(a.last_options) :].any())
                    if a.case not in ("baseline", "solo", "split"):
                        np.testing.assert_array_equal(a.last_options[:9], menu[policy.probe_indices(len(menu))])
                    self.assertFalse(a.last_options[0].any())
                    with self.assertRaises(ValueError):
                        a.choose(before, menu, horizon=2)
                    with self.assertRaises(ValueError):
                        a.observe(issued + 1, before, before=before)
                    reward = body.step(issued, ticks=4)
                    after = np.append(body.observation, reward)
                    a.observe(issued, after - before, before=before)
                    np.testing.assert_array_equal(a.commands[-1], issued)
                    self.assertIsNone(a.pending)
                    self.assertAlmostEqual(a.history[-1, 1], reward)
                    before = after

    def test_split_forecast_matches_original_and_all_short_menus_are_nested(self):
        seed = 212345
        body = motion_check.body("rover", seed)
        before = np.append(body.observation, 0.0)
        agents = {
            name: budget.load(1024, name)[0].make_agent(seed) for name in (*rerank.SOURCES, "split", *budget.CASES)
        }
        for agent in agents.values():
            agent.connect(len(before), body.motors)
        for menu in islice(proposal_sampling.menus(seed, body.motors, "radius-square"), 20):
            base = agents["baseline"]
            cmd = base.choose(before, menu, horizon=2)
            for a in agents.values():
                if a is base:
                    continue
                a.history, a.past, a.commands, a.memory = base.history, base.past, base.commands, base.memory
                a.choose(before, menu, horizon=2)
                a.pending = None
            np.testing.assert_allclose(agents["split"].last_menu, base.last_menu, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(agents["split"].last_options, menu)
            self.assertEqual(agents["split"].last_index, base.last_index)
            np.testing.assert_array_equal(
                agents["wide40"].last_options, agents["wide128"].last_options[: len(menu) + 20]
            )
            for key in rerank.SOURCES:
                full = agents[key]
                short = agents["eleven-" + key]
                indices = (
                    sorted([*policy.probe_indices(len(menu)), 5, len(menu) // 2 + 5])
                    if key == "baseline"
                    else list(range(11))
                )
                np.testing.assert_array_equal(short.last_options, full.last_options[indices])
                np.testing.assert_allclose(short.last_menu[:11], full.last_menu[indices], atol=1e-12, rtol=0)
            r = body.step(cmd, ticks=4)
            after = np.append(body.observation, r)
            base.observe(cmd, after - before, before=before)
            before = after

    def test_shape_change_starts_a_fresh_action_record_and_draws_are_local(self):
        a = controller.load(1020, "direct-select")[0].make_agent(0)
        a.connect(4, 2)
        a.commands[0] = 1
        a.history[0] = 1
        a.connect(4, 2)
        self.assertTrue(a.commands.any())
        a.connect(4, 3)
        self.assertEqual(a.commands.shape, (16, 3))
        self.assertFalse(a.history.any() or a.commands.any())
        with self.assertRaises(ValueError):
            a.choose(np.ones(4), np.zeros((20, 3)), horizon=2)
        with self.assertRaises(ValueError):
            a.choose(np.ones(4), np.zeros((19, 3)), horizon=1)
        with self.assertRaises(ValueError):
            a.choose(np.ones(4), np.zeros((19, 3)), horizon=2, reward=False)

    def test_allocation_uses_paused_physics_and_fresh_starts(self):
        starts = {s for i in spec.FITS for s in visits.P.seeds(i)}
        cost = {s for i in spec.FITS for s in budget.STUDY.seeds(i)}
        follow = {s for i in spec.FITS for s in followup.seeds(i)}
        select = {s for *_, s in selection.targets()}
        self.assertEqual(starts, cost)
        self.assertEqual(len(starts | follow | select), 216)
        self.assertEqual(len(selection.targets()), 528)
        self.assertTrue(set(fit.PRIMARY).issubset(fit.CASES))
        self.assertEqual(len(list(timing.schedule())), 192)
        for name in budget.CASES:
            self.assertEqual(budget.calls(name), {"wide40": 10000, "wide128": 32000}.get(name, 2750))


class MatchedLabels(TestCase):
    def test_same_commands_and_actual_feedback_on_independent_forks(self):
        n = 2 * len(scenes.PAIRS)
        rng = np.random.default_rng(12892)
        world = integrated.Scene(rng, n, 2, worlds.FAMILIES[0])
        m = world.body.motors
        for _ in range(10):
            world.step(rng.uniform(-1, 1, (n, m)))
        before = world.body.observation.copy()
        options = rng.uniform(-1, 1, (n, 3, m))
        targets = horizon.label(world, options)
        np.testing.assert_array_equal(targets["returns"], dataset.label(world, options))
        self.assertEqual(world.time, 10)
        np.testing.assert_array_equal(world.body.observation, before)
        self.assertGreater(np.ptp(targets["hold"] - targets["release"]), 1e-6)
        for kind in horizon.TARGETS:
            for j in range(3):
                child = world.fork(np.arange(n))
                rewards = []
                for t in range(horizon.LENGTH):
                    u = options[:, j] if t < 2 or kind == "hold" else np.zeros((n, m))
                    rewards.append(child.step(u)[2])
                np.testing.assert_allclose(targets[kind][:, j], np.mean(rewards, axis=0), atol=1e-13, rtol=0)

    def test_balanced_assignments_and_ceiling_for_blended_forecasts(self):
        rng = np.random.default_rng(743)
        assignment = rerank.assignment(rng, 256)
        np.testing.assert_array_equal(np.bincount(assignment), [64] * 4)
        np.testing.assert_array_equal(assignment[::2], assignment[1::2])
        with self.assertRaises(ValueError):
            rerank.assignment(rng, 254)
        p = np.array([[0.3, 0.1, 0.2, 100.0]])
        q = np.array([[0.4, 0.31, 0.0, 100.0]])
        np.testing.assert_array_equal(selection.possible(p, q, np.array([[1, 1, 1, 0]])), [[True, True, False, False]])

    def test_sign_threshold_and_separate_intervals(self):
        a = np.arange(12.0)
        diffs = analysis.paired_score(a + 1, a)
        self.assertEqual((diffs["positive"], diffs["low"], diffs["high"]), (12, 1.0, 1.0))
        tests = {name: dict(diffs) for name in fit.PRIMARY}
        tests[fit.PRIMARY[1]].update(positive=9, negative=0)
        tests[fit.PRIMARY[2]].update(low=0.0)
        gate = analysis.gate(tests)
        self.assertEqual([x["passed"] for x in gate.values()], [True, False, False])
        self.assertEqual(gate[fit.PRIMARY[0]]["adjusted"], 3 / 4096)
        with self.assertRaises(ValueError):
            analysis.paired_score(a[:-1], a)

    def test_nested_search_and_fixed_measurements_detect_broken_pairs(self):
        with np.load(headroom.OUTPUT, allow_pickle=False) as data:
            sample = dict(data)
        best, picked = headroom.verify(sample)
        self.assertTrue((best >= picked).all())
        self.assertTrue((np.diff(best, axis=-1) >= 0).all())
        sample["selected"][0, 0, 0, 0, 0] = 20
        with self.assertRaisesRegex(ValueError, "Unscored"):
            headroom.verify(sample)
        with np.load(paired.FILE, allow_pickle=False) as data:
            sample = dict(data)
        paired.check(sample)
        sample["values"][0, 0, 0, 0, 0, 1, paired.FIELDS.index("initial_best")] += 0.01
        with self.assertRaisesRegex(ValueError, "best common probe"):
            paired.check(sample)
        sample["values"][0, 0, 0, 0, 0, 1, paired.FIELDS.index("initial_best")] = sample["values"][
            0, 0, 0, 0, 0, 0, paired.FIELDS.index("initial_best")
        ]
        sample["values"][0, 0, 0, 0, 0, 1, paired.FIELDS.index("gain")] += 0.01
        with self.assertRaisesRegex(ValueError, "common probe"):
            paired.check(sample)

    def test_archived_selector_choices_repeat_on_the_same_states(self):
        with np.load(selection.OUTPUT, allow_pickle=False) as raw:
            data = dict(raw)
        selection.validate(data)
        for key, index in (("returns", (0, 0, 0, 0, 0, 1, 3)), ("menus", (0, 0, 0, 0, 0, 1, 3, 2))):
            orig = data[key][index]
            data[key][index] += 0.123
            with self.assertRaisesRegex(ValueError, "common probe"):
                selection.validate(data)
            data[key][index] = orig
        trial = selection.trial(*selection.targets()[0])
        for k, v in trial.items():
            np.testing.assert_array_equal(data[k][0, 0, 0, 0], v)
        data["menus"][0, 0, 0, 0, 0, 0, 20, 0] = 1
        with self.assertRaisesRegex(ValueError, "budget"):
            selection.validate(data)

    def test_failed_controls_are_excluded_from_the_sign_family(self):
        self.assertEqual(tuple(fit.PRIMARY), ("direct-select", "refine-slope", "hybrid-utility"))
        self.assertEqual(len(fit.LEARNED), 4)
        self.assertFalse(set(budget.CASES) & set(fit.CASES))
        self.assertFalse(set(followup.RESCORED) & set(fit.CASES))
        self.assertEqual(set(fit.PRIMARY) & set(followup.PRIMARY), set(fit.PRIMARY))


class CableTests(TestCase):
    def test_no_response_to_a_change_that_has_yet_to_be_observed(self):
        x = np.zeros((8, 2))
        x[7, 0] = 1
        with self.assertRaisesRegex(ValueError, "unobservable"):
            cable.check_prefix(x, cable.EVENT, before_observation=True)
        cable.check_prefix(x, cable.EVENT, before_observation=False)
        cable.check_prefix(x, cable.EVENT + 1, before_observation=True)
        with np.load(cable.FILE, allow_pickle=False) as raw:
            data = dict(raw)
        cable.check(data)
        data["values"][0, 0, 0, 1, 0, 0, -1] += 0.0004
        with self.assertRaisesRegex(ValueError, "Clean outcomes"):
            cable.check(data)

    @skipUnless(find_spec("torch"), "Requires the optional training environment")
    def test_batched_physics_and_history_match_the_standalone_pilot(self):
        import torch

        from lab.continual.trust import scoring
        from lab.continual.trust.batched import BatchAgent

        torch.set_num_threads(1)
        original, _, draws, _, _, _, _ = cable.schedule(1020, 4, smoke=True)
        for case in cable.CASES:
            with self.subTest(case=case), torch.inference_mode():
                world = original.fork(np.array([1]))
                net, rule, key, w, _ = cable.inputs(1020, case)
                batch = BatchAgent(net, world.observation, 4, "cpu")
                commands = np.zeros((1, 16, 4))
                a = controller.Controller(scoring.Controller(net, rule), key, w).make_agent(897)
                a.connect(world.sensors + 1, 4)
                before = np.append(world.observation[0], 0.0)
                noise = np.random.default_rng([897, controller.NOISE])
                for t in range(5):
                    base = draws[t][[1]]
                    m = base.shape[1] - (1 if key == "solo" else 9)
                    u = noise.uniform(-1, 1, (1, m, 4))
                    opts, idx = cable.decide(batch, rule, key, w, commands, base, u)
                    issued = a.choose(before, base[0], horizon=2)
                    np.testing.assert_allclose(opts[0], a.last_options, atol=1e-9, rtol=0)
                    np.testing.assert_allclose(batch.menu[0], a.last_menu, atol=1e-9, rtol=0)
                    if idx[0] != a.last_index:
                        # Repeated corner commands can tie in a different column after
                        # floating point reductions. The actual command must be identical.
                        self.assertEqual(case, "corners")
                        np.testing.assert_array_equal(opts[0, idx[0]], opts[0, a.last_index])
                    np.testing.assert_allclose(opts[0, idx[0]], issued, atol=1e-9, rtol=0)
                    world.step(issued[None])
                    report = np.array([0.25 * (-1) ** t])
                    after = np.append(world.observation[0], report[0])
                    batch.observe(idx, world.observation.copy(), report)
                    a.observe(issued, after - before, before=before)
                    commands[0, :-1] = commands[0, 1:]
                    commands[0, -1] = issued
                    np.testing.assert_allclose(a.history, batch.history[0], atol=1e-9, rtol=0)
                    before = after
