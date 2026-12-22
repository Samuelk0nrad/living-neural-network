"""Verify autonomous takeovers, shadow interventions and paired inference without training."""

import importlib.util
import unittest

import numpy as np

from lab.continual.adaptation import deployment, model
from lab.continual.attention import scale
from lab.continual.trust import recovery, reliability, scoring


def _fixture():
    world, _, replace, values, digest = recovery.schedule(73, 1, count=2)
    n = len(world.goal)
    full = n, 4, len(recovery.CASES)
    half = n, 2, len(recovery.CASES)
    exposure = [next((j + 1 for j in range(64) if replace[t + j, i]), 64) for i, t in enumerate(world.event)]
    noisy = [np.where(replace[t : t + 64, i], values[t : t + 64, i], 0).mean() for i, t in enumerate(world.event)]
    return {
        "score": np.zeros(full),
        "early": np.zeros(full),
        "late": np.zeros(full),
        "prefix": np.zeros(n),
        "unreliable": np.broadcast_to(np.array(noisy)[:, None, None], half).copy(),
        "action": np.zeros(full, dtype=np.uint8),
        "exposure": np.asarray(exposure, dtype=np.uint8),
        "diverged": np.full(half, 64, dtype=np.uint8),
        "changed": np.zeros((n, 4, 2), dtype=np.uint8),
        "draws": np.array(digest),
        "trace": np.array("ae" * 32),
    }


class _Forced:
    """Lock both observers to the same action, preserving each one's own fit."""

    def index(self, history, menu):
        return np.array([self.choice])


def _single(net, rule, world, menus, hit, draws, channel, shadow):
    """Independent NumPy replay using two separate one-body agents."""
    controller = _Forced()
    observers = [scoring.Agent(net, controller, 1) for _ in range(2)]
    before = [np.append(world.body.observation[0], 0)] * 2
    for observer in observers:
        observer.connect(len(before[0]), world.body.motors)
    event = world.event[0]
    track = []
    for t, options in enumerate(menus):
        own, other = observers
        menu = own.predict(before[0], options)[0][None]
        if t < event:
            action = scoring.choose(menu, scoring.endpoints(menu)[0])[0]
        else:
            source = other if shadow else own
            action = rule.index(source.history[None], menu)[0]
        controller.choice = action
        for i, observer in enumerate(observers):
            np.testing.assert_array_equal(observer.choose(before[i], options, horizon=2), options[action])
        reading, _, truth = world.step(options[[action]])
        for i, observer in enumerate(observers):
            bad = channel >= 2 if t < event else (channel % 2) != i
            report = draws[t] if bad and hit[t] else truth[0]
            after = np.append(reading[0], report)
            observer.observe(options[action], after - before[i], before=before[i])
            before[i] = after
        if t >= event:
            track.append((action, truth[0], before[0][-1]))
    return np.asarray(track)


class Recovery(unittest.TestCase):
    def test_rounding_allowance_is_limited_to_cpu_forecasts(self):
        x = np.array([0.1, np.nextafter(0.1, 1)])
        self.assertTrue(recovery._same_forecast(x[:1], x[1:], "cpu"))
        self.assertFalse(recovery._same_forecast(x[:1], x[1:], "cuda"))
        self.assertFalse(recovery._same_forecast(x[:1], x[1:] + 1e-10, "cpu"))
        with self.assertRaises(ValueError):
            recovery._mates(np.array([True]), x)

    def test_schedule_balances_each_timing_and_uses_a_separate_stream(self):
        self.assertNotEqual(reliability.STREAM, recovery.STREAM)
        self.assertEqual((recovery.STREAM, recovery.BOOTSTRAP), (10073, 10074))
        world, menus, hit, noise, digest = recovery.schedule(19, 0)
        self.assertEqual(len(world.goal), 192)
        self.assertEqual(len(menus), 89)
        self.assertEqual(hit.shape, noise.shape)
        self.assertTrue(np.all(np.abs(noise) <= 1))
        self.assertEqual(digest, recovery.schedule(19, 0)[-1])
        self.assertNotEqual(digest, recovery.schedule(19, 1)[-1])
        for t, menu in enumerate(menus):
            self.assertEqual(menu.shape, (192, 19 + 2 * (t % 2), 4))
        for goal in reliability.GOALS:
            for delay in (1, 3):
                for event in (24, 25):
                    mask = (world.body._delay[:, 0] == delay) & (world.kind == goal) & (world.event == event)
                    self.assertEqual(mask.sum(), 16)

    def test_opposite_reports_follow_the_same_actor_even_after_paths_diverge(self):
        y = np.array([[0.4, 0.1, -0.2, -0.3], [0.2, -0.9, 0.8, -0.1]])
        own, opposite = recovery.reports(y, np.array([True, False]), np.array([-0.65, 0.33]))
        np.testing.assert_array_equal(own[0], [0.4, -0.65, -0.2, -0.65])
        np.testing.assert_array_equal(opposite[0], [-0.65, 0.1, -0.65, -0.3])
        np.testing.assert_array_equal(own[1], y[1])
        np.testing.assert_array_equal(opposite[1], y[1])
        self.assertFalse(np.array_equal(opposite[0], own[0, reliability.PAIR]))
        with self.assertRaises(ValueError):
            recovery.reports(y, np.array([1, 0]), np.zeros(2))

    def test_summary_rejects_leaks_or_wrong_fork(self):
        case = recovery.CASES.index
        data = _fixture()
        recovery.validate_run(data, 73, 1, 2)
        for key, index, value in (
            ("action", (0, 0, 0), 1),
            ("action", (0, slice(None), case("rank-shadow")), 3),
            ("action", (0, slice(None), 0), 19),
            ("diverged", (1, 0, case("prior")), 31),
            ("diverged", (1, 1, 0), 0),
            ("exposure", (1,), 0),
            ("changed", (2, 1, 1), 64),
            ("score", (0, 1, 0), np.nan),
            ("score", (0, slice(None), case("rank")), 0.1),
            ("score", (0, slice(None), case("menu")), 0.99),
            ("unreliable", (0, 0, case("menu")), 0.99),
            ("early", (1, 1, case("noisy")), 0.4),
            ("late", (1, 1, case("prior")), 0.2),
            ("prefix", (2,), 1.1),
        ):
            modified = {k: a.copy() for k, a in data.items()}
            modified[key][index] = value
            with self.assertRaises(ValueError):
                recovery.validate_run(modified, 73, 1, 2)
        with self.assertRaises(ValueError):
            recovery.validate_run(data, 74, 1, 2)

    def test_fit_level_sign_intervals_and_holm_family_for_positive_reward(self):
        scores = np.zeros((12, len(recovery.CASES)))
        case = recovery.CASES.index
        scores[:, case("menu")] = np.array([-4] * 10 + [1] * 2) / 32
        scores[:, case("noisy")] = np.array([2] * 10 + [0] * 2) / 32
        scores[:, case("noisy-menu")] = -1 / 32
        scores[:, case("rank-shadow")] = np.array([-1] * 9 + [0] * 3) / 32
        scores[:, case("noisy-shadow")] = 3 / 32
        draws = np.random.default_rng(10074).integers(12, size=(20000, 12))
        table = recovery.tests(scores, draws)
        self.assertEqual(len(table), 5)
        rank = table["rank", "menu"]
        self.assertEqual((rank["wins"], rank["losses"]), (10, 2))
        self.assertEqual(rank["p"], 79 / 4096)
        self.assertEqual(rank["holm"], 158 / 4096)
        self.assertTrue(rank["pass"])
        change = -scores[:, case("menu")]
        np.testing.assert_allclose([rank["low"], rank["high"]], np.percentile(change[draws].mean(1), [2.5, 97.5]))
        self.assertEqual(table["noisy", "rank"]["p"], 1 / 1024)
        self.assertEqual(table["noisy", "noisy-menu"]["holm"], 5 / 4096)
        self.assertFalse(table["rank", "rank-shadow"]["pass"])
        self.assertFalse(table["noisy", "noisy-shadow"]["pass"])

    def test_marginal_means_keep_actors_and_fits_separate(self):
        fit, layout, path, channel, case = np.ogrid[:12, :2, :192, :4, :8]
        score = fit + 2 * layout + 4 * (path >= 96) + 8 * (channel == 2) + 16 * case
        data = {"score": score, "early": score - 1, "late": score + 2, "unreliable": score[..., 1::2, :] - 4}
        table = recovery.blocks(data)
        expected = np.arange(12)[:, None] + np.arange(8)[None, :] * 16
        for key, constant in (
            ("All", 5),
            ("Reported", 3),
            ("20 ms", 3),
            ("60 ms", 7),
            (reliability.CHANNELS[2], 11),
            ("shifted", 5),
            ("3 sensors, 4 motors", 4),
        ):
            np.testing.assert_array_equal(table[key], expected + constant)
        np.testing.assert_array_equal(table["Final minus early"], 3)

    def test_change_in_initial_reporting_quality_compares_same_incoming_channel(self):
        x = np.arange(12 * 8).reshape(12, 1, 1, 1, 8)
        early = x + np.array([3, 5, 11, 19])[:, None]
        late = x + np.array([0, 9, 1, 7])[:, None]
        table = recovery.carryover({"early": early, "late": late})
        c = reliability.CHANNELS
        clean, unreliable = table[c[2], c[0]], table[c[1], c[3]]
        for (start, end), expected in ((clean, (8, 1)), (unreliable, (-14, 2))):
            self.assertEqual(start.shape, (12, 8))
            np.testing.assert_array_equal(start, expected[0])
            np.testing.assert_array_equal(end, expected[1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_numpy_control_and_shadow_replay_on_one_delayed_reversal(self):
        import torch

        torch.set_num_threads(1)
        bank, proposals, mask, replacements, _ = recovery.schedule(74, 0, count=2)
        i = int(np.flatnonzero((bank.kind == "reversal") & (bank.event == 25) & (bank.body._delay[:, 0] == 3))[0])
        world = bank.fork(np.array([i]))
        options = [menu[[i]] for menu in proposals]
        coin = mask[:, [i]]
        coin[25:29] = False
        coin[29] = True
        values = replacements[:, [i]]
        net = deployment.configure(scale.model(411, model.BASE), "original")
        rule = scoring.Rule("recent", {})
        with torch.inference_mode():
            obs, _ = recovery.prefix(net, world, options[:25], coin[:25], values[:25], "cpu")
            past, history = obs.past.clone(), obs.history.copy()
            drives = [
                recovery.drive(world, obs, options[25:], coin[25:], values[25:], rule, shadow=shadow)
                for shadow in (False, True)
            ]
            self.assertTrue(torch.equal(obs.past, past))
            np.testing.assert_array_equal(obs.history, history)
        self.assertEqual(world.time, 25)
        np.testing.assert_array_equal(drives[0][0][:5], drives[1][0][:5])
        self.assertTrue(np.any(drives[1][-1] > 0))
        for shadow, channel in ((False, 1), (True, 1), (True, 2)):
            x = _single(
                net, rule, bank.fork(np.array([i])), [m[0] for m in options], coin[:, 0], values[:, 0], channel, shadow
            )
            for col in range(3):
                np.testing.assert_array_equal(drives[shadow][col][:, 0, channel], x[:, col])
