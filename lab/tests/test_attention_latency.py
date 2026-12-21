"""Verify benchmark boundaries and real call counts without asserting machine speed."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval, control_selection
from lab.continual.attention import latency
from lab.continual.context import ContextAgent


class Probe:
    """Make the two individual score winners differ from the combined winner."""

    history = 40
    reward_window = 44

    def __init__(self):
        self.dynamics = self
        self.memory = []
        self.predicted = []
        self.validity = []
        self.scored = []

    def adjust(self, memory, past):
        self.memory.append((memory.copy(), past.copy()))
        return memory.shape[1] - 2

    def predict(self, past, candidates, *, valid):
        self.validity.append(valid.copy())
        self.predicted.append(candidates.copy())
        sensors = past.shape[-1] - candidates.shape[-1]
        return np.full((len(candidates), sensors), 0.125)

    def score(self, readings, adjustment):
        if readings.shape[-1] != adjustment:
            raise AssertionError("Unexpected sensor shape")
        self.scored.append(readings.copy())
        scores = np.zeros(len(readings))
        scores[1 if len(self.scored) % 2 else 2] = 3
        scores[3] = 2
        return scores


class AttentionLatencyTests(unittest.TestCase):
    def test_published_summaries_and_model_identities(self):
        data = json.loads(latency.OUTPUT.read_text())
        latency.verify(data)
        first = data["runs"][0]
        first["layouts"]["rover"]["us"]["controller"]["p99"] += 1
        with self.assertRaises(ValueError):
            latency.verify(data)

    def test_deadline_excludes_only_physics_and_uses_cycle_totals(self):
        ms = 1_000_000
        raw = np.array([[0, 0, 90, 0], [1, 78, 0, 1], [1, 79, 0, 1], [20, 2, 1, 3]]) * ms
        measured = latency.summarize(raw, 248)
        self.assertEqual(measured["controller"]["p50"], 52500)
        self.assertEqual(measured["controller"]["p95"], 80850)
        self.assertEqual(measured["controller"]["p99"], 80970)
        self.assertEqual(measured["controller"]["misses"], 1)
        self.assertEqual(measured["loop"]["misses"], 2)
        self.assertEqual(measured["menu19"]["misses"], 1)
        self.assertEqual(measured["menu21"]["misses"], 0)
        self.assertEqual(measured["refill"]["n"], 1)
        self.assertEqual(measured["refill"]["max"], 1000)

    def test_exact_menu_stream_and_refill_order(self):
        menus = latency._menus(44004, 8)
        for visit in range(2):
            reference = command_interval.proposals(44004, 8, 4, "budget", visit=visit)
            for i, raw in enumerate(reference):
                proposed = next(menus)
                self.assertEqual(proposed.shape, (19 + 2 * (i % 2), 8))
                np.testing.assert_array_equal(proposed, control_selection.transform(raw, "radius-square"))
            self.assertEqual(i + 1, latency.BLOCK)

    def test_each_phase_surrounds_the_actual_choice_and_outcome(self):
        net = Probe()
        body, step = latency._body("rover", 44004)
        agent = ContextAgent(net, "frozen", 44004)
        before = np.append(body.observation, 0)
        agent.connect(3, 2)
        menu = next(latency._menus(44004, 2))
        events = []

        def clock():
            events.append((len(net.scored), agent.learning.seen))
            return (0, 2, 9, 22, 27)[len(events) - 1]

        with patch.object(latency, "perf_counter_ns", side_effect=clock):
            after, size, times = latency._cycle(agent, body, step, before, iter([menu]))
        self.assertEqual(times, (2, 7, 13, 5))
        self.assertEqual(size, 19)
        self.assertEqual(events, [(0, 0), (0, 0), (2, 0), (2, 0), (2, 1)])
        self.assertEqual(len(net.predicted), 2)
        np.testing.assert_array_equal(net.predicted[0], menu)
        np.testing.assert_array_equal(net.predicted[1], menu)
        np.testing.assert_array_equal(net.validity[0], np.zeros(net.history))
        np.testing.assert_array_equal(net.validity[1], np.r_[np.zeros(net.history - 1), 1])
        np.testing.assert_allclose(net.scored[1] - net.scored[0], 0.125)
        np.testing.assert_array_equal(agent.past[-1, :2], menu[3])
        replay, _ = latency._body("rover", 44004)
        reward = replay.step(menu[3], ticks=4)
        np.testing.assert_array_equal(after, np.append(replay.observation, reward))
        np.testing.assert_allclose(agent.memory[-1, :-1], after)

    def test_history_is_full_before_first_forecast_in_all_layouts(self):
        net = Probe()
        records = latency.measure(net, 44004, samples=4, warmup=3)
        self.assertEqual(list(records), ["rover", "arm", "quad", "generated"])
        self.assertEqual(len(net.memory), 4 * 7)
        self.assertEqual(len(net.predicted), len(net.scored))
        self.assertEqual(len(net.scored), 2 * len(net.memory))
        np.testing.assert_array_equal(net.validity, np.ones((len(net.predicted), net.history)))
        for i, (name, row) in enumerate(records.items()):
            sensors, motors = latency.LAYOUTS[name]
            self.assertEqual((row["sensors"], row["motors"]), (sensors, motors))
            self.assertEqual(row["prefill"], 44)
            self.assertEqual(row["warmup"], 3)
            self.assertEqual(len(row["cold_ns"]), 4)
            self.assertEqual(len(row["samples_ns"]), 4)
            self.assertEqual(row["us"]["menu19"]["n"], 2)
            self.assertEqual(row["us"]["menu21"]["n"], 2)
            self.assertIsNone(row["us"]["refill"])
            memory, past = net.memory[7 * i]
            self.assertEqual(memory.shape, (44, sensors + 2))
            np.testing.assert_array_equal(memory[:, -1], 1)
            self.assertEqual(past.shape, (40, sensors + motors))
            self.assertTrue(np.all(np.any(past[:, :motors] != 0, axis=1)))
        self.assertEqual(latency._body("generated", 44004)[0].world.ticks, 4)

    def test_preload_override_and_input_validation(self):
        records = latency.measure(Probe(), 44004, samples=2, warmup=1, prefill=64)
        self.assertTrue(all(r["prefill"] == 64 for r in records.values()))
        for kwargs in ({"samples": 1}, {"samples": 0}, {"warmup": 0}, {"prefill": 1.5}):
            with self.assertRaises(ValueError):
                latency.measure(Probe(), 44004, **kwargs)
        for data in ([[0, 1, 2, 3]], [[1, 2, 3]] * 2, [[1, -1, 2, 3]] * 2):
            with self.assertRaises(ValueError):
                latency.summarize(data, 2)
