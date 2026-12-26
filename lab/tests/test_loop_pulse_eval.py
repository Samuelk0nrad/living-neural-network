"""CPU-only generated worlds and analytic checks of the held-out pulse scores."""

import json
import math
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse, pulse_eval
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class PulseEvaluation(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(39207)
        self.model = Loop(5, attention=True, time_feature=True)
        self.net = pulse.Packed([self.model, self.model])
        self.lessons = (pulse.Lesson("one"), pulse.Lesson("two", couple=True))
        self.shapes = (pulse.Shape("base", 4, 2),)

    def test_matched_lives_replay_and_each_readout_matches_its_standalone_group(self):
        shapes = self.shapes + (
            pulse.Shape("base", 2, 1),
            pulse.Shape("hidden", 6, 2),
            pulse.Shape("mechanism", 5, 2),
            pulse.Shape("arm", 7, 3),
            pulse.Shape("flight", 8, 2),
            pulse.Shape("thrust", 13, 4),
        )
        options = {"shapes": shapes, "batch": 4, "history": 3, "horizon": 2, "pattern": "mixed"}
        before = torch.random.get_rng_state()
        weights = [p.detach().clone() for p in self.net.parameters()]
        with patch.object(pulse, "generate", wraps=pulse.generate) as draw:
            result = pulse_eval.evaluate(self.net, self.lessons, **options)
        self.assertEqual(draw.call_count, len(shapes))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(self.net.training)
        for p, original in zip(self.net.parameters(), weights, strict=True):
            self.assertTrue(torch.equal(p, original))
            self.assertIsNone(p.grad)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        torch.rand(12)
        self.assertEqual(result, pulse_eval.evaluate(self.net, self.lessons, **options))
        self.assertEqual(result["protocol"]["tape_steps"], 5)
        self.assertEqual(result, pulse_eval.evaluate(self.net, self.lessons, tape_steps=5, **options))
        other = pulse_eval.evaluate(self.net, self.lessons, seed=2230001, **options)
        self.assertNotEqual(other["by_lesson"], result["by_lesson"])
        self.assertEqual(set(result["by_family"]), {s.family for s in shapes})
        self.assertEqual(result["by_family"]["base"]["one"]["single"]["count"], 4 * (4 * 2 + 2))
        self.assertEqual(result["by_family"]["base"]["one"]["multi"]["count"], 4 * 4)
        self.assertEqual(result["protocol"]["readout"], {"one": "single", "two": "joint"})
        self.assertNotEqual(result["by_lesson"]["one"], result["by_lesson"]["two"])
        for lesson in self.lessons:
            alone = pulse_eval.evaluate(pulse.Packed([self.model]), (lesson,), **options)
            # A different batch dimension can change floating point reduction order.
            torch.testing.assert_close(
                result["by_lesson"][lesson.name], alone["by_lesson"][lesson.name], rtol=1e-6, atol=1e-7
            )
            for test in ("single", "multi", "change"):
                row = result["by_lesson"][lesson.name][test]
                self.assertEqual(row["actual_rms"], result["by_lesson"]["one"][test]["actual_rms"])
                self.assertTrue(0 <= row["direction"] <= 1)
                self.assertLessEqual(row["skill"], 1)
                self.assertGreaterEqual(row["gain"], 0)

    def test_common_tape_preserves_real_packets_and_pulse_queries_across_horizons(self):
        def replay(history, horizon):
            packets = []
            with self.net.register_forward_pre_hook(lambda module, args: packets.append(args)):
                result = pulse_eval.evaluate(
                    self.net,
                    self.lessons,
                    shapes=self.shapes,
                    batch=4,
                    history=history,
                    horizon=horizon,
                    pattern="mixed",
                    tape_steps=7,
                )
            self.assertEqual(result["protocol"]["tape_steps"], 7)
            return packets, result["by_lesson"]["one"]["change"]["actual_rms"]

        one, early = replay(3, 1)
        four, late = replay(3, 4)
        # All real packets, hidden states and proposed commands agree. Only
        # the physical endpoints used as labels should move with the horizon.
        torch.testing.assert_close(one, four, rtol=0, atol=0)
        self.assertNotEqual(early, late)
        longer, _ = replay(6, 1)
        torch.testing.assert_close(one[:4], longer[:4], rtol=0, atol=0)

    def test_change_matches_plain_loop_in_sensor_units_pooled_over_unequal_layouts(self):
        shapes = (pulse.Shape("arm", 4, 2), pulse.Shape("mechanism", 9, 3))
        batch, seed = 5, 28303
        result = pulse_eval.evaluate(self.net.double(), self.lessons, shapes=shapes, batch=batch, history=0, seed=seed)
        # Independently replay the two readout depths without the packed query helper.
        model = self.model.double()
        torch.random.default_generator.manual_seed(seed)
        targets, predictions = [], {"one": [], "two": []}
        with torch.no_grad():
            for shape in shapes:
                env = pulse.generate(shape, batch, 1, "cpu")
                world, command = env.start(), env.commands[0]
                x, u, noise = env.observe(world).double(), env.u.double(), env.noise[0].double()
                zero = torch.zeros_like(env.elapsed, dtype=x.dtype)
                h = model.start(x, u)
                h, _ = model(h, x, x * 0, zero, zero, u, noise, zero + 1, zero + 0.25)
                for name in ("one", "two"):
                    h, out = model(h, x, x * 0, zero, zero, command.double(), noise, zero, zero + 0.25)
                    predictions[name].append((out[..., 1].mean(2) / 5).flatten())
                reached, _ = env.step(world, command, 0)
                targets.append((env.observe(reached, 1) - env.observe(world)).flatten().double())
        y = torch.cat(targets)
        for name, parts in predictions.items():
            p = torch.cat(parts)
            row = result["by_lesson"][name]["change"]
            self.assertEqual(row["count"], len(y))
            self.assertAlmostEqual(row["gain"], float(p.norm() / y.norm()), places=10)
            self.assertAlmostEqual(row["skill"], 1 - float((p - y).norm() / y.norm()) ** 2, places=10)

    def test_centered_forks_share_one_queue_and_forecasts_precede_all_labels(self):
        batch, history, horizon = 3, 3, 2
        env = pulse.generate(self.shapes[0], batch, history + horizon, "cpu")
        env.delay.fill_(0.5)  # One whole interval. No instant motor response.
        env.occlusion.fill_(-100)
        events = []
        query, consequence = pulse.shared_queries, pulse.consequence

        def ask(net, h, x, r, noise, price, high, low, joint, *, held_ticks=1):
            self.assertEqual(held_ticks, 1)
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.equal(high, -low))
            for v in (x, r, noise, price, high):
                self.assertTrue(torch.equal(v[:batch], v[batch:]))
            self.assertTrue(torch.equal(noise[:batch], env.noise[2]))
            self.assertEqual(joint.tolist(), [False] * (2 * batch) + [True] * (2 * batch))
            events.append(("ask", h, high[:batch]))
            return query(net, h, x, r, noise, price, high, low, joint)

        def measure(source, state, command, t, length):
            self.assertIs(source, env)
            self.assertEqual((t, length), (history, horizon))
            self.assertTrue(torch.equal(state[3], env.commands[history - 1]))
            events.append(("label", state, command))
            return consequence(source, state, command, t, length)

        with (
            patch.object(pulse, "generate", return_value=env),
            patch.object(pulse, "shared_queries", side_effect=ask),
            patch.object(pulse, "consequence", side_effect=measure),
        ):
            result = pulse_eval.evaluate(
                self.net, self.lessons, shapes=self.shapes, batch=batch, history=history, horizon=horizon
            )
        self.assertEqual([e[0] for e in events], ["ask"] * 6 + ["label"] * 6)
        expected = [torch.tensor(v).expand(batch, -1) for v in ([0.7, 0.0], [0.0, 0.7])] + [env.commands[3]]
        h = events[0][1]
        permuted = h.unflatten(0, (2, batch)).roll(1, 1).flatten(0, 1)
        self.assertFalse(torch.equal(h, permuted))
        for i, u in enumerate(expected):
            for j, memory in ((i, h), (i + 3, permuted)):
                self.assertTrue(torch.equal(events[j][1], memory))
                self.assertTrue(torch.equal(events[j][2], u))
            for j, branch in ((6 + 2 * i, u), (7 + 2 * i, -u)):
                self.assertIs(events[j][1], events[6][1])
                self.assertTrue(torch.equal(events[j][2], branch))

        # Independently integrate two steps. The first step alone cannot label these effects.
        state = events[6][1]
        observations = []
        for _, _, u in events[6:]:
            first, _ = env.step(state, u, history)
            second, _ = env.step(first, u, history + 1)
            observations.append(env.observe(second, history + 2))
        targets = {
            "single": torch.stack([observations[0] - observations[1], observations[2] - observations[3]]),
            "multi": observations[4] - observations[5],
            "change": observations[4] - env.observe(state, history),
        }
        for test, y in targets.items():
            score = result["by_lesson"]["one"][test]
            self.assertGreater(score["nonzero"], 0)
            self.assertAlmostEqual(score["actual_rms"], y.double().square().mean().sqrt().item())

    def test_weighted_direction_probability_ties_and_zero_effect_penalties(self):
        y = torch.tensor([3.0, -1.0, 2.0, 0.0])
        p = torch.stack([y, -y, 0 * y, torch.tensor([1.0, 1.0, 0.0, 2.0])])[:, None]
        rows = [pulse_eval._scores(row[0]) for row in pulse_eval._totals(p, y).tolist()]
        self.assertEqual([r["direction"] for r in rows], [1, 0, 0.5, 4 / 6])
        self.assertEqual([r["skill"] for r in rows[:3]], [1, -3, 0])
        self.assertEqual([r["gain"] for r in rows[:3]], [1, 1, 0])
        self.assertEqual(rows[-1]["nonzero"], 3)
        self.assertAlmostEqual(rows[-1]["skill"], 1 - 16 / 14)
        self.assertAlmostEqual(rows[-1]["gain"], math.sqrt(6 / 14))

    def test_fully_queued_and_singleton_lives_have_no_invented_scores(self):
        shape = pulse.Shape("mechanism", 2, 1)
        env = pulse.generate(shape, 1, 1, "cpu")
        env.delay.fill_(1)
        with patch.object(pulse, "generate", return_value=env):
            result = pulse_eval.evaluate(self.net, self.lessons, shapes=(shape,), batch=1, history=0)
        json.dumps(result, allow_nan=False)
        for row in result["by_lesson"].values():
            self.assertIsNone(row["permuted"])
            self.assertIsNone(row["multi"])
            self.assertEqual(row["single"]["nonzero"], 0)
            self.assertEqual(row["single"]["actual_rms"], 0)
            self.assertGreater(row["single"]["predicted_rms"], 0)
            for key in ("direction", "skill", "gain"):
                self.assertIsNone(row["single"][key])

    def test_invalid_predictions_are_visible_and_do_not_spoil_other_rows_or_json(self):
        with torch.no_grad():
            self.net.read_weight[0].fill_(float("nan"))
        result = pulse_eval.evaluate(self.net, self.lessons, shapes=self.shapes, batch=3, history=2)
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["by_lesson"]["one"]["single"]["finite"])
        self.assertIsNone(result["by_lesson"]["one"]["single"]["direction"])
        self.assertTrue(result["by_lesson"]["two"]["single"]["finite"])
        overflow = pulse_eval._scores([1, 1, 1e-5, 1e-5, 1e-10, 1e300, 1e300])
        self.assertFalse(overflow["finite"])
        json.dumps(overflow, allow_nan=False)

    def test_invalid_protocols_and_failed_draws_preserve_rng(self):
        before = torch.random.get_rng_state()
        for options in ({"batch": 0}, {"history": -1}, {"horizon": 0}, {"pattern": "unknown"}, {"shapes": ()}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                pulse_eval.evaluate(self.net, self.lessons, **({"shapes": self.shapes} | options))
        for lessons in (self.lessons[:1], self.lessons[:1] * 2):
            with self.assertRaises(ValueError):
                pulse_eval.evaluate(self.net, lessons, shapes=self.shapes)
        with self.assertRaisesRegex(ValueError, "tape_steps"):
            pulse_eval.evaluate(self.net, self.lessons, shapes=self.shapes, history=3, horizon=4, tape_steps=6)
        with self.assertRaises(TypeError):
            pulse_eval.evaluate(self.net, self.lessons, shapes=self.shapes, tape_steps=17.5)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
