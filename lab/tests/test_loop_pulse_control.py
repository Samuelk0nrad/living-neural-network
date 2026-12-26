"""CPU checks for per-start local control and the matched zero-command trajectory."""

import json
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse, pulse_control
    from lab.continual.loop.cell import Loop

    SHAPES = (
        pulse.Shape("base", 12, 1),
        pulse.Shape("hidden", 7, 3),
        pulse.Shape("mechanism", 9, 4),
        pulse.Shape("arm", 17, 3),
        pulse.Shape("flight", 8, 2),
        pulse.Shape("thrust", 15, 5),
    )


@skipUnless(find_spec("torch"), "Torch training only")
class PulseControl(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(3421)
        self.net = pulse.Packed([Loop(5, attention=True, change=2, time_feature=True) for _ in range(2)])
        self.lessons = (pulse.Lesson("plain"), pulse.Lesson("other", refresh=0.1, couple=True, late=1))

    def check_replay(self, source, steps, value, columns, shape_index):
        world, command = source.start(), torch.full_like(source.u, value)
        rewards = []
        for t in range(steps):
            world, reward = source.step(world, command, t)
            rewards.append(reward[:, 0])
        values = torch.stack(rewards).double()
        q, batch = steps // 4, len(command)
        block = slice(shape_index * batch, (shape_index + 1) * batch)
        for key, ticks in (("mean", values), ("first", values[:q]), ("last", values[-q:])):
            torch.testing.assert_close(torch.tensor(columns[key][block], dtype=torch.double), ticks.mean(0))

    def test_all_six_families_match_control_and_independent_zero_commands(self):
        batch, steps, seed = 4, 17, 2370199
        with (
            patch.object(pulse, "generate", wraps=pulse.generate) as draw,
            patch.object(pulse, "shared_queries", side_effect=AssertionError("unexpected refresh")),
            patch.object(self.net, "forward", wraps=self.net.forward) as forward,
        ):
            result = pulse_control.evaluate(
                self.net, self.lessons, shapes=SHAPES, batch=batch, steps=steps, seed=seed, raw=True
            )
        self.assertEqual(draw.call_count, len(SHAPES))
        self.assertEqual(forward.call_count, len(SHAPES) * steps)
        self.assertEqual(set(result["by_family"]), {s.family for s in SHAPES})
        torch.random.default_generator.manual_seed(seed)
        spec = pulse.LessonBatch(self.lessons, batch, "cpu")
        for i, shape in enumerate(SHAPES):
            with self.subTest(family=shape.family), torch.no_grad():
                source = pulse.generate(shape, batch, steps, "cpu")
                _, reference = pulse.control(self.net, source, spec, steps=steps)
                for lesson, expected in zip(self.lessons, reference, strict=True):
                    row = result["by_family"][shape.family][lesson.name]
                    self.assertEqual(row["starts"], batch)
                    self.assertTrue(row["finite"])
                    actual = torch.tensor([row[k] for k in ("mean", "power", "roughness")])
                    torch.testing.assert_close(actual, expected[[0, 2, 3]], rtol=1e-6, atol=1e-7)

                columns = result["raw"]["no_action"]
                self.check_replay(source, steps, 0.0, columns, i)
                idle = result["no_action"]["by_family"][shape.family]
                block = slice(i * batch, (i + 1) * batch)
                for key in ("mean", "first", "last"):
                    self.assertAlmostEqual(idle[key], sum(columns[key][block]) / batch)
                self.assertEqual((idle["power"], idle["roughness"]), (0, 0))

    def test_raw_columns_align_across_repeated_families_and_unequal_motor_counts(self):
        shapes = (SHAPES[0], SHAPES[2], pulse.Shape("base", 5, 2))
        batch, steps = 3, 10
        net = self.net.double()
        with torch.no_grad():
            net.read_weight.zero_()
            net.read_bias.zero_()
            net.read_bias[1, 0] = torch.atanh(torch.tensor(0.5, dtype=torch.double))
        result = pulse_control.evaluate(net, self.lessons, shapes=shapes, batch=batch, steps=steps, raw=True)
        raw = result["raw"]
        self.assertEqual(result["protocol"]["quarter"], 2)
        self.assertEqual(result["by_family"]["base"]["plain"]["starts"], 2 * batch)
        self.assertEqual(result["by_lesson"]["plain"], result["no_action"]["overall"])
        for key, values in raw["no_action"].items():
            self.assertEqual(raw["by_lesson"]["plain"][key], values)
        active = raw["by_lesson"]["other"]
        for key in ("power", "first_power", "last_power"):
            self.assertEqual(active[key], [0.25] * (batch * len(shapes)))
        # Only the very first command changes. The last quarter inherits its predecessor.
        self.assertEqual(active["roughness"], [0.025] * (batch * len(shapes)))
        self.assertEqual(active["first_roughness"], [0.125] * (batch * len(shapes)))
        self.assertEqual(active["last_roughness"], [0.0] * (batch * len(shapes)))
        self.assertNotEqual(active["first"], active["last"])
        self.assertNotEqual(active["mean"], raw["no_action"]["mean"])
        torch.random.default_generator.manual_seed(result["protocol"]["seed"])
        for i, shape in enumerate(shapes):
            source = pulse.generate(shape, batch, steps, "cpu")
            self.check_replay(source, steps, 0.5, active, i)
        for key, values in active.items():
            self.assertEqual(len(values), len(shapes) * batch)
            self.assertAlmostEqual(result["by_lesson"]["other"][key], sum(values) / len(values))
            base = values[:batch] + values[-batch:]
            self.assertAlmostEqual(result["by_family"]["base"]["other"][key], sum(base) / len(base))

    def test_singleton_replay_is_rng_isolated_and_raw_is_optional(self):
        options = {"shapes": SHAPES[:2], "steps": 8, "batch": 1}
        before = torch.random.get_rng_state()
        weights = [p.detach().clone() for p in self.net.parameters()]
        result = pulse_control.evaluate(self.net, self.lessons, raw=True, **options)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(self.net.training)
        for p, original in zip(self.net.parameters(), weights, strict=True):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, original))
        torch.rand(12)
        result.pop("raw")
        self.assertEqual(pulse_control.evaluate(self.net, self.lessons, **options), result)
        other = pulse_control.evaluate(self.net, self.lessons, seed=2310001, **options)
        self.assertNotEqual(other["by_lesson"], result["by_lesson"])

    def test_nonfinite_values_are_visible_and_local_to_the_affected_lesson(self):
        with torch.no_grad():
            self.net.read_bias[0, 0] = float("nan")
        result = pulse_control.evaluate(self.net, self.lessons, shapes=SHAPES[:1], batch=2, steps=4, raw=True)
        json.dumps(result, allow_nan=False)
        broken, good = (result["by_lesson"][lesson.name] for lesson in self.lessons)
        self.assertFalse(broken["finite"])
        self.assertIsNone(broken["power"])
        self.assertEqual(result["raw"]["by_lesson"]["plain"]["power"], [None, None])
        self.assertTrue(good["finite"])
        self.assertTrue(result["no_action"]["overall"]["finite"])

    def test_invalid_inputs_and_failed_generation_preserve_rng(self):
        before = torch.random.get_rng_state()
        options = {"shapes": SHAPES[:1], "batch": 2, "steps": 4}
        for override in ({"shapes": ()}, {"batch": 0}, {"steps": 3}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                pulse_control.evaluate(self.net, self.lessons, **(options | override))
        for lessons in (self.lessons[:1], self.lessons[:1] * 2):
            with self.assertRaises(ValueError):
                pulse_control.evaluate(self.net, lessons, **options)
        with self.assertRaises(ValueError):
            pulse_control.evaluate(self.net, self.lessons, shapes=(SHAPES[0], pulse.Shape("arm", 1, 1)), steps=4)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
