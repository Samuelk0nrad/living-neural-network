"""CPU checks on small, freshly drawn bodies. No checkpoint files required."""

import json
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse, pulse_displacement, pulse_eval
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class PulseDisplacement(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(6301)
        self.model = Loop(5, attention=True, change=40, time_feature=True)
        self.lessons = (pulse.Lesson("one"), pulse.Lesson("two", couple=True))
        self.net = pulse.Packed([self.model, self.model])

    def test_exact_native_history_queries_and_scores_for_all_three_bodies(self):
        options = {"seed": 6302, "batch": 4, "history": 3, "tape_steps": 11}
        before = torch.random.get_rng_state()
        for shape in (pulse.Shape("arm", 8, 4), pulse.Shape("flight", 8, 2), pulse.Shape("thrust", 15, 5)):
            packets, native = [], []
            with self.net.register_forward_pre_hook(lambda module, args, data=packets: data.append(args)):
                result = pulse_displacement.evaluate(self.net, self.lessons, fit=17, shape=shape, **options)
            with self.net.register_forward_pre_hook(lambda module, args, data=native: data.append(args)):
                reference = pulse_eval.evaluate(self.net, self.lessons, shapes=(shape,), **options)
            # The native evaluator continues with a simultaneous command and a
            # permuted memory. The entire prefix, including hidden states, agrees.
            self.assertEqual(len(packets), options["history"] + 1 + 2 * shape.motors)
            torch.testing.assert_close(packets, native[: len(packets)], rtol=0, atol=0)
            for name, row in result["by_lesson"].items():
                for key, value in reference["by_lesson"][name]["single"].items():
                    self.assertEqual(row["all"][key], value)
                self.assertEqual(row["target"]["count"], 4 * shape.motors * (3 if shape.family == "thrust" else 2))
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(self.net.training)
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))

    def test_shuffled_goal_totals_from_direct_forks_with_extra_sensors(self):
        # Independently integrate two batches and undo each life's sensor shuffle.
        # Constant readout gives every nonzero scalar exactly half credit.
        with torch.no_grad():
            self.net.read_weight[:, 1].zero_()
        for shape, goal in (
            (pulse.Shape("arm", 14, 2), slice(0, 2)),
            (pulse.Shape("flight", 8, 2), slice(6, 8)),
            (pulse.Shape("thrust", 17, 4), slice(9, 12)),
        ):
            result = pulse_displacement.evaluate(
                self.net, self.lessons, fit="physics", shape=shape, seed=6303, batches=2, batch=8, history=2
            )
            samples = []
            for seed in (6303, 6304):
                torch.random.default_generator.manual_seed(seed)
                env = pulse.generate(shape, 8, 112, "cpu")
                state = env.start()
                for t in range(2):
                    state, _ = env.step(state, env.commands[t], t)
                for axis in torch.eye(shape.motors):
                    u = 0.7 * axis.expand_as(env.u)
                    left, _ = env.step(state, u, 2)
                    right, _ = env.step(state, -u, 2)
                    delta = env.observe(left, 3) - env.observe(right, 3)
                    samples.append(delta.gather(1, env.order.argsort(1)))
            full = torch.cat(samples).double()
            y = full[:, goal]
            row = result["by_lesson"]["one"]["target"]
            self.assertEqual(row["direction"], 0.5)
            self.assertEqual(row["skill"], 0)
            self.assertEqual(row["gain"], 0)
            self.assertEqual(row["totals"]["pairs"], len(y))
            self.assertAlmostEqual(row["power"], y.square().mean().item(), places=14)
            self.assertAlmostEqual(row["fraction_energy"], (y.square().sum() / full.square().sum()).item())
            self.assertAlmostEqual(row["fraction_weight"], (y.abs().sum() / full.abs().sum()).item())
            self.assertEqual(row["zero_fraction"], (y == 0).double().mean().item())
            self.assertEqual(row["zero_pair_fraction"], (y == 0).all(1).double().mean().item())

    def test_no_signal_and_invalid_forecast_remain_distinct_in_json(self):
        shape = pulse.Shape("flight", 8, 2)
        env = pulse.generate(shape, 3, 1, "cpu")
        env.lag.fill_(4)
        with torch.no_grad():
            self.net.read_weight[1].fill_(float("nan"))
        with patch.object(pulse, "generate", return_value=env):
            result = pulse_displacement.evaluate(
                self.net, self.lessons, fit=1, shape=shape, batch=3, history=0, tape_steps=1, seed=5
            )
        json.dumps(result, allow_nan=False)
        for role in ("all", "target"):
            row = result["by_lesson"]["one"][role]
            self.assertTrue(row["finite"])
            self.assertEqual(row["zero_fraction"], 1)
            self.assertEqual(row["zero_pair_fraction"], 1)
            self.assertGreater(row["predicted_power"], 0)
            self.assertEqual(row["totals"]["error_sq"], row["totals"]["predicted_sq"])
            for key in ("direction", "skill", "gain", "fraction_weight", "fraction_energy"):
                self.assertIsNone(row[key])
            self.assertFalse(result["by_lesson"]["two"][role]["finite"])

    def test_plain_checkpoint_pools_two_packed_batches_before_scoring(self):
        opts = {"fit": 91, "shape": pulse.Shape("thrust", 14, 4), "history": 2, "batch": 4}
        lessons = self.lessons[:1]
        net = pulse.Packed([self.model])
        parts = [
            pulse_displacement.evaluate(net, lessons, seed=seed, **opts)["by_lesson"]["one"] for seed in (6307, 6308)
        ]
        result = pulse_displacement.evaluate(self.model, lessons, seed=6307, batches=2, **opts)
        for role, scores in result["by_lesson"]["one"].items():
            raw = scores["totals"]
            for key, value in raw.items():
                self.assertEqual(value, sum(part[role]["totals"][key] for part in parts))
            self.assertEqual(scores["direction"], raw["correct"] / raw["weight"])
            self.assertEqual(scores["skill"], 1 - raw["error_sq"] / raw["actual_sq"])

    def test_eight_named_rows_and_protocol_guards(self):
        net = pulse.Packed([self.model] * len(pulse.LESSONS))
        options = {"fit": 88, "shape": pulse.Shape("arm", 8, 4), "batch": 1, "seed": 6305, "history": 0}
        result = pulse_displacement.evaluate(net, pulse.LESSONS, **options)
        self.assertEqual(list(result["by_lesson"]), [lesson.name for lesson in pulse.LESSONS])
        self.assertEqual(result["protocol"]["fit"], 88)
        for change in ({"shape": pulse.Shape("base", 8, 4)}, {"batches": 0}, {"history": 112}):
            with self.assertRaises(ValueError):
                pulse_displacement.evaluate(net, pulse.LESSONS, **(options | change))
        for lessons in (self.lessons[:1], self.lessons[:1] * 2):
            with self.assertRaises(ValueError):
                pulse_displacement.evaluate(self.net, lessons, **options)
