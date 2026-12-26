"""CPU checks for per-life rewards around unannounced wiring changes."""

import json
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import pulse, pulse_control, pulse_shift
    from lab.continual.loop.actuator_lesson import apply_strength
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.local_study import VALIDATION
    from lab.continual.loop.sensor_lesson import apply_sensor


@skipUnless(find_spec("torch"), "Torch training only")
class PulseShift(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(60770141)
        self.net = pulse.Packed([Loop(5, attention=True, change=40, time_feature=True) for _ in range(2)]).double()
        self.lessons = (pulse.Lesson("one"), pulse.Lesson("two", refresh=0.1))
        self.options = {"shapes": VALIDATION[1:2], "batch": 3, "steps": 37, "at": 4, "seed": 60770144}

    def replay(self, model, source, change, port_seed):
        # Use the unpacked Loop and the original physical integrator. Apply
        # wiring only on the indicated side of the controller's boundary.
        sensor = change.startswith("sensor_")
        kind = change.split("_")[1]
        apply = apply_sensor if sensor else apply_strength
        rng = torch.Generator().manual_seed(port_seed)
        wiring = apply(source, kind, paired=True, at=4, generator=rng)
        state, u = source.start(), source.u
        prev_x, prev_r = source.observe(state), torch.zeros_like(source.elapsed)
        h, r = model.start(prev_x.double(), u), prev_r
        rewards = []
        for t in range(37):
            x = source.observe(state, t)
            if sensor:
                x = wiring.sense(x.repeat(2, 1), t)[:3]
            noise = source.noise[2 * (t // 2)]
            elapsed = torch.full_like(r, 0.5 if t else 1.0)
            inputs = x, x - prev_x, r, r - prev_r, u, noise, elapsed, torch.full_like(r, 0.25)
            h, out = model(h, *(v.double() for v in inputs))
            u = model.motor(out).float()
            sent = u if sensor else wiring.transmit(u.repeat(2, 1), t)[:3]
            state, reward = source.step(state, sent, t)
            rewards.append(reward[:, 0])
            prev_x, prev_r, r = x, r, source.feedback(reward, t + 1)
        return torch.stack(rewards).double()

    def test_all_six_changes_match_independent_unpacked_replay(self):
        report = pulse_shift.evaluate(self.net, self.lessons, **self.options)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        windows = {"pre": [0, 4], "first": [4, 14], "next": [14, 34], "late": [34, 37]}
        self.assertEqual(report["protocol"]["windows"], windows)
        self.assertEqual(set(report["raw"]), set(pulse_shift.CHANGES))
        torch.random.default_generator.manual_seed(self.options["seed"])
        source = pulse.generate(VALIDATION[1], 3, 37, "cpu")
        for change, rows in report["raw"].items():
            for i, lesson in enumerate(self.lessons):
                with self.subTest(change=change, lesson=lesson.name), torch.no_grad():
                    rewards = self.replay(self.net.unpack(i), source, change, report["protocol"]["port_seeds"][0])
                    row = rows[lesson.name]
                    self.assertEqual(row["delta"]["pre"], [0.0] * 3)
                    for window, (start, end) in windows.items():
                        changed = torch.tensor(row["changed"][window], dtype=torch.double)
                        steady = torch.tensor(row["steady"][window], dtype=torch.double)
                        torch.testing.assert_close(changed, rewards[start:end].mean(0))
                        self.assertEqual(row["delta"][window], (changed - steady).tolist())

    def test_steady_matches_local_control_in_shape_and_start_order(self):
        opts = {"shapes": VALIDATION[:4], "batch": 2, "seed": 60770148}
        before = torch.random.get_rng_state()
        weights = [p.detach().clone() for p in self.net.parameters()]
        with patch.object(pulse, "shared_queries", side_effect=AssertionError("unexpected forecast")):
            report = pulse_shift.evaluate(self.net, self.lessons, changes=("sensor_swap", "actuator_reverse"), **opts)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for param, saved in zip(self.net.parameters(), weights, strict=True):
            self.assertTrue(torch.equal(saved, param))
            self.assertIsNone(param.grad)
        self.assertTrue(self.net.training)
        control = pulse_control.evaluate(self.net, self.lessons, raw=True, steps=64, **opts)
        for lesson in self.lessons:
            steady = report["raw"]["sensor_swap"][lesson.name]["steady"]
            self.assertEqual(steady, report["raw"]["actuator_reverse"][lesson.name]["steady"])
            reference = control["raw"]["by_lesson"][lesson.name]
            self.assertEqual(steady["pre"], reference["first"])
            columns = zip(*(steady[w] for w in pulse_shift.WINDOWS), strict=True)
            mean = [(16 * a + 10 * b + 20 * c + 18 * d) / 64 for a, b, c, d in columns]
            torch.testing.assert_close(mean, reference["mean"])
        torch.rand(12)
        again = pulse_shift.evaluate(self.net, self.lessons, changes=("actuator_reverse",), **opts)
        self.assertEqual(again["raw"]["actuator_reverse"], report["raw"]["actuator_reverse"])
        other = pulse_shift.evaluate(self.net, self.lessons, changes=("sensor_swap",), **(opts | {"seed": 60770149}))
        self.assertNotEqual(other["raw"]["sensor_swap"], report["raw"]["sensor_swap"])

    def test_float32_packed_rows_are_exact_twins_before_the_switch(self):
        # A combined batch can put one twin in the matrix kernel's tail.
        torch.random.default_generator.manual_seed(60770141)
        net = pulse.Packed([Loop(128, attention=True, change=40) for _ in range(4)])
        lessons = tuple(pulse.Lesson(f"trial_{i}") for i in range(4))
        report = pulse_shift.evaluate(net, lessons, shapes=VALIDATION[1:2], seed=60770144, changes=("sensor_swap",))
        for row in report["raw"]["sensor_swap"].values():
            self.assertEqual(row["delta"]["pre"], [0.0] * 16)

    def test_bad_prefix_and_nonfinite_controller_fail_loudly(self):
        def broken(*args, **kwargs):
            pair = apply_sensor(*args, **kwargs)
            pair.initial[0, 0] += 0.1
            return pair

        with patch.object(pulse_shift, "apply_sensor", broken), self.assertRaisesRegex(ValueError, "before the switch"):
            pulse_shift.evaluate(self.net, self.lessons, **self.options)
        with torch.no_grad():
            self.net.read_bias[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            pulse_shift.evaluate(self.net, self.lessons, **self.options)

    def test_reject_invalid_protocols_and_preserve_rng_on_generation_failure(self):
        before = torch.random.get_rng_state()
        for override in (
            {"shapes": ()},
            {"shapes": (pulse.Shape("base", 7, 1),)},
            {"shapes": (pulse.Shape("base", 1, 2),)},
            {"shapes": (VALIDATION[1], pulse.Shape("arm", 3, 2))},
            {"batch": 0},
            {"at": 0},
            {"steps": 34},
            {"changes": ()},
            {"changes": ("other",)},
            {"changes": ("sensor_swap",) * 2},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                pulse_shift.evaluate(self.net, self.lessons, **(self.options | override))
        for lessons in (self.lessons[:1], self.lessons[:1] * 2):
            with self.assertRaises(ValueError):
                pulse_shift.evaluate(self.net, lessons, **self.options)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
