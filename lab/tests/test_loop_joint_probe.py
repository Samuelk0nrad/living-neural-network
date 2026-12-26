"""Public CPU checks of the held command diagnostic."""

import hashlib
import unittest
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from lab.continual.loop import flight_budget, policy

if Path(__file__).with_name("joint_probe.py").exists():
    import joint_probe as study
else:
    from lab.continual.loop import joint_probe as study


def _tiny():
    rng = np.random.default_rng(312)
    return policy.Weights(
        *(rng.normal(0, 0.3, shape).astype(np.float32) for shape in ((8, 20), (8,), (9, 4), (8,))),
        attention=2,
        change=40.0,
    )


def _training_errors(net, seeds, targets, *, factored=False):
    """Run the actual warm-up and private training calls independently on CPU."""
    import torch

    from lab.continual.loop import factor_training, pulse

    with torch.random.fork_rng(devices=[]):
        cell = pulse.Loop(net.width, attention=net.attention, change=net.change)
    cell.load_state_dict(dict(zip(cell.state_dict(), map(torch.tensor, net.arrays), strict=True)))
    model = factor_training.Factored if factored else pulse.Packed
    packed = model([cell]).requires_grad_(False)

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device="cpu")

    errors = np.zeros(2)
    # Factored falls back to Packed in no_grad. Keep grad mode enabled for that arithmetic.
    with torch.set_grad_enabled(factored):
        for m in study.ARMS:
            _, packets, tape, noise = study._history(m, seeds, targets)
            reader = study._warm(net, seeds, packets, tape, noise)
            u = torch.zeros(len(seeds), m)
            previous = tensor(packets[0][0])
            feedback = torch.zeros(len(seeds), 1)
            price = torch.full_like(feedback, 0.25)
            h = packed.start(previous, u)
            for t, (sensors, reward) in enumerate(packets):
                x, r, draw = tensor(sensors), tensor(reward[:, None]), tensor(noise[t // 2])
                elapsed = torch.full_like(price, 0.5 if t else 1.0)
                h, _ = packed(h, x, x - previous, r, r - feedback, u, draw, elapsed, price)
                if t < len(tape):
                    previous, feedback, u = x, r, tensor(tape[t])
            errors[0] = max(errors[0], abs(h.numpy() - reader.h).max())
            commands = study.AMP * study._signs(m)
            predicted = study._forecast(reader, commands)
            for k, ticks in enumerate(study.TICKS):
                for i in range(len(commands) // 2):
                    a, b = [tensor(np.broadcast_to(cmd, reader.u.shape)) for cmd in (commands[i], commands[-i - 1])]
                    for depth, mask in enumerate((None, torch.ones(2 * len(seeds), dtype=torch.bool))):
                        pair = pulse.shared_queries(packed, h, x, r, draw, price, a, b, mask, held_ticks=ticks)
                        for corner, (motion, _, _) in zip((i, -i - 1), pair, strict=True):
                            diff = motion.numpy() - predicted[depth, k, :, corner]
                            errors[1] = max(errors[1], abs(diff).max())
    return errors


class JointProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds, cls.targets = study.panel(2)

    def test_shared_public_starts_and_resampling(self):
        seeds, targets = study.panel()
        self.assertEqual(len(seeds), 32)
        self.assertTrue((seeds >= 6020000).all() and (np.diff(seeds) > 0).all())
        self.assertEqual(
            study.arm_keep._digest({"seeds": seeds, "targets": targets}),
            "af63842d55d377f7aff362864b9b13220cd6c104583efa5828a91a984996b63f",
        )
        np.testing.assert_array_equal(self.seeds, seeds[:2])
        np.testing.assert_array_equal(self.targets, targets[:2])
        weights = study._weights(len(seeds), 32)
        np.testing.assert_array_equal(weights[:, 0], 1)
        np.testing.assert_array_equal(weights.sum(0), len(seeds))
        np.testing.assert_array_equal(study._weights(len(seeds), 32), weights)

    def test_cube_projection_keeps_pairs_and_higher_orders(self):
        for m in study.ARMS:
            signs = study._signs(m)
            self.assertEqual(len(np.unique(signs, axis=0)), 2**m)
            a, b = signs[:, 0], signs[:, 1]
            main = np.column_stack((a - 3 * b, signs.sum(1)))
            mixed = np.column_stack((a * b, signs.prod(1)))
            first, higher = study._parts(123 + main + mixed, signs)
            np.testing.assert_array_equal(first, main)
            np.testing.assert_array_equal(higher, mixed)
            np.testing.assert_array_equal(signs.T @ higher, 0)
            _, pairs, all_interactions = study._orders(123 + main + mixed, signs)
            np.testing.assert_array_equal(pairs[:, 0], a * b)
            np.testing.assert_array_equal(pairs[:, 1], 0)
            np.testing.assert_array_equal(all_interactions, higher)

    def test_stride_four_with_repeated_and_fresh_exploration_noise(self):
        for m in study.ARMS:
            slow = study._history(m, self.seeds, self.targets, 15)
            fast = study._history(m, self.seeds, self.targets, 16)
            np.testing.assert_array_equal(slow[2], fast[2][:-1])
            np.testing.assert_array_equal(slow[3], fast[3][:-1])
            np.testing.assert_array_equal(slow[1][-1][0], fast[1][-2][0])
        data = study.collect({"m": _tiny()}, self.seeds, self.targets, history=15)
        self.assertIn("15 random commands", study.results(data))
        with self.assertRaises(ValueError):
            study.collect({"m": _tiny()}, self.seeds, self.targets, history=13)

    def test_weighted_skill_and_gain(self):
        y = np.array([[[1.0]], [[2.0]]])
        predicted = np.stack((y, -y, 0 * y, y / 2, np.array([[[1.0]], [[-2.0]]])))
        weights = np.array([[1, 2, 0], [1, 0, 2]])
        skill, gain, energy = study._scores(predicted, y, weights)
        np.testing.assert_allclose(skill[:, 0], [1, -3, 0, 0.75, -2.2])
        np.testing.assert_array_equal(skill[-1, 1:], [1, -3])
        np.testing.assert_array_equal(gain, [1, 1, 0, 0.5, 1])
        self.assertEqual(energy, 5)
        with self.assertRaisesRegex(ValueError, "zero physical"):
            study._scores(predicted, y * 0, weights)

    def test_private_depth_warmup_and_matched_checkpoints(self):
        net = _tiny()
        data = study.collect({"a": net, "b": replace(net, query="joint")}, self.seeds, self.targets)
        for m in study.ARMS:
            world, packets, tape, noise = study._history(m, self.seeds, self.targets)
            reader = study._warm(net, self.seeds, packets, tape, noise)
            np.testing.assert_array_equal(reader.u, tape[-1].astype(np.float32))
            np.testing.assert_array_equal(reader.x, world.observe("full").astype(np.float32))
            np.testing.assert_array_equal(reader.noise, noise[-1].astype(np.float32))
            self.assertTrue(np.any(reader.h))
            values = data[f"predicted{m}"]
            self.assertEqual(values.shape, (2, 2, 3, 2, 2**m, 3 * m + 2))
            np.testing.assert_array_equal(values[0], values[1])
            command = np.broadcast_to(study.AMP * study._signs(m)[3], reader.u.shape)
            before = reader.h.copy()
            for depth, schedule in enumerate(("single", "joint")):
                reader.net = replace(net, query=schedule)
                np.testing.assert_allclose(reader.forecast(command)[0] * 5, values[0, depth, 0, :, 3], atol=1e-7)
            np.testing.assert_array_equal(reader.h, before)
            _, mixed = study._parts(values[0], study._signs(m))
            self.assertLess(abs(mixed[0]).max(), 2e-7)
            self.assertGreater(abs(mixed[1]).max(), 1e-6)
            # Check every duration from the real memory, with no synthetic intermediate observations.
            for k, elapsed in enumerate((0.0, -0.5, -0.75)):
                h = before
                for d in range(2):
                    h, out = net.advance(
                        h,
                        reader.x,
                        np.zeros_like(reader.x),
                        reader.r,
                        np.zeros_like(reader.r),
                        command,
                        reader.noise,
                        elapsed,
                        reader.price,
                    )
                    np.testing.assert_array_equal(values[0, d, k, :, 3], out[..., 1].mean(2))
        rows = study.summary(data, draws=20)
        self.assertEqual(len(rows), 36)
        for row in rows:
            np.testing.assert_array_equal(row["skill"][0], row["skill"][1])
        self.assertIn("Paired skill changes from a", study.results(data))

    def test_held_physics_and_anonymous_hand_mask(self):
        data = study.collect({"tiny": _tiny()}, self.seeds, self.targets)
        for m in study.ARMS:
            world, packets, _, _ = study._history(m, self.seeds, self.targets)
            corner = 2**m - 2
            command = np.broadcast_to(study.AMP * study._signs(m)[corner], world.angles.shape)
            mask = data[f"hand{m}"]
            np.testing.assert_array_equal(mask.sum(1), 2)
            for k, ticks in enumerate(study.TICKS):
                branch = deepcopy(world)
                for _ in range(ticks):
                    branch.step(command)
                label = data[f"actual{m}"][k, :, corner]
                np.testing.assert_array_equal(label, 5 * (branch.observe("full") - packets[-1][0]))
                hand = 5 * (branch.offset() - world.offset())
                np.testing.assert_allclose((label**2 * mask).sum(1), (hand**2).sum(1), atol=1e-15)
                _, mixed = study._parts(data[f"actual{m}"][k], study._signs(m))
                np.testing.assert_allclose(mixed * ~mask[:, None, :], 0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "distinct seeds"):
            study.collect({"tiny": _tiny()}, np.repeat(self.seeds[0], 2), self.targets)

    def test_public_npz_and_unsupported_clock(self):
        path = flight_budget.path("long_run", 1241)
        data = study.measure({"long_run": path}, n=1)
        self.assertEqual(data["sha256"][0], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(data["seeds"][0], self.seeds[0])
        self.assertIn("long_run", study.results(data))
        net = _tiny()
        clock = replace(net, mix=np.pad(net.mix, ((0, 0), (0, 1))), time_feature=True)
        with self.assertRaisesRegex(ValueError, "time_feature"):
            study.collect({"clock": clock}, self.seeds, self.targets)

    @unittest.skipUnless(find_spec("torch"), "Optional CPU comparison requires the training dependency")
    def test_packed_training_equivalence(self):
        real, _ = policy.load(flight_budget.path("long_run", 1241))
        for net in (_tiny(), real):
            for factored in (False, True):
                state, motion = _training_errors(net, self.seeds, self.targets, factored=factored)
                self.assertLess(state, 2e-5)
                self.assertLess(motion, 2e-5)


if __name__ == "__main__":
    unittest.main()
