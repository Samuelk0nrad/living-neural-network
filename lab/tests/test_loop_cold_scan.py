"""Public generated flights only. Compare the packed screen with the NumPy controller."""

import json
import re
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import cold_scan as scan
from lab.continual.loop import policy
from lab.continual.loop.rhythm import Rhythm

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import teacher
    from lab.continual.loop.cell import Loop
    from lab.continual.loop.cold_lesson import ColdLesson


def _reference(weights, env, tied):
    """Use the ordinary 40 ms controller, scoring one launch at a time after the visit."""
    n = len(env.u)
    driver = Rhythm(weights, env.sensors, 4, range(n))
    driver.samples = iter(env.noise[::2].numpy())
    previous = np.zeros(n)
    world = env.start()
    advance = env._tick
    ticks, commands, rewards = [], [], []

    def record(*args):
        state, reward = advance(*args)
        p, v, q, _, rest, goal, _ = state
        offset = (p - goal).numpy()
        speed = np.linalg.norm(v.numpy(), axis=1)
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.square(q.numpy()[:, 1:3]).sum(1), -1, 1)))
        inside = (np.linalg.norm(offset, axis=1) < 0.4) & (np.abs(offset[:, 2]) <= 0.2)
        ticks.append(np.where(rest[:, 0].numpy() > 0, "x", np.where(inside & (speed <= 0.5) & (tilt <= 15), "f", ".")))
        return state, reward

    with patch.object(env, "_tick", record):
        for t in range(env.steps):
            x = env.observe(world, t).numpy()
            if t % 2:
                u = driver.middle(x, previous)
            else:
                u = driver.start(x, previous, requests=np.ones(n, bool))
            if tied:
                u = driver.agent.issue(np.repeat(u.mean(1, keepdims=True), 4, axis=1))
            world, r = env.step(world, torch.from_numpy(u), t)
            previous = r[:, 0].numpy()
            if t % 2:
                _, previous = driver.complete(previous)
            commands.append(u)
            rewards.append(r[:, 0].numpy())

    rows = []
    for i, trace in enumerate(np.array(ticks).T):
        before = "".join(trace).split("x", 1)[0]
        stable = before[50:]
        streak = max(map(len, re.findall("f+", stable)), default=0)
        u = np.asarray(commands, dtype=float)[: len(before) // 2, i]
        energy = np.square(u).mean(1)
        diff = u.var(1)
        rows.append(
            [
                np.mean(np.asarray(rewards)[:, i], dtype=float),
                len(before),
                stable.count("f"),
                streak,
                energy.sum(),
                diff.sum(),
                energy[:25].sum(),
                diff[:25].sum(),
            ]
        )
    return np.array(rows)


class ScanArchive(unittest.TestCase):
    def test_denominators_clearance_and_invalid_rows(self):
        meta = {
            "models": ["test"],
            "weights": ["0" * 64],
            "metrics": list(scan.METRICS),
            "modes": ["own", "tied"],
            "channels": [12],
            "batch": 3,
            "pack": 1,
            "seconds": 20,
            "seed": 0,
            "torch": "test",
            "device": "cpu",
        }
        data = {
            "panel": np.array(json.dumps(meta)),
            "values": np.zeros((1, 1, 2, 3, 8), np.float32),
            "wiring": np.zeros((3, 2), bool),
        }
        rows = data["values"][0, 0]
        rows[0, 0] = [-1, 0, 0, 0, 0, 0, 0, 0]
        rows[0, 1] = [0, 999, 949, 949, 10, 4, 5, 1]
        rows[0, 2] = [1, 1000, 950, 950, 20, 2, 10, 2]
        own, tied = scan.summary(data)
        self.assertAlmostEqual(own["first_s"], (0.02 + 20 + 20) / 3)
        self.assertEqual((own["clear2"], own["clear5"], own["clear"], own["sustained"]), (2, 2, 1, 1))
        self.assertEqual(own["reward"], 0)
        self.assertEqual(own["differential"], 6 / 30)
        self.assertEqual(own["early"], 3 / 15)
        self.assertIsNone(tied["differential"])
        self.assertIsNone(tied["early"])
        for field, value in ((0, np.nan), (1, 999.5), (2, 950), (3, 950), (4, 500), (5, 11), (6, 11), (7, 5)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = data["values"].copy()
                bad[0, 0, 0, 1, field] = value
                scan.validate(dict(data, values=bad))
        for total, diff, early, first in ((50.4, 0, 25, 0), (26, 0, 26, 0), (35, 0, 9, 0), (30, 7, 25, 1)):
            with self.subTest(total=total), self.assertRaises(ValueError):
                bad = data["values"].copy()
                bad[0, 0, 0, 1] = [0, 101, 0, 0, total, diff, early, first]
                scan.validate(dict(data, values=bad))
        rows[1, 0] = rows[0, 1]
        with self.assertRaises(ValueError):
            scan.validate(data)


@unittest.skipUnless(TORCH, "Simulation checks require torch")
class ColdScan(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(5013700)
        self.enterContext(patch.object(teacher, "target", side_effect=AssertionError("teacher used in student scan")))

    def test_packed_matches_independent_full_rate_controller(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        models = {}
        for label in ("one", "two"):
            net = Loop(8, attention=2, change=2.0, time_feature=True)
            recipe = {"width": 8, "attention": 2, "change": 2.0, "clock": "marked"}
            models[label] = folder / f"{label}.npz"
            arrays = {k: v.numpy() for k, v in net.state_dict().items()}
            np.savez(models[label], **arrays, meta=json.dumps({"recipe": recipe}))
        rng = torch.random.get_rng_state()
        data = scan.score(models, seed=5013701, batch=2, pack=2)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        meta = scan.validate(data)
        self.assertEqual(meta["models"], list(models))
        self.assertEqual(meta["channels"], [12, 38])
        self.assertEqual(meta["modes"], ["own", "tied"])
        for j, width in enumerate((12, 38)):
            torch.random.default_generator.manual_seed(5013701)
            env = ColdLesson(2, 125, width, 4, "cpu")
            mixed = [len(set(signs)) > 1 for signs in env.flip.tolist()]
            np.testing.assert_array_equal(data["wiring"], np.column_stack((mixed, env.lag.numpy()[:, 0] > 0)))
            for i, path in enumerate(models.values()):
                net, _ = policy.load(path)
                for k, tied in enumerate((False, True)):
                    with self.subTest(width=width, model=i, tied=tied):
                        expected = _reference(net, env, tied)
                        observed = data["values"][i, j, k]
                        np.testing.assert_array_equal(observed[:, 1:4], expected[:, 1:4])
                        np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-6)
        self.assertTrue(np.all(data["values"][:, :, 0, :, 5] > 0))
        self.assertTrue(np.all(data["values"][:, :, 1, :, 5] == 0))

    def test_contact_boundaries_streaks_and_previous_command(self):
        # A first or second half impact ends credit, even when later launches are perfect.
        contact = torch.tensor([0, 1, 55, 249, 250, 250])
        n = len(contact)

        class Driver:
            groups = 1

            def start(self, x, u):
                return 0

            def __call__(self, t, x, dx, reward, dr, u, noise, elapsed, price):
                torch.testing.assert_close(u, expected if t else torch.zeros_like(u), atol=0, rtol=0)
                torch.testing.assert_close(elapsed, torch.full_like(elapsed, 0.5 if t else 1.0))
                torch.testing.assert_close(price, torch.full_like(price, 0.25))
                return t + 1, proposal

            @staticmethod
            def motor(out):
                return out

        def endpoint(env, state, drive, forces):
            t = next(clock)
            p, v, q = (torch.zeros_like(x) for x in state[:3])
            q[:, 0] = 1.0
            v[:, 0] = 0.5
            p[:, 2] = 0.2
            if t == 52:
                p[2] = torch.tensor([0.4, 0, 0])
            if t in (50, 100):
                v[4, 0] = 0.51
            down = ((contact <= t) & (t < contact + 50))[:, None]
            return (p, v, q, state[3], down.float(), torch.zeros_like(p), drive), torch.where(down, -1.0, 1.0)

        proposal = torch.tensor([1.0, -1.0, 0.5, 0.5]).expand(n, 4)
        for tied in (False, True):
            clock = iter(range(250))
            expected = torch.full_like(proposal, 0.25) if tied else proposal
            with patch.object(ColdLesson, "_tick", endpoint):
                values, _ = scan._measure(Driver(), 5013702, n, 125, 12, tied, "cpu")
            rows = values[0]
            self.assertIsNone(next(clock, None))
            np.testing.assert_array_equal(rows[:, 1], contact.numpy())
            np.testing.assert_array_equal(rows[:, 2], [0, 0, 4, 199, 198, 200])
            np.testing.assert_array_equal(rows[:, 3], [0, 0, 2, 199, 149, 200])
            np.testing.assert_allclose(rows[:, 0], [0.6, 0.6, 0.6, 0.992, 1.0, 1.0])
            power = 0.0625 if tied else 0.625
            packets = contact.numpy() // 2
            for offset, count in ((4, packets), (6, np.minimum(packets, 25))):
                np.testing.assert_array_equal(rows[:, offset], count * power)
                np.testing.assert_array_equal(rows[:, offset + 1], count * (power - 0.0625))


if __name__ == "__main__":
    unittest.main()
