"""Portable archive checks and a small independent CPU test of the reversal protocol."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import pretrain_response as probe


class PretrainingResponse(TestCase):
    def test_paired_contrasts_and_report(self):
        data = probe.read()
        result = probe.summary()
        self.assertEqual(len(probe.validate()), 1)
        self.assertEqual((probe.cohort.FOLDER / "pretrain-response.md").read_text(), probe.results(result))
        x = data["totals"][:, 0, 0, 2]
        skill = 1 - x[..., 6] / x[..., 4]
        net = (skill[:, 1, 0] - skill[:, 0, 0]) - (skill[:, 1, 1] - skill[:, 0, 1])
        row = result["arm"]["physics"]["skill"][2]
        np.testing.assert_array_equal(row["net"]["paired"], net)
        self.assertEqual(row["net"]["positive"], 8)
        self.assertAlmostEqual(row["net"]["mean"], 0.64647, places=5)
        self.assertEqual(result["arm"]["online"]["skill"][2]["net"]["positive"], 2)
        draws = np.random.default_rng(5013620).integers(0, 8, (20000, 8))
        low, high = np.quantile(net[draws].mean(1), (0.025, 0.975))
        self.assertEqual((row["net"]["low"], row["net"]["high"]), (low, high))
        for j, family in enumerate(("arm", "flight")):
            rewards = data["rewards"][:, j].mean(-1)
            whole = (rewards[:, 0] + rewards[:, 1] + 2 * rewards[:, 2] + 4 * rewards[:, 3]) / 8
            whole_row = result[family]["control"][-1]
            response = whole[:, :, 0] - whole[:, :, 2]
            np.testing.assert_allclose(whole_row["response"]["paired"], response[:, 1] - response[:, 0])
            np.testing.assert_allclose(whole_row["short"], whole[:, 0].mean(0))

    def test_rejects_broken_pairs(self):
        data = probe.read()
        for key, index, value in (
            ("sources", (1, 1, 2), "0" * 64),
            ("seeds", (0, 1), 0),
            ("tapes", (0, 1), data["tapes"][0, 0]),
            ("totals", (0, 0, 1, 2, 1, 1, 4), 0.05),
            ("totals", (0, 0, 0, 0, 0, 0, 3), 0),
            ("totals", (0, 1, 0, 1, 0, 1, 6), np.inf),
            ("rewards", (0, 0, 0, 0, 1, 2), 1.1),
        ):
            changed = dict(data)
            changed[key] = data[key].copy()
            changed[key][index] = value
            with self.subTest(field=key, index=index), self.assertRaises(ValueError):
                probe.check(changed)

    def test_new_archive_is_exclusive(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = probe.read()
            probe.write(data, root)
            with self.assertRaises(FileExistsError):
                probe.write(data, root)
            for key, value in probe.read(root).items():
                np.testing.assert_array_equal(value, data[key])


@skipUnless(find_spec("torch"), "Needs the CPU training runtime")
class ResponseReplay(TestCase):
    def test_twin_pulses_and_online_replay(self):
        import torch

        from lab.continual.loop import pulse, pulse_eval

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5013621)
            # Keep full batch dimensions so identical twin rows use matching CPU kernels.
            self.assertEqual(probe.BATCH, 48)
            net = pulse.Packed([pulse.Loop(8), pulse.Loop(8)]).eval()
            for j, shape in enumerate(probe.SHAPES):
                env, axis = probe._twins(shape, 5013622 + j)
                u = env.commands[probe.AT]
                self.assertTrue(torch.equal(env.transmit(u, probe.AT - 1), u))
                delivered = env.transmit(u, probe.AT)
                self.assertTrue(torch.equal(delivered[48:], u[48:]))
                expected = torch.where(axis[:48] != 0, -u[:48], u[:48])
                self.assertTrue(torch.equal(delivered[:48], expected))
                totals, tape = probe._forecast(net, env, axis)
                same = probe._forecast(net, *probe._twins(shape, 5013622 + j))
                self.assertEqual(tape, same[1])
                np.testing.assert_array_equal(totals, same[0])
                # Independently replay only the prefix through packet eight and fork the pulse.
                t = probe.AT + 8
                world, h, x, reward, noise, fee = pulse_eval._history(net, env, env.commands, t)
                args = [pulse_eval._input(net, v) for v in (x, reward, noise, fee, axis, -axis)]
                a, b = pulse.shared_queries(net, h, *args, None)
                pred = ((a[0] - b[0]) / 5).reshape(2, 2, 48, -1)
                high = env.observe(env.step(world, axis, t)[0], t + 1)
                low = env.observe(env.step(world, -axis, t)[0], t + 1)
                target = (high - low).reshape(2, 48, -1)
                error = (pred.double() - target.double()).square().sum((2, 3))
                np.testing.assert_allclose(totals[2, ..., 6], error.numpy(), rtol=1e-12)
                rewards = probe._control(net, env)
                self.assertEqual(rewards.shape, (4, 2, 3, 48))
                self.assertTrue(np.isfinite(rewards).all())
