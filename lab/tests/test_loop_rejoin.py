"""Memory controls at the same packet cadence as the recurrent controller."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, interrupt, policy, rejoin


def weights():
    d = 10
    sizes = ((2 * d, 3 * d + 9), (2 * d,), (8, d), (8,))
    rng = np.random.default_rng(12831)
    return policy.Weights(
        *(rng.normal(0, 0.15, s).astype(np.float32) for s in sizes), attention=True, change=40.0, time_feature=True
    )


class CuedCable(TestCase):
    def test_matched_histories_and_two_projection_windows(self):
        net = weights()
        runs = {m: rejoin.controlled(net, m, 201, 4, count=4) for m in rejoin.METHODS}
        for m, v in runs.items():
            with self.subTest(method=m):
                self.assertEqual(v.shape, (6, len(rejoin.FIELDS)))
                np.testing.assert_array_equal(v[:, 3], runs["w"][:, 3])
                self.assertEqual(v[-2, 0], v[-2, 1])
                self.assertEqual(v[-1, 0], v[-1, 2])
                self.assertGreater(v[:-2, 4].max(), 0.0)
                self.assertGreater(v[:-2, 5].max(), 0.0)
                self.assertEqual(v[:, 8].sum() > 0, m in ("af", "ag"))
                self.assertEqual(v[:, 9].sum() > 0, m == "ag")
        np.testing.assert_array_equal(runs["ag"], rejoin.controlled(net, "ag", 201, 4, count=4))
        null = rejoin.controlled(net, "ag", 201, 4, count=4, cue=0.0, kick=0.0)
        np.testing.assert_array_equal(null[:, 0], null[:, 1])
        np.testing.assert_array_equal(null[:, 0], null[:, 2])
        np.testing.assert_array_equal(null[:, 4:8], 0.0)

    def test_only_one_cue_no_rewards_or_motor_history_and_true_40ms_packets(self):
        real_step = rejoin.Batch.step
        sent, packets, external = [], [], []

        class Capture(rejoin.Rhythm):
            def start(self, x, feedback, *, requests=None):
                packets.append((x.copy(), feedback.copy()))
                np.testing.assert_array_equal(requests, np.ones(len(x), bool))
                return super().start(x, feedback, requests=requests)

            def middle(self, x, feedback):
                packets.append((x.copy(), feedback.copy()))
                external.append(self.agent.u.copy())
                return super().middle(x, feedback)

            def complete(self, feedback):
                external.append(self.agent.u.copy())
                return super().complete(feedback)

        def capture(body, u):
            self.assertEqual(body.ticks, 2)
            sent.append(u.copy())
            return real_step(body, u)

        with patch.object(rejoin, "Rhythm", Capture), patch.object(rejoin.Batch, "step", capture):
            rejoin.controlled(weights(), "ae", 317, 4, count=3)
        warm = 2 * interrupt.WARM
        release = warm + 2 * (1 + 4)
        self.assertEqual(len(packets), release + 1)
        self.assertEqual(len(sent), release + 4 * rejoin.WINDOW)
        np.testing.assert_array_equal(external, sent[:release])
        np.testing.assert_array_equal(sent[warm:release], 0.0)
        self.assertGreater(abs(packets[warm][0][:, :2]).max(), 0.0)
        for x, r in packets[warm + 1 :]:
            np.testing.assert_array_equal(x[:, :2], 0.0)
            np.testing.assert_array_equal(r, 0.0)
        np.testing.assert_array_equal(packets[warm][1], 0.0)
        for i in range(release, len(sent), rejoin.WINDOW):
            np.testing.assert_array_equal(sent[i + 1 : i + rejoin.WINDOW], 0.0)
        np.testing.assert_array_equal(sent[-rejoin.WINDOW], 0.0)

    def test_previous_readings_motor_feedback_timing_and_noise_cannot_reveal_the_cue(self):
        x = np.zeros((2, 4))
        for field in ("x", "u", "r", "elapsed", "noise"):
            driver = rejoin.PathStream(weights(), 4, 2, [12, 12], continuous=True)
            driver.start(x, np.zeros(2))
            driver.middle(x, np.zeros(2))
            driver.agent.issue(np.zeros((2, 2)))
            driver.complete(np.zeros(2))
            if field == "noise":
                driver.agent.rng[1].random()
            elif field == "elapsed":
                driver.elapsed[1] = 1.0
            else:
                getattr(driver.agent, field)[1] = 1.0
            with self.subTest(field=field), self.assertRaises(ValueError):
                rejoin.release(driver, x, [1, 0])

    def test_free_control_masks_exactly_the_gap_and_excludes_the_cue(self):
        net = weights()
        for method in ("w", "af", "ag", "ag0"):
            gap = 4
            actual = rejoin.free_control(net, method, 27, gap, count=2)
            direct = interrupt.probe(net, 27, count=2, gap=gap, online=True, projections=rejoin.projections(method))
            np.testing.assert_array_equal(actual[:, 0], direct[:, :, 1 : gap + 1, 0].mean(2).T)
            np.testing.assert_array_equal(actual[:, 1], direct[:, :, gap + 1 :, 0].mean(2).T)

    def test_summary_checks_order_sources_projection_budgets_and_null_effects(self):
        data = rejoin.metadata()
        dims = (len(rejoin.METHODS), len(rejoin.GAPS), len(rejoin.SEEDS))
        x = np.zeros((*dims, rejoin.COUNT, len(rejoin.FIELDS)))
        x[2:4, ..., 8] = 1.0
        x[3, ..., 9] = 1.0
        data.update(
            values=x, canaries=x[..., :2, :].copy(), free=np.zeros((*dims, rejoin.COUNT, 2, len(interrupt.ARMS)))
        )
        x[..., 0] = 0.5
        x[..., 1] = 0.25
        x[..., 2] = 0.125
        data["free"][..., 0, 0] = 0.75
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rejoin.npz"
            archive.output(path, **data)
            rows = rejoin.summary(path)
            # The two gap lengths reuse the same eight blocks. Only the
            # shorter gap receives the synthetic half-point cue benefit.
            x[3, 0, ..., 1] -= 0.5
            data["free"][3, ..., 0, 0] -= 0.125
            archive.output(path, **data)
            delta = rejoin.projection_effect(path)
            self.assertEqual(delta["cue"], {"mean": 0.25, "wins": 8, "interval": (0.25, 0.25)})
            self.assertEqual(delta["free"], {"mean": -0.125, "wins": 0, "interval": (-0.125, -0.125)})
            self.assertEqual(delta["recovery"]["mean"], 0.0)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["cue"], 0.25)
        self.assertEqual(rows[0]["kick"], 0.375)
        self.assertEqual(rows[0]["free_replay"], 0.75)
        self.assertEqual(rows[-1]["method"], "ag0")
        for name in ("sources", "methods", "gaps", "seeds"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                rejoin.validate({**data, name: data[name][::-1]})
        for key, idx in (("canaries", (0, 0, 0, 0, 4)), ("values", (4, 0, 0, 0, 9)), ("values", (0, 0, 0, 0, 3))):
            broken = data[key].copy()
            broken[idx] = 0.5
            with self.subTest(key=key, index=idx), self.assertRaises(ValueError):
                rejoin.validate({**data, key: broken})
