"""Paired checkpoint, intervention and start-resampling checks for the retention probe."""

import csv
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import influence_probe as probe
from lab.continual.loop import phase_retention as phase
from lab.tests.test_loop_ablation import weights


class PhaseRetention(TestCase):
    seeds = (2214901, 2214902)

    def test_histories_share_commands_and_each_fork_measures_a_held_command(self):
        _, _, fast = phase.trajectory("polar", self.seeds, 40)
        worlds, mapping, slow = phase.trajectory("polar", self.seeds, 80)
        np.testing.assert_array_equal(fast.sent, slow.sent)
        np.testing.assert_array_equal(fast.noise[::2], slow.noise[: len(fast.noise[::2])])
        np.testing.assert_array_equal(slow.sent[-probe.REST :], 0)
        world, _ = probe.setup("polar", self.seeds[:1])
        for t, u in enumerate(slow.sent[:, 0]):
            reward = world[0].step(u, ticks=4)
            self.assertEqual(reward, slow.reward[t + 1, 0])
            np.testing.assert_array_equal(world[0].observation, slow.x[t + 1, 0])
        before = worlds[0].observation.copy()
        for ticks, truth in ((2, probe.forks(worlds, mapping, phase.COMMANDS)), (4, phase.forks80(worlds, mapping))):
            readings = []
            for command in phase.COMMANDS:
                copy = deepcopy(worlds[0])
                copy.step(command, ticks=ticks)
                readings.append(copy.observation)
            np.testing.assert_array_equal(truth[0], np.array(readings) - readings[0])
            np.testing.assert_array_equal(worlds[0].observation, before)

    def test_only_earlier_motor_labels_change_and_all_predictions_precede_simulation(self):
        views = []
        predict, forks = phase.predict, probe.forks

        def record(net, seeds, tape, ms):
            views.append(tape)
            return predict(net, seeds, tape, ms)

        def measure(*args):
            self.assertEqual(len(views), len(phase.CASES) * len(phase.STAGES) + 2)
            return forks(*args)

        model = weights()
        with patch.object(phase, "predict", record), patch.object(probe, "forks", measure):
            predictions, restored, _ = phase.collect("arm", self.seeds, 80, [(model, model, model)])
        correct, switched, recovered, coasts = views[:4]
        for attr in ("x", "noise", "reward"):
            for view in (switched, recovered):
                np.testing.assert_array_equal(getattr(correct, attr), getattr(view, attr))
        self.assertFalse(np.array_equal(switched.sent, correct.sent))
        cut = phase.PULSES - 8
        np.testing.assert_array_equal(recovered.sent[:cut], switched.sent[:cut])
        np.testing.assert_array_equal(recovered.sent[cut:], correct.sent[cut:])
        np.testing.assert_array_equal(coasts.sent, correct.sent[-probe.REST :])
        np.testing.assert_array_equal(restored, predictions[:, 1:, 0])

    def test_restore_changes_only_motion_weights_and_bias(self):
        physics = weights()
        later = replace(physics, mix=physics.mix + 0.25, read=physics.read + 0.125, read_bias=physics.read_bias - 0.125)
        old = [a.copy() for a in later.arrays]
        restored = phase.restore(physics, later)
        for before, after in zip(old, later.arrays, strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(restored.mix, later.mix)
        np.testing.assert_array_equal(restored.mix_bias, later.mix_bias)
        for key in ("read", "read_bias"):
            expected = getattr(later, key).copy()
            expected[1] = getattr(physics, key)[1]
            np.testing.assert_array_equal(getattr(restored, key), expected)

    def test_bootstrap_matches_direct_scoring_with_ties_and_unequal_effect_sizes(self):
        # Start 0 is right, start 1 wrong and start 2 tied. Joint commands remain correct.
        y = (phase.COMMANDS @ np.array([[1.0, -1.0], [3.0, 0.5]])) * np.array([1, 3, 7])[:, None, None]
        p = np.broadcast_to(y, (2, 3, 4, *y.shape)).copy()
        p[0, 1, 0, 1, 1:5] *= -1
        p[0, 1, 0, 2, 1:5] = 0
        scores = phase.scores(p, y)
        self.assertAlmostEqual(scores[0, 1, 0, phase.METRICS.index("sign")], (1 + 7 / 2) / 11)
        self.assertEqual(scores[0, 1, 0, phase.METRICS.index("joint_sign")], 1)
        draws = np.array([[1, 1, 1], [1, 2, 0], [0, 0, 3]])
        samples = phase.resample(p, y, draws)
        for counts, sample in zip(draws, samples, strict=True):
            idx = np.repeat(np.arange(len(y)), counts)
            direct = [probe.direction(row[idx, 1:5], y[idx, 1:5]) for row in p[:, 1, 0]]
            self.assertAlmostEqual(sample[1, 0], np.mean(direct))
        changes = {row["contrast"]: row for row in phase.intervals(samples)}
        self.assertAlmostEqual(changes["goals_minus_physics"]["estimate"], samples[0, 1, 0] - 1)
        self.assertEqual(changes["online_minus_physics"]["low"], 0)
        with self.assertRaises(ValueError):
            phase.resample(p, np.zeros_like(y), draws)

    def test_archived_checkpoint_digests_and_motion_rows_match_verified_longer_triples(self):
        models, sources = phase.checkpoints()
        self.assertEqual(len(models), len(phase.FITS))
        phase.check(phase.RESULTS / "checkpoints.csv", sources)

    def test_archive_rejects_changed_source_before_replay_and_checks_every_result(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "probe"
            sources = [{"fit": 17, "physics": "old", "goals": "same", "online": "same"}]
            tables = {"summary.csv": [{"stage": "goals", "sign": 0.25, "skill": -0.5}]}
            with (
                patch.object(phase, "RESULTS", folder),
                patch.object(phase, "checkpoints", return_value=([], sources)),
                patch.object(phase, "evaluate", return_value=tables) as evaluate,
                patch("builtins.print"),
            ):
                phase.main(["--out", str(folder)])
                phase.main([])
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    phase.main(["--out", str(folder)])
                path = folder / "summary.csv"
                original = path.read_text()
                for before, after in (("stage", "name"), ("goals", "online"), ("0.25", "0.5"), ("-0.5", "nan")):
                    path.write_text(original.replace(before, after))
                    with self.assertRaises(ValueError):
                        phase.main([])
                path.write_text(original)
                sources[0]["physics"] = "changed"
                evaluate.reset_mock()
                with self.assertRaisesRegex(ValueError, "physics"):
                    phase.main([])
                evaluate.assert_not_called()
                with (folder / "checkpoints.csv").open() as stream:
                    self.assertEqual(next(csv.DictReader(stream))["physics"], "old")
