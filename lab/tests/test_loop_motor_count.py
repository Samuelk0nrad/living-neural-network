"""Motor-count sensitivity on clamped histories, without a simulator or training."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import motor_count as probe
from lab.tests.test_loop_ablation import weights


class MotorCount(TestCase):
    def test_one_pulsed_column_scales_each_single_pass_sensor_difference_as_inverse_motor_count(self):
        tape = probe.Tape()
        base = tape.warm(weights(), 2)
        reference = tape.pulse(base, np.arange(2))
        self.assertGreater(abs(reference["sensor"]).max(), 1e-4)
        self.assertGreater(abs(reference["peer2"]).max(), 1e-6)
        for motors in (4, 8, 16):
            columns = np.arange(motors) % 2
            response = tape.pulse(probe.replicate(base, columns), columns)
            np.testing.assert_allclose(response["sensor"], reference["sensor"] * 2 / motors, rtol=0, atol=1e-7)
            np.testing.assert_allclose(response["own1"], reference["own1"], rtol=0, atol=1e-6)
            np.testing.assert_array_equal(response["peer1"], 0)

    def test_coherent_pulse_preserves_both_updates_and_forecasts_for_both_queries(self):
        tape = probe.Tape()
        for query in ("single", "joint"):
            base = tape.warm(replace(weights(), query=query), 2)
            reference = tape.pulse(base, np.arange(2))
            columns = np.arange(8) % 2
            response = tape.pulse(probe.replicate(base, columns), columns, coherent=True)
            for key in probe.METRICS:
                np.testing.assert_allclose(response[key], reference[key], rtol=0, atol=1e-6)

    def test_independent_pulse_matches_two_fresh_replays_with_the_next_command_clamped(self):
        tape = probe.Tape()
        np.testing.assert_array_equal(tape.noise[::2], tape.noise[1::2])
        net = weights()
        base = tape.warm(net, 3)
        original = base.h.copy()
        delta = tape.pulse(base, np.arange(3))
        np.testing.assert_array_equal(base.h, original)
        np.testing.assert_array_equal(base.u, tape.command[probe.WARMUP - 1, :, :3])

        def replay(value):
            state = tape.warm(net, 3)
            command = tape.command[-2, :, :3].copy()
            command[:, 0] = value
            forecast = state.forecast(command)[0]
            state.issue(command)
            first = state.receive(tape.x[-2], tape.reward[-2], elapsed=0.5, noise=tape.noise[-2, :, :3])
            state.issue(tape.command[-1, :, :3])
            second = state.receive(tape.x[-1], tape.reward[-1], elapsed=0.5, noise=tape.noise[-1, :, :3])
            return forecast, first[:, 0], first[:, 1:2], second[:, 0], second[:, 1:2]

        for key, high, low in zip(probe.METRICS, replay(0.5), replay(-0.5), strict=True):
            np.testing.assert_array_equal(delta[key], high.astype(float) - low)

    def test_all_panels_share_a_baseline_and_only_claim_the_applicable_identities(self):
        rows = {(r["panel"], r["motors"]): r for r in probe.measure(replace(weights(), query="joint"), probe.Tape())}
        self.assertEqual(len(rows), 14)
        for key in probe.METRICS:
            baseline = rows["independent", 2][key]
            self.assertEqual(rows["repeated", 2][key], baseline)
            self.assertEqual(rows["coherent", 2][key], baseline)
        for key in ("peer1", "peer2"):
            self.assertIsNone(rows["independent", 1][key])
        self.assertIsNone(rows["independent", 16]["own_identity_max_error"])
        self.assertIsNone(rows["repeated", 16]["sensor_identity_max_error"])
        self.assertIsNotNone(rows["coherent", 16]["sensor_identity_max_error"])
        self.assertNotEqual(rows["independent", 16]["sensor"], rows["repeated", 16]["sensor"])

    def test_summary_averages_fit_rms_and_preserves_absent_peers(self):
        rows = [
            {
                "family": "test",
                "panel": "independent",
                "motors": 1,
                "sensor": v,
                "own1": v,
                "own2": v,
                "peer1": None,
                "peer2": None,
            }
            for v in (0.25, 0.75)
        ]
        (summary,) = probe.summarize(rows)
        self.assertEqual(summary["sensor"], 0.5)
        self.assertIsNone(summary["peer2"])

    def test_default_checks_every_field_and_only_explicit_new_destinations_can_be_written(self):
        tables = {
            "by_fit.csv": [next(probe.measure(weights(), probe.Tape()))],
            "summary.csv": [{"family": "paired", "motors": 1, "sensor": 0.25, "peer1": None}],
        }
        with TemporaryDirectory() as tmp, patch.object(probe, "evaluate", return_value=tables), patch("builtins.print"):
            folder = Path(tmp) / "probe"
            probe.main(["--out", str(folder)])
            path = folder / "summary.csv"
            original = path.read_bytes()
            self.assertNotIn(b"\r", original)
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                probe.main(["--out", str(folder)])
            with patch.object(probe, "RESULTS", folder):
                probe.main([])
                for before, after in ((b"paired", b"other"), (b"0.25", b"0.2"), (b",\n", b",0\n"), (b"motors", b"id")):
                    changed = original.replace(before, after)
                    path.write_bytes(changed)
                    with self.assertRaises(ValueError):
                        probe.main([])
                    self.assertEqual(path.read_bytes(), changed)
                path.write_bytes(original + original.splitlines(keepends=True)[1])
                with self.assertRaisesRegex(ValueError, "row count"):
                    probe.main([])
