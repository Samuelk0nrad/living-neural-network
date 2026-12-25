"""Cross-check the optional offline multiplication against the standard implementation."""

import os
import pickle
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import fast_projection as fp
from lab.continual.loop import lifetime_eval, policy, streaming


def weights(width=256):
    rng = np.random.default_rng(591941)
    shapes = ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
    return policy.Weights(
        *(rng.normal(0, 0.025, size=s).astype(np.float32) for s in shapes), attention=True, change=40.0
    )


class Guard(TestCase):
    def test_ineligible_models_never_load_the_extension(self):
        net, small = weights(), weights(128)
        with patch.object(fp, "_backend", side_effect=AssertionError):
            self.assertIs(fp.accelerate(net, layout=(3, 2)), net)
            self.assertIs(fp.accelerate(small, strict=True), small)
        with patch.object(fp, "_backend", side_effect=RuntimeError("Unsupported")):
            self.assertIs(fp.accelerate(net), net)
            with self.assertRaises(RuntimeError):
                fp.accelerate(net, strict=True)

    def test_a_wrong_matrix_stops_the_visit_before_the_first_rollout(self):
        net = weights()

        def zero(*args):
            args[2].fill(0)

        with (
            patch.object(fp, "_backend", return_value=zero),
            patch.object(streaming, "rollout", side_effect=AssertionError),
            self.assertRaisesRegex(RuntimeError, "mismatch"),
        ):
            lifetime_eval.visit((net, "tracker", [62, 63], 40), packed=True)

    def test_short_prefix_uses_plain_numpy(self):
        net = weights()
        reference = weights()

        def reject(*args, **kw):
            if kw["length"] == 250:
                self.assertIs(args[0], net)
                raise InterruptedError
            self.assertIs(args[0], reference)
            return None, None

        with (
            patch.object(fp, "accelerate", return_value=reference),
            patch.object(streaming, "rollout", side_effect=reject),
            self.assertRaises(InterruptedError),
        ):
            lifetime_eval.visit((net, "tracker", [64, 65], 0), packed=True)


@skipUnless(os.environ.get("CHECK_PACKED_CPU") == "1", "Optional host-specific projection test")
class LocalProjection(TestCase):
    def test_repeated_inputs_and_unshared_fallbacks(self):
        net = weights()
        fast = fp.accelerate(net, strict=True)
        self.assertIsNot(fast, net)
        self.assertEqual(fast._checked, 3686400)
        rng = np.random.default_rng(29)
        for sensors, motors in fp.LAYOUTS:
            p = rng.normal(size=(8, sensors, motors, 776)).astype(np.float32)
            p[..., 256:512] = p[:, :1, :, 256:512]
            p[..., 512:768] = p[:, :, :1, 512:768]
            self.assertEqual(net.project_inputs(p).tobytes(), fast.project_inputs(p).tobytes())
            p[:, 1, :, 507] = 0.1875
            with patch.object(fp._Kernel, "raw", side_effect=AssertionError):
                self.assertEqual(net.project_inputs(p).tobytes(), fast.project_inputs(p).tobytes())
        with (
            patch.object(fp, "_backend", side_effect=RuntimeError("Different process")),
            self.assertRaisesRegex(RuntimeError, "Different process"),
        ):
            pickle.loads(pickle.dumps(fast))

    def test_fresh_traces_on_both_delays(self):
        net = weights()
        fast = fp.accelerate(net, strict=True)
        for b in ("tracker", "raw_drone", "quad"):
            for d in (0, 40):
                traces = []
                for model in (net, fast):
                    trace = lifetime_eval.Trace()
                    values, requests = streaming.rollout(model, b, list(range(83, 91)), d, length=14, trace=trace)
                    traces.append([values.tobytes(), requests.tobytes(), trace.digest.digest()])
                self.assertEqual(*traces)
