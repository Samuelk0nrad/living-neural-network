"""An accelerator is useful only when the original experiment is reproduced exactly."""

import os
import pickle
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import device_projection as gpu
from lab.continual.loop import fast_projection as fp
from lab.continual.loop import lifetime_eval as ev
from lab.continual.loop import streaming
from lab.tests.test_loop_fast_projection import weights


class Checks(TestCase):
    def test_incomplete_gate_is_an_error(self):
        for families in (0, -1, 5):
            with self.assertRaises(ValueError):
                fp.check_products(None, None, *gpu.LAYOUT, families=families)

    def test_narrow_and_small_layouts_do_not_request_a_device(self):
        a, b = weights(128), weights()
        with (
            patch.object(gpu, "_library", side_effect=AssertionError),
            patch.object(fp, "for_visit", side_effect=lambda net, *other: net) as fallback,
        ):
            for net, body in ((a, "quad"), (b, "tracker")):
                with gpu.for_visit(net, body, 54161) as tested:
                    self.assertIs(net, tested)
        self.assertEqual(fallback.call_count, 2)

    def test_broken_projection_prevents_rollout_and_releases_slot(self):
        with (
            patch.object(gpu, "_DeviceWeights") as factory,
            patch.object(fp, "check_products", side_effect=RuntimeError("mismatch")),
            patch.object(streaming, "rollout", side_effect=AssertionError),
            self.assertRaisesRegex(RuntimeError, "mismatch"),
        ):
            ev.visit((weights(), "quad", [6137], 40), device=True)
        factory.return_value.close.assert_called_once_with()

    def test_independent_numpy_prefix_and_cleanup_on_error(self):
        source = weights()

        def trace(net, *args, **kwargs):
            if kwargs["length"] == 250:
                self.assertIs(net, source)
                raise InterruptedError
            self.assertIs(net, factory.return_value)
            return None, None

        with (
            patch.object(gpu, "_DeviceWeights") as factory,
            patch.object(fp, "check_products") as checked,
            patch.object(streaming, "rollout", side_effect=trace),
            self.assertRaises(InterruptedError),
        ):
            ev.visit((source, "quad", [6138], 0), device=True)
        checked.assert_called_once_with(factory.return_value.raw, source, *gpu.LAYOUT, families=1)
        factory.return_value.close.assert_called_once_with()


@skipUnless(os.environ.get("CHECK_DEVICE_PROJECTION") == "1", "Optional local CUDA projection test")
class Device(TestCase):
    def test_actual_products_and_commands_at_each_delay(self):
        net = weights()
        seeds = list(range(61900, 61908))
        for d in (0, 40):
            with gpu.for_visit(net, "quad", seeds[0], families=4) as tested:
                self.assertIsInstance(tested, gpu._DeviceWeights)
                with self.assertRaises(TypeError):
                    pickle.dumps(tested)
                with self.assertRaises(ValueError):
                    tested.raw(np.empty((9, *gpu.LAYOUT, 776), np.float32))
                scores = []
                for block in (net, tested):
                    trace = ev.Trace()
                    values, calls = streaming.rollout(block, "quad", seeds, d, length=12, trace=trace)
                    scores.append((values.tobytes(), calls.tobytes(), trace.digest.digest()))
                self.assertEqual(*scores)
            with self.assertRaises(RuntimeError):
                tested.raw(None)
