"""Account for work within the correct sensor interval and verify actual simulator visits."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import policy, timing


def pilot(name, root):
    rng = np.random.default_rng(72)
    w = 10
    params = [rng.normal(0, 0.15, s).astype(np.float32) for s in ((2 * w, 3 * w + 9), (2 * w,), (8, w), (8,))]
    net = policy.Weights(*params, attention=True, change=40.0, time_feature=True)
    clock = {"z3072": "future", "ad3072": "anchored", "ag3072": "continuous"}[name]
    return net, {"recipe": {"fork": 3, "depth": 3, "clock": clock}}


class PacketTiming(TestCase):
    def test_latest_fixed_files_use_two_packets_and_replay_on_every_layout(self):
        order = list(timing.schedule())
        self.assertEqual(len(order), len(set(order)))
        for case in ("long-mixed", "long-changing"):
            self.assertEqual(
                {(body, seed) for k, body, seed in order if k == case},
                {(body, seed) for body in timing.LAYOUTS for seed in timing.SEEDS},
            )
            for body in timing.LAYOUTS:
                row = timing.time_visit(case, body, timing.SEEDS[0], None, length=4)
                self.assertEqual(row["calls"], [2] * 4)
                timing.replay(row, None)
                self.assertEqual(timing.identity(case, None), timing.live_files.SPECS["r12-" + case]["sha256"])

    def test_deadlines_include_projections_in_both_windows(self):
        # First interval overruns on cycle one and the second on cycle two.
        # Every controller-only 80 ms cycle is within budget.
        ns = np.array([[5, 37, 8, 1, 1, 4, 1], [4, 1, 6, 1, 35, 34, 2]]) * 1_000_000
        data = {"runs": [{"case": "ongoing", "body": "rover", "samples_ns": ns}]}
        stats = timing.summary(data, "ongoing")
        for key, n, misses, worst in (
            ("before_packet", 2, 1, 42),
            ("after_packet", 2, 1, 41),
            ("packets", 4, 2, 42),
            ("synchronous_packets", 4, 1, 45),
            ("total", 2, 0, 55),
            ("complete", 2, 1, 83),
            ("complete_packets", 4, 2, 43),
            ("first", 2, 0, 5),
            ("middle", 2, 0, 8),
            ("projection_before", 2, 0, 37),
            ("projection_after", 2, 0, 34),
        ):
            self.assertEqual((stats[key]["n"], stats[key]["misses"], stats[key]["worst"]), (n, misses, worst), key)
        self.assertEqual(stats["total"]["median"], 50.5)
        # Sequential packet-to-command waits are 5, 37+8, 4+1+4 and 1+6 ms.
        self.assertEqual(stats["synchronous_packets"]["median"], 8)
        self.assertEqual(stats["packets"]["deadline"], 40)
        data["runs"][0].update(case="single", samples_ns=[[70_000_000, 0, 0, 1, 12_000_000, 0, 0]])
        stats = timing.summary(data, "single")
        self.assertEqual(stats["packets"]["deadline"], 80)
        self.assertEqual(stats["packets"]["misses"], 0)
        self.assertEqual(stats["complete_packets"]["misses"], 1)

    @patch.object(timing.exercises, "model", pilot)
    def test_independent_simulator_reproduces_both_windows_and_costs(self):
        for case in timing.PILOTS:
            row = timing.time_visit(case, "rover", 445000, None, length=12)
            timing.replay(row, None)
            paths = np.asarray(row["paths"])
            self.assertEqual(paths.shape, (12, 2, 3))
            self.assertEqual(bool(paths[:, 0].any()), case != "no-extra")
            self.assertEqual(bool(paths[:, 1].any()), case == "ongoing")
            self.assertEqual(timing.summary({"runs": [row]}, case)["packets"]["n"], 24)
            altered = deepcopy(row)
            altered["paths"][4][0][1] = (altered["paths"][4][0][1] + 1) % 3
            with self.assertRaisesRegex(ValueError, "path budget"):
                timing.replay(altered, None)
            row["mean"] += 0.01
            with self.assertRaisesRegex(ValueError, "trajectory"):
                timing.replay(row, None)

    @patch.object(timing.exercises, "model", pilot)
    @patch.object(timing.model_latency, "machine", lambda: {"affinity": [1]})
    @patch.multiple(
        timing,
        LENGTH=8,
        SEEDS=(445000,),
        LAYOUTS={"rover": (2, 2)},
        CASES=timing.TWO_WINDOWS,
        identity=lambda case, root: "ag-digest",
    )
    def test_rejects_bad_durations_costs_and_tampered_measurements(self):
        data = json.loads(json.dumps(timing.collect(None)))
        self.assertIs(timing.validate(data, None), data)
        for case, field, index, value, error in (
            ("ongoing", "samples_ns", (1, 5), 0, "projection timing"),
            ("ongoing", "samples_ns", (1, 0), -1, "measured time"),
            ("ongoing", "calls", (1,), 1, "call count"),
            ("no-extra", "paths", (2, 1, 0), 1, "path budget"),
            ("ongoing", "samples_ns", (1, 0), 1, "Changed timing"),
        ):
            changed = deepcopy(data)
            sample = next(r for r in changed["runs"] if r["case"] == case)[field]
            for idx in index[:-1]:
                sample = sample[idx]
            sample[index[-1]] = value
            with self.assertRaisesRegex(ValueError, error):
                timing.validate(changed, None)
