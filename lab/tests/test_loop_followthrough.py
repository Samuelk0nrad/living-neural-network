"""Use off-study examples to check matched clocks, intervention boundaries and pairing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    archive,
    capacity,
    cohort,
    consequence,
    interrupt,
    policy,
    streaming,
)
from lab.continual.loop import followthrough as f
from lab.continual.loop.rhythm import Rhythm
from lab.tests.test_loop_ablation import weights


class FollowThrough(TestCase):
    def test_same_parent_across_studies_must_reproduce_even_the_last_bit(self):
        baseline = (np.array([0.3]), np.array([0.1]))
        for field in range(2):
            changed = tuple(x.copy() for x in baseline)
            changed[field][0] = np.nextafter(changed[field][0], 1)
            with (
                TemporaryDirectory() as folder,
                patch.object(cohort, "FOLDER", Path(folder)),
                patch.object(f, "ROOT", Path(folder) / "followthrough"),
                patch.object(consequence, "SERIES", {"first": None, "combined": None}),
                patch.object(
                    f, "design", side_effect=lambda s: (("baseline" if s == "capacity" else "parent",), (1240,))
                ),
                patch.object(f, "read", return_value=baseline) as read,
            ):
                for series in ("capacity", "first", "combined"):
                    case = f.design(series)[0][0]
                    archive.output(f.trial(series, case, 1240), version=1)
                self.assertEqual(len(f.validate()), 3)
                read.side_effect = [baseline, baseline, changed]
                with self.assertRaisesRegex(ValueError, "shared parent"):
                    f.validate()

    def test_short_files_must_match_across_combination_and_scaling(self):
        combined, scaled = consequence.extensions("do3072", "cq3072")
        for shared in scaled.short:
            with (
                TemporaryDirectory() as folder,
                patch.object(cohort, "FOLDER", Path(folder)),
                patch.object(f, "ROOT", Path(folder) / "followthrough"),
                patch.object(consequence, "SERIES", {"combined": combined, "scaled": scaled}),
                patch.object(
                    f,
                    "design",
                    side_effect=lambda s, name=shared: (("baseline" if s == "capacity" else name,), (1240,)),
                ),
                patch.object(f, "read", return_value=(np.zeros(1), np.ones(1))) as read,
            ):
                for series in ("capacity", "combined", "scaled"):
                    archive.output(f.trial(series, f.design(series)[0][0], 1240), version=1)
                self.assertEqual(len(f.validate()), 3)
                read.side_effect = [(np.zeros(1), np.ones(1))] * 2 + [(np.zeros(1), np.zeros(1))]
                with self.assertRaisesRegex(ValueError, "shared " + shared):
                    f.validate()

    def test_registered_comparisons_share_worlds_without_reusing_another_block(self):
        self.assertEqual(f.design("capacity"), (capacity.CASES, capacity.FITS))
        for key, spec in consequence.SERIES.items():
            self.assertEqual(f.design(key), (spec.cases, cohort.FITS))
        physical = [s for i in cohort.FITS for s in f.starts(i)]
        cables = [f.cable_seed(i) + j for i in cohort.FITS for j in range(f.CABLES)]
        self.assertEqual(len(set(physical + cables)), len(cohort.FITS) * (cohort.LIVES + f.CABLES))

    def test_private_update_sees_only_previous_measurement_and_first_command(self):
        net, seeds = weights(), (891401, 891402)
        actor = Rhythm(net, 3, 2, seeds)
        x, r = np.ones((2, 3)), np.array([0.3, -0.1])
        first = actor.start(x, r, requests=[True, True])
        with patch.object(actor.agent, "update", side_effect=AssertionError("Leaked a reading")):
            actor.middle(np.full_like(x, np.nan), np.full_like(r, np.nan), evidence="repeat")
        np.testing.assert_array_equal(actor.agent.x, x)
        np.testing.assert_array_equal(actor.agent.r, r.astype(np.float32))
        np.testing.assert_array_equal(actor.elapsed, [1, 1])
        np.testing.assert_array_equal(actor.agent.calls, [2, 2])
        control = policy.Stream(net, 3, 2, seeds)
        control.receive(x, r, price=0.25)
        np.testing.assert_array_equal(control.issue(), first)
        control.revise()
        np.testing.assert_array_equal(actor.agent.h, control.h)
        np.testing.assert_array_equal(actor.agent.u, control.issue())

    def test_removing_both_effects_of_private_pass_recovers_every_first_only_command(self):
        net, seeds = weights(), (891403, 891404)
        for lag in archive.DELAYS:
            with patch.object(f, "WINDOWS", 6):
                once, private, fresh = f.visit((net, seeds, "cartpole", lag))
            for row, calls in zip((once, private, fresh), (1, 2, 2), strict=True):
                self.assertTrue((row[:, 5] == calls).all())
            self.assertTrue((private[:, 7] > 0).all())
            recovered, _ = streaming.rollout(
                net, "cartpole", seeds, lag, length=6, schedule=np.full((6, 2), 2), evidence="repeat", keep="neither"
            )
            np.testing.assert_array_equal(once[:, :5], recovered[:, :5])

    def test_cable_masks_both_target_and_feedback_until_visibility_returns(self):
        net, seed = weights(), 891430
        packets = []

        class Capture(Rhythm):
            def start(self, x, feedback, **kw):
                packets.append((x.copy(), feedback.copy()))
                return super().start(x, feedback, **kw)

            def middle(self, x, feedback, **kw):
                packets.append((x.copy(), feedback.copy()))
                return super().middle(x, feedback, **kw)

        with patch.object(interrupt, "Rhythm", Capture):
            raw = interrupt.probe(net, seed, count=4, gap=f.GAP, online=True, full_rate=True)
        cue = 2 * interrupt.WARM
        returned = cue + 2 * (1 + f.GAP)
        self.assertTrue(np.all(raw[..., 3] == 2))
        self.assertEqual(len(packets) - returned, 2 * interrupt.RETURN)
        self.assertTrue(np.any(packets[cue][0][:4, :2]))
        for x, r in packets[cue + 1 : returned]:
            self.assertFalse(np.any(x[:4, :2]))
            self.assertFalse(np.any(r[:4]))
        self.assertTrue(np.any(packets[returned][0][:4, :2]))
        self.assertTrue(np.any(packets[returned][1][:4]))
        with patch.object(f, "CABLES", 4):
            summary = f.cable(net, seed)
        for name, row in zip(f.ARMS, summary, strict=True):
            src = raw[interrupt.ARMS.index(name)]
            np.testing.assert_array_equal(row[:, 0], src[:, 1 : f.GAP + 1].mean(1))
            np.testing.assert_array_equal(row[:, 1], src[:, 1 + f.GAP :].mean(1))

    def test_no_kick_reproduces_undisturbed_steering(self):
        net = weights()
        rows = interrupt.probe(net, 891450, count=3, gap=2, online=True, kick=0, full_rate=True)
        for name in ("replay", "quiet"):
            np.testing.assert_array_equal(rows[0], rows[interrupt.ARMS.index(name)])
        with self.assertRaises(ValueError):
            interrupt.probe(net, 891450, full_rate=True)
        with self.assertRaises(ValueError):
            interrupt.probe(net, 891450, online=True, full_rate=True, projections={})

    def test_scores_weight_independent_training_runs_and_check_every_clock(self):
        fits = capacity.FITS
        native = np.zeros((3, len(streaming.MAIN), 2, cohort.LIVES, len(streaming.FIELDS)))
        native[..., 5] = np.array([1, 2, 2])[:, None, None, None]
        native[1, ..., 0] = 0.1
        native[2, ..., 0] = 0.3
        native[0, streaming.MAIN.index("quad"), 1, 0, 3] = 3
        cable = np.zeros((3, f.CABLES, 2, len(interrupt.FIELDS)))
        cable[..., 3] = 2
        cable[0, :, 0, 0] = 0.2
        cable[1, :, 0, 0] = -0.3
        cable[2, :, 1, 0] = 0.4
        meta = f.metadata("capacity", "baseline", fits[0], "test")
        data = {**meta, "native": native, "cable": cable}
        f.check(data, meta)
        for k, bad in (("source", "swapped"), ("cable_seed", 0), ("windows", 999)):
            with self.assertRaises(ValueError):
                f.check({**data, k: bad}, meta)
        for k, entry, value in (
            ("native", (2, 0, 1, 1, 5), 1),
            ("native", (0, 0, 0, 0, 0), np.nan),
            ("cable", (1, 0, 0, 2), 1),
            ("cable", (0, 0, 1, 3), 1),
        ):
            bad = data[k].copy()
            bad[entry] = value
            with self.assertRaises(ValueError):
                f.check({**data, k: bad}, meta)
        changed = native.copy()
        changed[1, ..., 0] = -0.1
        rows = [(native, cable)] * (len(fits) - 1) + [(changed, cable)]
        scores = f.summarize(rows, fits)
        self.assertEqual(scores["extra"]["positive"], len(fits) - 1)
        self.assertAlmostEqual(scores["extra"]["gain"], 0.075)
        self.assertAlmostEqual(scores["information"]["gain"], 0.225)
        self.assertEqual(scores["once"]["ordinary"]["quad"], 0)
        self.assertEqual(scores["once"]["delayed_failures"]["quad"], 3 * len(fits))
        self.assertAlmostEqual(scores["cable"]["gap"]["response"]["gain"], 0.5)
        self.assertAlmostEqual(scores["cable"]["recovery"]["disturbance"]["gain"], -0.4)
        json.dumps(scores, allow_nan=False)
