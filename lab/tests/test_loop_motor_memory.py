"""Keep discovery scores out of the one registered tracker test."""

from unittest import TestCase

import numpy as np

from lab.continual.loop import motor_memory as m


def example(plan=m.trials.PLAN):
    shapes = m.trials.shapes(plan)
    return {k: np.zeros((12, *shapes[k])) for k in ("values", "lag", "switch", "reversal")}


class MotorMemory(TestCase):
    def test_exact_direction_first_two_seconds_and_disjoint_blocks(self):
        plan = m.trials.PLAN
        data = example()
        c = plan.cases.index("continuous")
        z = plan.cases.index("clear")
        t = m.BODIES.index("tracker")
        wires = data["switch"]
        wires[:, c, :, t, 0] = 0.2
        wires[:, z, :, t, 0] = 0.3
        wires[:, c, :, t, 2] = 0.75
        wires[:, z, :, t, 2] = 0.6
        wires[:6, c, :, t, 2] = -0.25
        wires[:, c, :, t, 1] = 0.9
        wires[:, z, :, t, 1] = -0.2
        wires[:, c, :, 0, 2] = -1.0
        record = m.summarize(data)

        def pair(part):
            return record[part]["changes"]["continuous-clear"]["tracker_10-12"]

        self.assertEqual(len(record["discovery"]["fits"]), 6)
        self.assertEqual(record["replication"]["fits"], tuple(range(1246, 1252)))
        self.assertNotIn("p", pair("all")["cost"])
        self.assertNotIn("p", pair("discovery")["cost"])
        self.assertAlmostEqual(pair("replication")["steady"]["gain"], 0.15)
        self.assertAlmostEqual(pair("replication")["switched"]["gain"], -0.1)
        trial = pair("replication")["cost"]
        self.assertAlmostEqual(trial["gain"], 0.25)
        self.assertEqual(trial["p"], 1 / 64)
        self.assertTrue(trial["passed"])
        self.assertLess(pair("all")["cost"]["gain"], 0)
        self.assertLess(record["replication"]["changes"]["continuous-clear"]["tracker_10-20"]["cost"]["gain"], 0)
        tests = [
            row
            for s in record.values()
            for a in s["changes"].values()
            for d in a.values()
            for row in d.values()
            if "p" in row
        ]
        self.assertEqual(tests, [trial])
        self.assertIn("0.015625", m.results({"coverage": record}))
        wires[6, c, :, t, 2] = -0.25
        record = m.summarize(data)
        x = pair("replication")["cost"]
        self.assertEqual(x["p"], 7 / 64)
        self.assertFalse(x["passed"])

    def test_ties_and_starts_are_not_extra_units(self):
        tied = m.interval(np.array([1] * 5 + [0]), confirm=True)
        self.assertEqual(tied["p"], 0.03125)
        self.assertEqual(m.interval(np.zeros(6), confirm=True)["p"], 1)
        with self.assertRaises(ValueError):
            m.interval(np.zeros(12), confirm=True)
        with self.assertRaises(ValueError):
            m.interval(np.zeros((6, 8)))
        with self.assertRaises(ValueError):
            m.interval(np.full(6, np.nan))

    def test_goal_before_and_after_is_not_a_steady_control(self):
        x = example()
        x["reversal"][..., 0, :] = 0.3, 0.7, 0.2
        x["reversal"][..., 1, :] = -0.55
        x["lag"][:, :, :, 1, :, 2] = 0.2
        x["values"][:, :, :7, 0, :, 2] = 0.33
        x["values"][:, :, 7:, 0, :, 2] = 0.9
        x["values"][:, :, :, 1, :, 2] = -0.7
        row = m.signals(x, m.trials.PLAN)["parent"]["boundaries"]
        self.assertEqual(len(m.streaming.MAIN), 7)
        for k, v in zip(
            ("goal_before", "goal_two", "goal_ten", "goal_drop", "ordinary", "delayed", "lag_cost"),
            (0.3, 0.7, 0.2, 0.1, 0.33, 0.2, 0.13),
            strict=True,
        ):
            np.testing.assert_allclose(row[k], v)
        x["lag"] = x["lag"][:10]
        with self.assertRaises(ValueError):
            m.signals(x, m.trials.PLAN)

    def test_followups_are_descriptive(self):
        for plan in m.PLANS[1:]:
            r = m.summarize(example(plan), plan)
            self.assertEqual(set(r), {"all"})
            self.assertEqual(tuple(r["all"]["means"]), plan.cases)
            for s in r["all"]["changes"].values():
                for v in s.values():
                    for row in v.values():
                        self.assertNotIn("p", row)
