"""Small public-format fixtures for the four-device physics contrasts."""

import json
import unittest

from lab.continual.loop.four_physics import markdown, physics


def _student(panel, lesson, fit, value):
    def pulse(delta):
        return {
            "pulse1": {
                "by_lesson": {lesson: {"single": {"direction": 0.99}}},
                "by_family": {
                    family: {
                        lesson: {
                            "single": {"finite": True, "direction": v, "skill": -v},
                            "permuted": {"single": {"direction": 0.0}},
                        }
                    }
                    for family, v in (("arm", delta), ("flight", 1 - delta))
                },
            }
        }

    pre = {"response": 0, "prior": 1024, "extra": 2048}[panel]
    report = {"study": {"pre": pre, "goals": 3072}, "control": pulse(value / 2)}
    if pre:
        report["physics"] = pulse(value)
    views = [
        {"name": name, "channels": width, "lag_ms": lag, "mode": mode, "stable_s": x, "reward": -x}
        for width, v in ((12, value), (38, 2 * value))
        for name, mode, lag, x in (
            (lesson, "own", None, v),
            (lesson, "own", 0, 7),
            (lesson, "own", 40, 8),
            (lesson, "tied", None, 9),
            ("other", "own", None, 10),
        )
    ]
    return {
        "panel": panel,
        "lesson": lesson,
        "fit": fit,
        "arm": value,
        "planar": -value,
        "arm_parent": 0,
        "planar_parent": 0,
        "flight": views,
        "transfer": report,
    }


class FourPhysics(unittest.TestCase):
    def test_matched_fits_and_stages(self):
        rows = [{"panel": "launch"}]
        for fit, a, b in ((1245, 0.125, 0.25), (1241, 0.75, 0.25)):
            rows += [_student("prior", "motion", fit, a), _student("prior", "wrong", fit, b)]
        rows += [_student("prior", "motion", 1242, 1), _student("prior", "wrong", 1243, 0.25)]
        data = physics(rows)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(data["budgets"]["prior"], {"pre": 1024, "goals": 3072})
        self.assertNotIn(1242, data["missing"]["prior/motion"])
        self.assertIn(1242, data["missing"]["prior/wrong"])
        scores = data["contrasts"]["prior/motion - prior/wrong"]
        arm = scores["physics_arm_direction"]
        self.assertEqual(arm["by_fit"], {"1241": 0.5, "1245": -0.125})
        self.assertEqual(arm["interval"], [-0.125, 0.5])
        self.assertEqual((arm["positive"], arm["n"]), (1, 2))
        self.assertEqual(scores["control_arm_direction"]["mean"], 0.09375)
        self.assertEqual(scores["physics_arm_skill"]["mean"], -0.1875)
        self.assertEqual(scores["control_planar_direction"]["mean"], -0.09375)
        self.assertEqual(scores["arm"]["mean"], 0.1875)
        self.assertEqual(scores["planar"]["mean"], -0.1875)
        self.assertEqual(scores["stable12_s"]["mean"], 0.1875)
        self.assertEqual(scores["stable38_s"]["mean"], 0.375)
        self.assertEqual(scores["reward38"]["mean"], -0.375)

    def test_budget_and_missing_metrics(self):
        rows = [_student("extra", "motion", 1241, 0.5), _student("prior", "motion", 1241, 0.25)]
        rows[0]["transfer"]["control"]["pulse1"]["by_family"]["arm"]["motion"]["single"]["direction"] = None
        rows[1]["flight"] = []
        scores = physics(rows)["contrasts"]["extra/motion - prior/motion"]
        self.assertEqual(scores["physics_arm_direction"]["mean"], 0.25)
        self.assertEqual(scores["control_arm_direction"]["n"], 0)
        self.assertIsNone(scores["control_arm_direction"]["mean"])
        self.assertEqual(scores["control_arm_skill"]["n"], 1)
        self.assertIsNone(scores["control_arm_skill"]["interval"])
        self.assertIsNone(scores["reward12"]["mean"])
        self.assertEqual(scores["arm"]["n"], 1)

    def test_rehearsal_has_no_pretraining_endpoint(self):
        rows = [_student("response", "strong", 1241, 0.5), _student("response", "wrong", 1241, 0.25)]
        scores = physics(rows)["contrasts"]["response/strong - response/wrong"]
        self.assertNotIn("physics_arm_direction", scores)
        self.assertEqual(scores["control_arm_direction"]["mean"], 0.125)
        page = markdown(rows)
        self.assertIn("response/strong - response/wrong | +0.1250 (1)", page)
        self.assertIn("Missing student rows", page)

    def test_invalid_budget_duplicate_fit_duplicate_flight(self):
        row = _student("extra", "motion", 1241, 0.5)
        with self.assertRaises(ValueError):
            physics([row, row])
        with self.assertRaises(ValueError):
            physics([{**row, "flight": row["flight"] * 2}])
        row["transfer"]["study"]["pre"] = 1024
        with self.assertRaises(ValueError):
            physics([row])


if __name__ == "__main__":
    unittest.main()
