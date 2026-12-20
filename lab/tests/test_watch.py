import base64
import json
import unittest

import numpy as np

from lab.watch.server import make_app, summary
from lab.watch.session import Session


def frame(session):
    cursors = {"fine": (-1, 0), "coarse": (-1, 0), "events": (-1, 0)}
    snapshot = session.snapshot(cursors)
    json.dumps(snapshot, allow_nan=False)
    return snapshot


class ViewerTests(unittest.TestCase):
    def test_opening_a_new_body_clears_the_previous_motors(self):
        session = Session("noise", "quad")
        session.tick()
        session.enter("tracker")
        self.assertEqual(frame(session)["view"]["thrust"], [0, 0])
        self.assertFalse(session.commands)

    def test_frames_do_not_draw_extra_noise_or_reveal_a_failed_sensor(self):
        for port in ("retina", "ears"):
            with self.subTest(port=port):
                session = Session("noise", f"tracker:camera=False,{port}=True")
                values = frame(session)["view"][port]
                self.assertTrue(any(values))
                self.assertEqual(values, frame(session)["view"][port])
                session.event(f"fail:{port}")
                self.assertFalse(any(frame(session)["view"][port]))

    def test_camera_is_full_size_only_in_the_view(self):
        session = Session("stack", "scene")
        s = frame(session)
        picture = s["view"]["picture"]
        self.assertEqual(len(base64.b64decode(picture["rgb"])), 128 * 128 * 3)
        port = next(p for p in s["wires"]["sensors"] if p["name"] == "picture")
        self.assertEqual(port["size"], 128 * 128 * 3)
        self.assertLessEqual(len(port["values"]), 128 * 3)
        self.assertLess(len(json.dumps(s)), 90_000)
        session.event("fail:picture")
        self.assertFalse(any(base64.b64decode(frame(session)["view"]["picture"]["rgb"])))
        session.event("heal:picture")
        self.assertTrue(any(base64.b64decode(frame(session)["view"]["picture"]["rgb"])))

    def test_dashboard_marks_partial_and_old_scores(self):
        result = {
            "scores": {"rough": 1, "memory": 0.3},
            "lives": {"rough_drone": {"metrics": {"final": 1}}, "motor_flip": {"metrics": {"kept": .3}}},
        }
        old = summary(result)
        self.assertTrue(old["legacy_memory"])
        self.assertIn("rough_pilot", old["partial"]["rough"])
        result["lives"]["motor_flip"]["metrics"]["held"] = .9
        self.assertFalse(summary(result)["legacy_memory"])

    def test_results_index_and_detail_serialize_and_agree(self):
        app = make_app(Session())
        routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        index = routes["/api/results"]()
        self.assertEqual(index["problems"], {})
        json.dumps(index, allow_nan=False)
        self.assertIn("quad:course='mixed'", index["bodies"])
        self.assertIn("memory", index["glossary"]["scores"])
        self.assertIn("tracker", index["glossary"]["lives"])
        for name, row in index["results"].items():
            with self.subTest(name=name):
                raw = routes["/api/results/{name}"](name)
                self.assertEqual(row["scores"], raw.get("scores"))
                self.assertEqual(row["seeds"], raw.get("seeds"))
                self.assertEqual(row["lives"].keys(), raw["lives"].keys())
                self.assertTrue(all(np.isfinite(v) for v in (row["scores"] or {}).values()))
