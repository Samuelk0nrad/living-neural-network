import asyncio
import base64
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from lab.watch import server
from lab.watch.server import make_app, summary
from lab.watch.session import Session


def frame(session):
    cursors = {"fine": (-1, 0), "coarse": (-1, 0), "events": (-1, 0)}
    snapshot = session.snapshot(cursors)
    json.dumps(snapshot, allow_nan=False)
    return snapshot


class ViewerTests(unittest.TestCase):
    def test_playback_assets_and_recording_are_served_without_restarting_live_brain(self):
        session = Session("noise", "tracker")
        original = session.brain
        app = make_app(session)

        async def get(path):
            messages = []
            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                     "method": "GET", "path": path, "query_string": b"", "headers": [],
                     "scheme": "http", "http_version": "1.1", "server": ("test", 80)}

            async def receive():
                await asyncio.Event().wait()

            async def send(message):
                messages.append(message)

            await asyncio.wait_for(app(scope, receive, send), timeout=5)
            self.assertEqual(messages[0]["status"], 200, path)
            return dict(messages[0]["headers"]), b"".join(m.get("body", b"") for m in messages)

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "FLIGHTS", Path(tmp)):
            payload = gzip.compress(b'{"frames":[]}')
            key = hashlib.sha256(payload).hexdigest()
            Path(tmp, key + ".json.gz").write_bytes(payload)
            for name in ("replay.html", "replay.js", "replay.css", "flight-time.js", "run-comparison.js", "quad3d.js",
                         "quad3d.css", "vendor/three.bundle.min.js"):
                with self.subTest(asset=name):
                    headers, data = asyncio.run(get("/" + name))
                    self.assertTrue(data)
                    if name.endswith(".js"):
                        self.assertIn(b"javascript", headers[b"content-type"])
            headers, data = asyncio.run(get("/api/flights/" + key))
            self.assertEqual(headers[b"content-encoding"], b"gzip")
            self.assertEqual(json.loads(gzip.decompress(data)), {"frames": []})
            self.assertIs(session.brain, original)
            self.assertEqual(session.ticks, 0)

    def test_only_serves_flight_recordings_by_digest(self):
        routes = {route.path: route.endpoint for route in make_app(Session()).routes if hasattr(route, "endpoint")}
        get = routes["/api/flights/{key}"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "FLIGHTS", Path(tmp)):
            name = "9f" * 32
            path = Path(tmp, name + ".json.gz")
            path.write_bytes(b"fixture")
            replay = get(name)
            self.assertEqual(replay.path, path)
            self.assertEqual(replay.media_type, "application/json")
            self.assertEqual(replay.headers["Content-Encoding"], "gzip")
            for other in ("..", "../notes", "e" * 63, "0" * 64, "Z" * 64, name + ".json.gz"):
                with self.subTest(key=other), self.assertRaises(HTTPException) as error:
                    get(other)
                self.assertEqual(error.exception.status_code, 404)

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
                self.assertEqual(row["world_stamp"], raw.get("world_stamp"))
                self.assertEqual(row["seeds"], raw.get("seeds"))
                self.assertEqual(row["lives"].keys(), raw["lives"].keys())
                self.assertTrue(all(np.isfinite(v) for v in (row["scores"] or {}).values()))
