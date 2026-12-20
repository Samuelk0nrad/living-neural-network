"""Restoring an existing life must not advance, resample or replace any device."""

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lab.tests.test_watch import frame
from lab.watch.__main__ import main
from lab.watch.archive import LifeFile
from lab.watch.server import make_app
from lab.watch.session import Session
from lab.watch.storage import LiveSession


def equal_signals(a, b):
    if (a is None) != (b is None) or (a or {}).keys() != (b or {}).keys():
        raise AssertionError("Mismatched signal sets")
    for name in a or {}:
        np.testing.assert_array_equal(a[name], b[name])


@unittest.skipUnless(os.name == "posix", "Local life files require POSIX locks")
class SavedLifeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_save_button_uses_the_same_session_as_the_real_socket(self):
        async def interact(session):
            app = make_app(session)
            inbound, frames = asyncio.Queue(), asyncio.Queue()

            async def send(message):
                if message["type"] == "websocket.send":
                    frames.put_nowait(json.loads(message["text"]))

            scope = {"type": "websocket", "path": "/ws", "headers": [], "scheme": "ws",
                     "query_string": b"", "root_path": "", "http_version": "1.1"}
            async with app.router.lifespan_context(app):
                inbound.put_nowait({"type": "websocket.connect"})
                task = asyncio.create_task(app(scope, inbound.get, send))
                try:
                    async with asyncio.timeout(10):
                        self.assertEqual((await frames.get())["type"], "hello")
                        for cmd in ({"type": "step", "ticks": 5}, {"type": "save"}):
                            inbound.put_nowait({"type": "websocket.receive", "text": json.dumps(cmd)})
                        while True:
                            message = await frames.get()
                            if message["type"] == "frame" and message["saved"]["tick"] is not None:
                                self.assertEqual(message["saved"]["tick"], 5)
                                self.assertEqual(message["saved"]["label"], "bird")
                                break
                finally:
                    inbound.put_nowait({"type": "websocket.disconnect", "code": 1000})
                    await task

        with LifeFile("bird", self.root) as file:
            s = LiveSession("stack", "tracker", 4, archive=file)
            s.running = False
            asyncio.run(interact(s))
            self.assertFalse(s.thread.is_alive())
        with LifeFile("bird", self.root) as file:
            saved = LiveSession(archive=file)
            self.assertEqual((saved.spec, saved.ticks, saved.running), ("stack", 5, False))

    def test_exact_return_to_previous_body_with_same_wiring_shadows_and_randomness(self):
        with LifeFile("bird", self.root) as file:
            s = Session("stack", "tracker:y_motor=False", 3, archive=file)
            s.advance(20)
            s.event("plug:y_motor")
            s.event("flip:thrust_x")
            s.advance(20)
            s.enter("quad:course='mixed'")
            s.advance(12)
            s.event("gust")
            s.command({"type": "speed", "value": 4})
            s.command({"type": "run", "running": False})
            s.command({"type": "save"})
            self.assertEqual(frame(s)["saved"], dict(label="bird", active=True, tick=52, error=""))
        with LifeFile("bird", self.root) as slot:
            copy = Session(archive=slot)
            self.assertIs(copy.body, copy.bodies[copy.body.key])
            self.assertEqual(copy.speed, 4)
            self.assertFalse(copy.running)
            self.assertEqual(copy.ticks, s.ticks)
            self.assertEqual(copy.events, s.events)
            self.assertEqual(frame(s)["view"], frame(copy)["view"])
            for i in range(25):
                if i == 15:
                    for life in (s, copy):
                        life.enter("tracker:y_motor=False")
                        life.event("flip:thrust_x")
                s.tick()
                copy.tick()
                equal_signals(s.commands, copy.commands)
                equal_signals(s.brain.prediction, copy.brain.prediction)
                equal_signals(s.body.senses, copy.body.senses)
                np.testing.assert_array_equal(s.body.sums, copy.body.sums)
                self.assertEqual(s.valence, copy.valence)
            self.assertEqual(frame(s)["fine"], frame(copy)["fine"])

    def test_auto_save_while_paused_and_final_save_after_join(self):
        with LifeFile("pet", self.root) as slot:
            s = Session(archive=slot)
            s.advance(10)
            s.running = False
            s.next_save = 0
            with patch.object(s, "save", wraps=s.save) as save:
                with patch("lab.watch.session.time.sleep", side_effect=lambda _: setattr(s, "stopping", True)):
                    s.run()
                save.assert_called_once()
            self.assertEqual(slot.restore()["ticks"], 10)
            s.stopping = False
            s.start_thread()
            s.command({"type": "step", "ticks": 3})
            s.stop()
            self.assertFalse(s.thread.is_alive())
            self.assertEqual(slot.restore()["ticks"], 13)
            self.assertFalse(slot.restore()["running"])

    def test_new_brain_and_invalid_start_cannot_destroy_saved_life(self):
        with LifeFile("pet", self.root) as slot:
            s = Session(archive=slot)
            s.advance(4)
            with self.assertRaises(TypeError):
                s.start("tumble", 0, "tracker:unknown_setting=True")
            self.assertEqual(s.ticks, 4)
            self.assertIs(s.archive, slot)
            s.command({"type": "fresh", "spec": "tumble", "seed": 2})
            self.assertFalse(frame(s)["saved"]["active"])
            self.assertIsNone(s.archive)
            s.advance(6)
            s.stop()
            old = Session(archive=slot)
            self.assertEqual((old.spec, old.seed, old.ticks), ("noise", 0, 4))

    def test_failure_does_not_replace_previous_save_or_drop_active_life(self):
        with LifeFile("pet", self.root) as slot:
            s = Session(archive=slot)
            s.advance(4)
            s.save()
            retained = slot.path.read_bytes()
            s.advance(2)
            with patch("lab.watch.archive.pickle.dump", side_effect=OSError("disk full")), patch("builtins.print"):
                s.save()
                self.assertIn("disk full", s.saved["error"])
                with self.assertRaises(ValueError):
                    s.start("noise", 1, "tracker")
            self.assertIs(s.archive, slot)
            self.assertEqual(s.ticks, 6)
            self.assertEqual(slot.path.read_bytes(), retained)
            self.assertEqual(len(list(self.root.iterdir())), 2)
            s.save()
            self.assertEqual(s.saved["error"], "")
            self.assertEqual(s.saved["tick"], 6)

    def test_reject_damaged_data_other_keys_and_changed_sources_before_deserializing(self):
        with LifeFile("one", self.root) as slot:
            Session(archive=slot).save()
            data = slot.path.read_bytes()
            with patch("lab.watch.archive.pickle.loads") as load:
                with LifeFile("two", self.root) as other:
                    other.path.write_bytes(data)
                    with self.assertRaises(ValueError):
                        other.restore()
                for bad in (b"", data[1:], data[:-1] + bytes([data[-1] ^ 1])):
                    slot.path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        slot.restore()
                slot.code["lab/api.py"] = "changed"
                slot.save({})
                with self.assertRaisesRegex(ValueError, "lab/api.py changed"):
                    slot.restore()
                load.assert_not_called()

    def test_only_one_writer_in_a_private_directory(self):
        for bad in ("..", "../outside", "sep/slot", "", "a" * 49):
            with self.assertRaises(ValueError):
                LifeFile(bad, self.root)
        with LifeFile("pet", self.root):
            with self.assertRaisesRegex(ValueError, "already using"):
                with LifeFile("pet", self.root):
                    pass
        self.root.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "private"):
            with LifeFile("open", self.root):
                pass

    def test_cli_uses_existing_slot_without_starting_a_fresh_brain(self):
        sessions = []

        def fake_server(session):
            sessions.append((session.spec, session.body.key, session.seed, session.ticks))
            session.advance(3)
            session.stop()

        args = ["lab.watch", "--no-browser", "--keep", "pilot"]
        with (patch.dict(os.environ, XDG_STATE_HOME=str(self.root)), patch("builtins.print"),
              patch("lab.watch.server.make_app", side_effect=fake_server),
              patch("lab.watch.__main__.uvicorn.run")):
            with patch("sys.argv", [*args, "tumble", "--world", "quad", "--seed", "12"]):
                main()
            with patch("sys.argv", args):
                main()
        self.assertEqual(sessions, [("tumble", "quad", 12, 0), ("tumble", "quad", 12, 3)])
