"""The classic session streams at 30 Hz. Private 3D experiments advance on demand."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from ..progress import current
from ..suite import partial_scores
from .session import BODIES, SPEEDS, Session, parse_body

STATIC = Path(__file__).parent / "static"
VENDOR = Path(__file__).parents[2] / "dashboard" / "static" / "vendor"  # three.js, shared with the dashboard
FRAME_INTERVAL = 1 / 30  # seconds between frames sent to the browser

# ---------- results dashboard (static/results.html) ----------

LAB = Path(__file__).resolve().parent.parent
RESEARCH = LAB.parent / "research"
RESULTS = RESEARCH / "results"
FLIGHTS = RESEARCH / "flights"


def glossary() -> dict:
    """Plain-word descriptions of the scores and lives, read from lab/README.md."""
    try:
        text = (LAB / "README.md").read_text()
    except OSError:
        return {"scores": {}, "lives": {}}
    scores = {m[1]: m[2].strip() for m in re.finditer(r"^- \*\*(\w+)\*\*: (.+)$", text, re.MULTILINE)}
    lives = {}
    section = re.search(r"^## The lives.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    for row in re.findall(r"^\|(.+)\|$", section[0] if section else "", re.MULTILINE):
        cells = [c.strip() for c in row.split("|")]
        names = re.findall(r"`(\w+)`", cells[0])
        if len(cells) >= 3 and names:
            for name in names:
                lives[name] = {"happens": cells[1], "shows": cells[2]}
    return {"scores": scores, "lives": lives}


def summary(data: dict) -> dict:
    """The part of a result file the overview needs."""
    lives = {}
    legacy = False
    for name, life in data.get("lives", {}).items():
        curve = [v for v in life.get("curve") or [] if v is not None]
        metrics = life.get("metrics") or {}
        if any(k.endswith("kept") and k[:-4] + "held" not in metrics for k in metrics):
            legacy = True
        lives[name] = {
            "mean": sum(curve) / len(curve) if curve else None,
            "ms_per_tick": life.get("ms_per_tick"),
            "faults": life.get("faults", 0),
            "crashed": not life.get("metrics") and bool(life.get("errors")),
        }
        if life.get("replay_per_seed"):
            lives[name]["replay_per_seed"] = life["replay_per_seed"]
            lives[name]["flight_per_seed"] = life.get("flight_per_seed", [])
    keys = ("brain", "seeds", "scale", "scores", "crashed", "world_stamp")
    return {
        **{k: data.get(k) for k in keys},
        "lives": lives,
        "partial": partial_scores(lives, data.get("scores") or {}),
        "legacy_memory": legacy,
    }


def result_path(name: str) -> Path:
    if not re.fullmatch(r"[\w.\-]+", name):
        raise HTTPException(404, "no such result")
    return RESULTS / f"{name}.json"


def results_routes(app: FastAPI, session: Session):
    @app.get("/api/runs")
    def in_progress():
        return current()

    @app.get("/api/results")
    def results_index():
        try:
            tree = json.loads((RESEARCH / "tree.json").read_text())
        except (OSError, ValueError) as error:
            tree = {"branches": [], "problem": f"research/tree.json: {error}"}
        results, problems = {}, {}
        for path in sorted(RESULTS.glob("*.json")):
            try:
                results[path.stem] = {**summary(json.loads(path.read_text())), "mtime": path.stat().st_mtime}
            except (OSError, ValueError) as error:
                problems[path.stem] = str(error)
        try:
            from ..suite import PROPERTIES

            order = list(PROPERTIES)
        except ImportError:
            order = []
        return {
            "tree": tree,
            "results": results,
            "problems": problems,
            "glossary": glossary(),
            "properties": order,
            "bodies": BODIES,
        }

    @app.get("/api/results/{name}")
    def result_file(name: str):
        path = result_path(name)
        if not path.is_file():
            raise HTTPException(404, "no such result")
        return json.loads(path.read_text())

    @app.get("/api/flights/{key}")
    def replay_file(key: str):
        if not re.fullmatch(r"[a-f0-9]{64}", key):
            raise HTTPException(404, "no such recording")
        path = FLIGHTS / f"{key}.json.gz"
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "no such recording")
        return FileResponse(path, media_type="application/json", headers={"Content-Encoding": "gzip"})

    @app.get("/api/notes/{path:path}")
    def notes(path: str):
        file = (RESEARCH / path).resolve()
        if file.suffix != ".md" or not file.is_relative_to(RESEARCH.resolve()) or not file.is_file():
            raise HTTPException(404, "no such notes file")
        return PlainTextResponse(file.read_text(), media_type="text/markdown; charset=utf-8")

    @app.post("/api/watch")
    async def watch(request: Request):
        """Start the live session over with this brain in this body, like the page's "Fresh brain"."""
        msg = await request.json()
        spec, world = str(msg.get("spec") or "").strip(), str(msg.get("world") or "tracker")
        try:
            seed = int(msg.get("seed", 0))
            parse_body(world)
            if not spec:
                raise ValueError("no brain spec")
        except (ValueError, SyntaxError) as error:
            raise HTTPException(400, str(error)) from error

        def restart():
            with session.lock:
                session.start(spec, seed, world)
                session.running = True
                session.reset_clock()
            return session.error

        try:
            error = await asyncio.to_thread(restart)
        except (ValueError, SyntaxError, TypeError) as problem:
            raise HTTPException(400, str(problem)) from problem
        if error:
            raise HTTPException(400, error.strip().splitlines()[-1])
        return {"ok": True, "error": ""}


def make_app(session: Session) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        session.start_thread()
        try:
            yield
        finally:
            await asyncio.to_thread(session.stop)

    app = FastAPI(lifespan=lifespan)

    @app.middleware("http")
    async def revalidate(request, call_next):
        # Without this, browsers keep running cached scripts after an update.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"type": "hello", "speeds": list(SPEEDS), "bodies": BODIES})
        cursors = {"fine": (-1, 0), "coarse": (-1, 0), "events": (-1, 0)}

        async def frames():
            loop = asyncio.get_running_loop()
            while True:
                started = loop.time()
                frame = await asyncio.to_thread(session.snapshot, cursors)
                await ws.send_json(frame)
                await asyncio.sleep(max(0.0, started + FRAME_INTERVAL - loop.time()))

        sender = asyncio.create_task(frames())
        try:
            while True:
                msg = await ws.receive_json()
                try:
                    await asyncio.to_thread(session.command, msg)
                except Exception as error:  # noqa: BLE001 - custom controller failures must leave the viewer usable
                    await ws.send_json({"type": "notice", "text": f"ignored {msg.get('type')}: {error}"})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await sender

    @app.websocket("/ws/experiment")
    async def experiment(ws: WebSocket):
        """One private experiment per tab. Paused and hidden tabs request no decisions."""
        from .experiment import Experiment, menu

        await ws.accept()
        run = None
        try:
            await ws.send_json(menu())
            while True:
                try:
                    msg = await ws.receive_json()
                    if not isinstance(msg, dict):
                        raise TypeError("Expected a viewer command.")
                    command = msg.get("type")
                    if command == "start":
                        options = {
                            k: msg[k]
                            for k in ("body", "model", "reference", "seed", "method", "delay", "onset")
                            if k in msg
                        }
                        run = await asyncio.to_thread(Experiment, **options)
                        response = run.start()
                    elif command == "step" and run is not None:
                        response = await asyncio.to_thread(run.step, msg.get("reverse", False))
                    elif command == "inspect" and run is not None:
                        try:
                            response = await asyncio.to_thread(run.inspect, msg.get("number"))
                        except ValueError as exc:
                            response = {"type": "inspection", "error": str(exc)}
                    else:
                        raise ValueError("Start a trial before requesting a decision.")
                    await ws.send_text(json.dumps(response, allow_nan=False, separators=(",", ":")))
                except (ValueError, TypeError, ArithmeticError, OSError) as exc:
                    # A numerical failure may have happened halfway through a pair.
                    # Never silently continue two simulations at different times.
                    run = None
                    await ws.send_json({"type": "error", "text": str(exc)})
        except WebSocketDisconnect:
            pass

    results_routes(app, session)
    app.mount("/vendor", StaticFiles(directory=VENDOR))
    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
