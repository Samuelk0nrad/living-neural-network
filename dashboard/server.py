"""Web server for the live dashboard: steps the simulation and streams it to
every connected browser over a websocket."""

import asyncio
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .simulation import PARAMS_BY_NAME, Simulation

STATIC = Path(__file__).parent / "static"
FRAME_INTERVAL = 1 / 30  # seconds between frames sent to the browser
STEP_BUDGET = 0.025  # most seconds spent stepping per frame
MIN_SPEED, MAX_SPEED = 0.5, 1000.0  # simulated ms per real second
DEFAULT_SPEED = 10.0
SINGLE_STEP_MS = 0.5  # simulated time the "step" button advances
WEIGHTS_INTERVAL = 1.0  # most often learned weights are sent (seconds)


class Hub:
    def __init__(self):
        self.sim = Simulation()
        # Stepping runs in a worker thread; everything touching the simulation
        # takes this lock so settings never change in the middle of a batch.
        self.lock = asyncio.Lock()
        self.clients: dict[WebSocket, int | None] = {}  # socket -> neuron it probes
        self.running = True
        self.speed = DEFAULT_SPEED
        self.diverged = False
        self.weights_sent = 0.0  # loop time of the last weights broadcast

    def state(self):
        return {
            "type": "state",
            "values": self.sim.values(),
            "running": self.running,
            "speed": self.speed,
            "diverged": self.diverged,
        }

    async def send(self, ws, data):
        try:
            if isinstance(data, bytes):
                await ws.send_bytes(data)
            else:
                await ws.send_json(data)
        except (WebSocketDisconnect, RuntimeError):
            self.clients.pop(ws, None)

    async def broadcast(self, data):
        for ws in list(self.clients):
            await self.send(ws, data)

    async def broadcast_weights(self):
        self.weights_sent = asyncio.get_running_loop().time()
        self.sim.weights_changed = False
        await self.broadcast(self.sim.pack_weights())

    async def step(self, n):
        """Advance n steps and send the result. n = 0 just resends the state."""
        probes = {p for p in self.clients.values() if p is not None}
        batch = await asyncio.to_thread(self.sim.advance, n, probes)
        if not np.isfinite(batch.v).all():
            self.running, self.diverged = False, True
            await self.broadcast(self.state())
            return
        for ws, probe in list(self.clients.items()):
            await self.send(ws, self.sim.pack_frame(batch, probe))

    async def run(self):
        loop = asyncio.get_running_loop()
        owed = 0.0  # steps we are behind the requested speed
        step_cost = 1e-4  # measured seconds per step
        last = loop.time()
        while True:
            await asyncio.sleep(max(0.0, last + FRAME_INTERVAL - loop.time()))
            now = loop.time()
            elapsed, last = now - last, now
            if not (self.running and self.clients):
                owed = 0.0
                continue
            async with self.lock:
                owed += self.speed * min(elapsed, 0.1) / self.sim.config.dt
                # If the machine cannot keep up, run slower instead of falling behind.
                n = min(int(owed), max(1, int(STEP_BUDGET / step_cost)))
                if n == 0:
                    continue
                owed = min(owed - n, 1.0)
                started = time.perf_counter()
                await self.step(n)
                step_cost += 0.2 * ((time.perf_counter() - started) / n - step_cost)
                if self.sim.weights_changed and now - self.weights_sent > WEIGHTS_INTERVAL:
                    await self.broadcast_weights()

    async def handle(self, ws, msg):
        kind = msg["type"]
        async with self.lock:
            if kind == "probe":
                neuron = msg["neuron"]
                self.clients[ws] = None if neuron is None else int(neuron)
                return
            if kind == "stimulate":
                self.sim.stimulate(
                    int(msg["neuron"]),
                    float(msg["amplitude"]),
                    float(msg["radius"]),
                    float(msg["duration"]),
                )
                return

            rewired = False
            if kind == "set" and msg["name"] in PARAMS_BY_NAME:
                rewired = await asyncio.to_thread(self.sim.set, msg["name"], msg["value"])
            elif kind == "speed":
                self.speed = min(max(float(msg["value"]), MIN_SPEED), MAX_SPEED)
            elif kind == "run":
                self.running = bool(msg["running"])
            elif kind == "step":
                self.running = False
                await self.step(max(1, round(SINGLE_STEP_MS / self.sim.config.dt)))
            elif kind == "restart":
                self.sim.restart()
                self.diverged = False
            elif kind == "defaults":
                rewired = await asyncio.to_thread(self.sim.defaults)
                self.speed = DEFAULT_SPEED
                self.diverged = False
            else:
                return

            if rewired:
                await self.broadcast(self.sim.pack_topology())
            # Rebuilding the network (any non-live setting) can change weights.
            rebuilt = kind == "set" and PARAMS_BY_NAME[msg["name"]].kind != "live"
            if rebuilt or kind in ("restart", "defaults"):
                await self.broadcast_weights()
            await self.broadcast(self.state())
            if rewired or kind in ("restart", "defaults"):
                await self.step(0)  # show the new state even while paused


hub = Hub()


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(hub.run())
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def revalidate(request, call_next):
    # Without this, browsers keep running cached scripts after an update.
    # "no-cache" still allows the cache, but asks the server first (cheap: an
    # unchanged file comes back as a tiny 304).
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.websocket("/ws")
async def socket(ws: WebSocket):
    await ws.accept()
    async with hub.lock:
        hello = {
            **hub.state(),
            "type": "hello",
            "params": hub.sim.schema(),
            "speed_range": [MIN_SPEED, MAX_SPEED],
            "default_speed": DEFAULT_SPEED,
        }
        await ws.send_json(hello)
        await ws.send_bytes(hub.sim.pack_topology())
        await ws.send_bytes(hub.sim.pack_weights())
        hub.clients[ws] = None
        await hub.step(0)
    try:
        while True:
            msg = await ws.receive_json()
            try:
                await hub.handle(ws, msg)
            except (KeyError, TypeError, ValueError):
                pass  # malformed message: ignore it, keep the connection
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.pop(ws, None)


app.mount("/", StaticFiles(directory=STATIC, html=True))
