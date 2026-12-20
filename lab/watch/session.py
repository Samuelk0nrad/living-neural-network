"""One brain living in one body at a time, stepped in a background thread.

The session follows `lab.life.live` closely: the same `Wiring` between body and brain,
the same port synchronisation after an event or a change of body, and the same
handling of a brain that crashes (it stops being stepped and the body goes limp).
What it adds is everything a person watching needs: pause and speed, moving the brain
to another body, faults and world events at any moment, the expert at the controls,
and a running performance figure measured against shadow copies of the world.
"""

from __future__ import annotations

import base64
import threading
import time
import traceback
from ast import literal_eval
from collections import deque

import numpy as np

from ..brains import load
from ..camera import check_camera
from ..life import Wanderer, Wiring
from ..worlds import DT, WORLDS
from ..worlds import cartpole as cartpole_module
from ..worlds import forager as forager_module
from ..worlds.quad import F_MAX as F_MAX_QUAD

RATE = round(1 / DT)  # ticks per simulated second
WINDOW = 30 * RATE  # the performance figure covers the last 30 simulated seconds
SPEEDS = (1, 4, 16, 0)  # multiples of real time; 0 = as fast as possible
CHUNK_SECONDS = 0.015  # longest the stepping thread holds the lock at a time
FINE_EVERY, FINE_KEEP = 5, 10 * 60 * RATE // 5  # 0.1 s points for the last 10 minutes
COARSE_EVERY, COARSE_KEEP = RATE, 2000  # 1 s points for the whole life, thinned when full
SMOOTH_SECONDS = 1.0

# Bodies offered in the page. Options are constructor arguments of the world.
BODIES = {
    "tracker": "tracker",
    "tracker:y_motor=False": "tracker · one thruster",
    "tracker:blink=True": "tracker · blinking target",
    "tracker:camera=False,retina=True": "tracker · 9×9 picture",
    "tracker:camera=False,ears=True": "tracker · microphones",
    "tracker:camera=False,sonar=True": "tracker · sonar only",
    "tracker:sonar=True": "tracker · camera and sonar",
    "cartpole": "cartpole",
    "drone": "drone",
    "drone:raw=True": "drone · raw rotors",
    "forager": "forager",
    "arm": "arm",
    "quad": "quad · 3D drone",
    "quad:course='open'": "quad · open room",
    "quad:course='mixed'": "quad · obstacle course",
    "quad:course='pillars'": "quad · pillars",
    "scene": "scene · the tracker with a camera picture",
    "scene:twin=True": "scene · camera picture, with a twin of the target",
    "rough:body='drone'": "drone · noisy, late senses",
    "rough:body='arm'": "arm · noisy, late senses",
    "rough:body='cartpole'": "cartpole · noisy, late senses",
    "rough:body='quad',course='open',noise=0.01,delay=1,lag=0.0,toss=1.0": "quad · noisy senses",
}


def parse_body(spec: str) -> tuple[str, dict]:
    """`world` or `world:key=value,key=value`, like brain specs."""
    name, _, options = spec.partition(":")
    if name not in WORLDS:
        raise ValueError(f"unknown world {name!r}; choose from {', '.join(WORLDS)}")
    kwargs = {}
    for item in filter(None, options.split(",")):
        key, _, value = item.partition("=")
        kwargs[key] = literal_eval(value)
    return name, kwargs


def last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else text


def rounded(values, digits=3):
    return [round(float(v), digits) for v in np.ravel(values)]


class History:
    """Chart points with sequence numbers, so each browser only gets what it has not seen."""

    def __init__(self, keep: int, thin: bool):
        self.keep, self.thin = keep, thin
        self.points: list[list] = []
        self.base = 0  # sequence number of points[0]
        self.epoch = 0  # changes when old points are rewritten (thinned or cleared)

    def add(self, point):
        self.points.append(point)
        if len(self.points) > self.keep:
            if self.thin:
                self.points = self.points[::2]
                self.epoch += 1
            else:
                drop = self.keep // 10
                del self.points[:drop]
                self.base += drop

    def clear(self):
        self.points, self.base = [], 0
        self.epoch += 1

    def since(self, cursor):
        """Points after `cursor` (epoch, seq); a full copy if the epoch changed."""
        epoch, seq = cursor
        reset = epoch != self.epoch
        start = 0 if reset else max(seq - self.base, 0)
        return self.points[start:], (self.epoch, self.base + len(self.points)), reset


class Body:
    """A world the brain lives or has lived in, its wiring, and three shadow copies.

    The shadows are the same world with the same seed, driven by the expert, by zero
    commands and by smooth random commands. They get the same world events (not the
    cable faults, which only concern the brain), and their valence gives the floor and
    the ceiling of the performance figure, as in the bench.
    """

    def __init__(self, key: str, seed: int, index: int):
        self.key = key
        self.world_name, options = parse_body(key)
        world_seed = seed * 1000 + index
        make = WORLDS[self.world_name]
        self.world = make(seed=world_seed, **options)
        # A fresh body must match the benchmark for this seed, whichever
        # display name or option spelling the viewer used to select it.
        self.wiring = Wiring(seed, f"#{index}")
        self.shadows = {policy: make(seed=world_seed, **options) for policy in ("expert", "still", "random")}
        self.wanderer = Wanderer(seed)
        # Session.sync takes the first reading. Some sensors draw fresh noise
        # on every call, so sampling here too would skip the first audio frame.
        self.senses: dict[str, np.ndarray] = {}
        self.flips: dict[str, bool] = {}
        self.swaps: dict[str, bool] = {}
        self.window = np.zeros((WINDOW, 4))  # valence of brain, expert, still, random
        self.sums = np.zeros(4)
        self.filled = 0
        self.cursor = 0

    def actuators(self, world=None):
        return [port for port in (world or self.world).ports() if port.kind == "actuator"]

    def step_shadows(self) -> np.ndarray:
        out = np.zeros(3)
        expert, still, random = self.shadows["expert"], self.shadows["still"], self.shadows["random"]
        out[0] = expert.step(expert.expert())
        out[1] = still.step({p.name: np.zeros(p.size) for p in self.actuators(still)})
        out[2] = random.step(self.wanderer.act(self.actuators(random)))
        return out

    def record(self, valences: np.ndarray):
        self.sums += valences - self.window[self.cursor]
        self.window[self.cursor] = valences
        self.cursor = (self.cursor + 1) % WINDOW
        self.filled = min(self.filled + 1, WINDOW)

    def performance(self):
        """(brain - floor) / (expert - floor) over the window; None while it means nothing."""
        if self.filled < 2 * RATE:
            return None
        brain, expert, still, random = self.sums / self.filled
        floor = max(still, random)
        if expert - floor < 0.05:
            return None
        return (brain - floor) / (expert - floor)


def shape(world) -> str:
    """The body the page draws: a `rough` world looks like the body behind its noisy nerves."""
    return world.body.name if world.name == "rough" else world.name


def world_events(world) -> list[dict]:
    """The world's own events that make sense right now (the viewer may know the worlds)."""
    events = []
    name = shape(world)
    if name == "tracker":
        for device, plugged in world.has.items():
            if device == "y_motor" and not world.split:
                continue  # with one two-axis thruster port there is nothing to unplug
            verb = "unplug" if plugged else "plug"
            events.append({"name": f"{verb}:{device}", "label": f"{verb} {device}"})
    elif name == "forager":
        rule = "red is food" if world.green_is_food else "green is food"
        events.append({"name": "swap_rule", "label": f"swap rule ({rule})"})
        if not world.has_nose:
            events.append({"name": "plug:nose", "label": "plug nose"})
    elif name == "arm" and world.lengths[1] < 0.7:
        events.append({"name": "grow", "label": "grow forearm"})
    elif name == "quad":
        for course in ("open", "pillars", "mixed"):
            events.append({"name": f"course:{course}", "label": f"course: {course}", "on": world.course == course})
        events.append({"name": "gust", "label": "gust of wind"})
        weak = bool((world.health < 1).any())
        events.append({"name": "weak_rotor", "label": "heal rotor" if weak else "weak rotor", "on": weak})
        events.append({"name": "new_target", "label": "new target"})
    return events


class Session:
    # Only simulation state belongs to a life. Clocks, locks, rate samples,
    # serving threads and the private slot itself belong to this process.
    SAVED = ("running", "speed", "expert", "spec", "seed", "bodies", "body", "attached",
             "error", "brain", "ticks", "valence", "commands", "actions", "smooth",
             "fine", "coarse", "coarse_every", "events", "events_epoch")

    def __init__(self, spec: str = "noise", world: str = "tracker", seed: int = 0, *, archive=None):
        self.lock = threading.RLock()
        self.running = True
        self.speed = 1
        self.expert = False
        self.done = 0  # ticks stepped since the speed clock was last reset
        self.clock = time.perf_counter()
        self.rate_log: deque = deque()  # (wall time, total ticks) for ticks per second
        self.thread: threading.Thread | None = None
        self.stopping = False
        self.archive = None
        self.saved = None
        state = archive.restore() if archive is not None else None
        if state is None:
            self.start(spec, seed, world)
        else:
            if set(state) != set(self.SAVED) or state["body"] is not state["bodies"].get(state["body"].key):
                raise ValueError("Incomplete saved life. The original slot has been left alone.")
            vars(self).update(state)
            self.stats, self.stats_at = {}, 0.
            self.reset_clock()
        if archive is not None:
            self.archive = archive
            self.saved = dict(label=archive.label, active=True, tick=self.ticks if state else None, error="")
            self.next_save = time.monotonic() + 60

    def save(self):
        """Publish only complete, healthy lives between ticks, including while paused."""
        with self.lock:
            if self.archive is None:
                return
            self.next_save = time.monotonic() + 60
            try:
                if self.error:
                    raise ValueError("The brain stopped. Keeping the last successful save.")
                self.archive.save({name: getattr(self, name) for name in self.SAVED})
            except Exception as error:
                self.saved["error"] = str(error) or type(error).__name__
                print(f"Could not save {self.archive.label!r}: {error}", flush=True)
                return
            self.saved.update(tick=self.ticks, error="")

    # ---------- life ----------

    def start(self, spec: str, seed: int, world: str):
        """A new life: new brain, new bodies, empty charts."""
        name, _ = parse_body(world)
        try:
            brain = load(spec)(int(seed))
        except Exception as error:
            raise ValueError(f"Cannot create {spec!r}: {error}") from error
        if name == "scene":
            check_camera(brain)
        # Validate even the world's constructor options before replacing a live brain.
        first = Body(world, int(seed), 0)
        if self.archive is not None:
            # "Fresh brain" and the results page create a separate, temporary
            # life. Neither should overwrite the saved learner on shutdown.
            if not self.error:
                self.save()
                if self.saved["error"]:
                    raise ValueError("Could not save the current life. It is still active.")
            self.saved["active"] = False
            self.archive = None
        self.spec, self.seed = spec, int(seed)
        self.bodies: dict[str, Body] = {world: first}
        self.body: Body | None = None
        self.attached: dict = {}
        self.error = ""
        self.brain = brain
        self.ticks = 0
        self.valence = 0.0
        self.commands: dict[str, np.ndarray] = {}
        self.actions: dict[str, np.ndarray] = {}
        self.smooth = np.zeros(4)  # brain, expert, still, random
        self.fine = getattr(self, "fine", History(FINE_KEEP, thin=False))
        self.coarse = getattr(self, "coarse", History(COARSE_KEEP, thin=True))
        self.fine.clear()
        self.coarse.clear()
        self.coarse_every = COARSE_EVERY
        self.events: list[dict] = []
        self.events_epoch = getattr(self, "events_epoch", -1) + 1
        self.rate_log.clear()
        self.stats: dict = {}
        self.stats_at = 0.0
        self.enter(world)
        self.mark(f"new brain {spec} · seed {self.seed}")

    def fail(self, text: str):
        self.error = text
        print(f"brain error:\n{text}", flush=True)

    def sync(self):
        """Tell the brain which ports exist now, exactly as `live` does."""
        body = self.body
        wanted = {}
        for port in body.world.ports():
            outside = body.wiring.outside(port)
            wanted[outside.name] = outside
        if self.brain is not None and not self.error:
            try:
                for alias in [a for a in self.attached if a not in wanted]:
                    self.brain.detach(alias)
                for alias, port in wanted.items():
                    if alias not in self.attached:
                        self.brain.attach(port)
            except Exception:
                self.fail(traceback.format_exc())
        self.attached = wanted
        body.senses = body.world.sense()

    def enter(self, key: str):
        if parse_body(key)[0] == "scene":
            check_camera(self.brain)
        if key not in self.bodies:
            self.bodies[key] = Body(key, self.seed, len(self.bodies))
        self.body = self.bodies[key]
        self.valence = 0.0
        self.commands, self.actions = {}, {}
        self.sync()

    def mark(self, label: str, kind: str = "info"):
        self.events.append({"t": round(self.ticks * DT, 2), "label": label, "kind": kind})

    # ---------- stepping ----------

    def tick(self):
        body = self.body
        world = body.world
        actuators = body.actuators()
        commands = {}
        if self.brain is not None and not self.error:
            try:
                commands = self.brain.step(body.wiring.to_brain(body.senses), self.valence, DT)
            except Exception:
                self.fail(traceback.format_exc())
                commands = {}
        self.commands = commands if isinstance(commands, dict) else {}
        actions = body.wiring.to_body(self.commands, actuators)
        if self.expert:
            actions = world.expert()
        self.actions = actions
        self.valence = float(world.step(actions))
        body.senses = world.sense()

        shadows = body.step_shadows()
        valences = np.array([self.valence, *shadows])
        body.record(valences)
        self.smooth += (valences - self.smooth) * DT / SMOOTH_SECONDS
        self.ticks += 1

        if self.ticks % FINE_EVERY == 0:
            perf = body.performance()
            point = [round(self.ticks * DT, 2), *self.smoothed(), None if perf is None else round(perf, 3)]
            self.fine.add(point)
            if self.ticks % self.coarse_every == 0:
                before = self.coarse.epoch
                self.coarse.add(point)
                if self.coarse.epoch != before:
                    self.coarse_every *= 2

    def smoothed(self):
        """Smoothed valence of the body, the expert, and the floor (better of still and random)."""
        brain, expert, still, random = self.smooth
        return rounded([brain, expert, max(still, random)])

    def advance(self, n: int):
        with self.lock:
            for _ in range(n):
                self.tick()

    def run(self):
        """The stepping loop; runs in its own thread for the life of the server."""
        while not self.stopping:
            if self.archive is not None and time.monotonic() >= self.next_save:
                self.save()
            if not self.running:
                self.reset_clock()
                time.sleep(0.02)
                continue
            now = time.perf_counter()
            if self.speed == 0:
                due = 1 << 30
            else:
                rate = RATE * self.speed
                due = int((now - self.clock) * rate) - self.done
                if due > rate / 4:  # the brain is too slow for this speed: run slower, don't catch up
                    self.reset_clock()
                    due = 1
                if due <= 0:
                    time.sleep(min(0.004, 1 / rate))
                    continue
            with self.lock:
                started = time.perf_counter()
                stepped = 0
                while stepped < due and time.perf_counter() - started < CHUNK_SECONDS and self.running:
                    self.tick()
                    stepped += 1
                self.done += stepped
            self.rate_log.append((time.perf_counter(), self.ticks))
            time.sleep(0.0005)  # let the server take the lock

    def reset_clock(self):
        self.clock, self.done = time.perf_counter(), 0

    def start_thread(self):
        self.thread = threading.Thread(target=self.run, name="lab-watch", daemon=True)
        self.thread.start()

    def stop(self):
        self.stopping = True
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join()
        if self.archive is not None:
            self.save()

    # ---------- what the page can ask for ----------

    def command(self, msg: dict):
        kind = msg.get("type")
        with self.lock:
            if kind == "save":
                self.save()
            elif kind == "run":
                self.running = bool(msg["running"])
                self.reset_clock()
            elif kind == "speed":
                value = int(msg["value"])
                if value in SPEEDS:
                    self.speed = value
                    self.reset_clock()
            elif kind == "step":
                self.running = False
                for _ in range(max(1, min(int(msg.get("ticks", 1)), 500))):
                    self.tick()
            elif kind == "expert":
                self.expert = bool(msg["on"])
                self.mark("expert drives" if self.expert else "brain drives", "driver")
            elif kind == "body":
                key = str(msg["key"])
                if key != self.body.key:
                    parse_body(key)
                    self.enter(key)
                    self.mark(f"→ {BODIES.get(key, key)}", "body")
            elif kind == "event":
                self.event(str(msg["name"]))
            elif kind == "fresh":
                spec = str(msg.get("spec") or self.spec).strip()
                seed = int(msg.get("seed", self.seed))
                self.start(spec, seed, self.body.key)

    def event(self, name: str):
        body = self.body
        kind, _, port = name.partition(":")
        if kind in ("flip", "swap", "fail", "heal") and port in {p.name for p in body.world.ports()}:
            body.wiring.event(name)
            if kind == "flip":
                body.flips[port] = not body.flips.get(port, False)
                label = f"{'flip' if body.flips[port] else 'unflip'} {port}"
            elif kind == "swap":
                body.swaps[port] = not body.swaps.get(port, False)
                label = f"{'swap' if body.swaps[port] else 'unswap'} {port}"
            else:
                label = f"{kind} {port}"
            self.mark(label, "fault")
        elif name in {e["name"] for e in world_events(body.world)}:
            body.world.event(name)
            for shadow in body.shadows.values():
                shadow.event(name)
            self.mark(name.replace(":", " "), "world")
        else:
            return
        self.sync()

    def actions_menu(self) -> list[dict]:
        body = self.body
        menu = []
        for port in body.world.ports():
            if port.kind == "actuator":
                flipped = body.flips.get(port.name, False)
                menu.append({"name": f"flip:{port.name}", "label": f"{'unflip' if flipped else 'flip'} {port.name}",
                             "group": "cable", "on": flipped})
                if port.size >= 2:
                    swapped = body.swaps.get(port.name, False)
                    menu.append({"name": f"swap:{port.name}", "label": f"{'unswap' if swapped else 'swap'} {port.name}",
                                 "group": "cable", "on": swapped})
            else:
                failed = port.name in body.wiring.failed
                verb = "heal" if failed else "fail"
                menu.append({"name": f"{verb}:{port.name}", "label": f"{verb} {port.name}", "group": "cable",
                             "on": failed})
        for event in world_events(body.world):
            menu.append({**event, "group": "world"})
        return menu

    # ---------- what the page gets ----------

    def snapshot(self, cursors: dict) -> dict:
        with self.lock:
            body = self.body
            now = time.perf_counter()
            while len(self.rate_log) > 2 and now - self.rate_log[0][0] > 1.0:
                self.rate_log.popleft()
            tps = 0.0
            if self.running and len(self.rate_log) >= 2:
                (t0, n0), (t1, n1) = self.rate_log[0], self.rate_log[-1]
                tps = (n1 - n0) / max(t1 - t0, 1e-6)
            if self.brain is not None and not self.error and now - self.stats_at > 0.5:
                self.stats_at = now
                try:
                    self.stats = {str(k): round(float(v), 4) for k, v in (self.brain.stats() or {}).items()}
                except Exception:
                    self.fail(traceback.format_exc())

            fine, cursors["fine"], fine_reset = self.fine.since(cursors["fine"])
            coarse, cursors["coarse"], coarse_reset = self.coarse.since(cursors["coarse"])
            epoch, seen = cursors["events"]
            events_reset = epoch != self.events_epoch
            events = self.events if events_reset else self.events[seen:]
            cursors["events"] = (self.events_epoch, len(self.events))

            perf = body.performance()
            return {
                "type": "frame",
                "t": round(self.ticks * DT, 2),
                "ticks": self.ticks,
                "tps": round(tps, 1),
                "running": self.running,
                "saved": self.saved.copy() if self.saved is not None else None,
                "speed": self.speed,
                "expert": self.expert,
                "brain": {
                    "spec": self.spec,
                    "seed": self.seed,
                    "error": last_line(self.error) if self.error else "",
                    "stats": self.stats,
                },
                "body": {"key": body.key, "world": body.world_name, "label": BODIES.get(body.key, body.key)},
                "bodies": [{"key": k, "label": v, "visited": k in self.bodies} for k, v in self.bodies_offered()],
                "view": self.view(),
                "wires": self.wires(),
                "valence": round(self.valence, 3),
                "smooth": self.smoothed(),
                "perf": None if perf is None else round(perf, 3),
                "window": round(body.filled * DT, 1),
                "menu": self.actions_menu(),
                "fine": fine,
                "fine_reset": fine_reset,
                "coarse": coarse,
                "coarse_reset": coarse_reset,
                "events": events,
                "events_reset": events_reset,
            }

    def bodies_offered(self):
        offered = dict(BODIES)
        for key in self.bodies:
            offered.setdefault(key, key)
        return offered.items()

    def wires(self) -> dict:
        """What the brain receives and sends, port by port, in the brain's own coordinates."""
        body = self.body
        seen = body.wiring.to_brain(body.senses)
        prediction = getattr(self.brain, "prediction", None) if self.brain is not None else None
        sensors, motors = [], []
        for port in body.world.ports():
            alias, order, sign = body.wiring.plugs[port.name]
            item = {"alias": alias, "name": port.name, "size": port.size, "modality": port.modality}
            if port.kind == "sensor":
                values = seen[alias]
                # The full colour frame is already sent in view.picture. A bar for
                # each of 49,152 values used more bandwidth than the picture itself.
                if port.modality == "image" and port.size > 1024:
                    image = values.reshape(port.shape)
                    bands = image.reshape(port.shape[0], -1, port.shape[-1] if image.ndim == 3 else 1)
                    values = bands.mean(axis=1).ravel()
                    item["summary"] = "row means"
                item["values"] = rounded(values)
                item["failed"] = port.name in body.wiring.failed
                guess = prediction.get(alias) if isinstance(prediction, dict) else None
                if guess is not None and np.size(guess) == len(values) == port.size:
                    item["prediction"] = rounded(guess)
                sensors.append(item)
            else:
                command = self.commands.get(alias)
                if command is not None and np.size(command) == port.size:
                    item["values"] = rounded(np.clip(np.nan_to_num(np.asarray(command, dtype=float)), -1, 1))
                else:
                    item["values"] = None  # missing or misshapen: the body gets zero
                if self.expert and port.name in self.actions:
                    # The expert's command as it would look on the brain's side of the cable.
                    item["expert"] = rounded(np.asarray(self.actions[port.name])[order] * sign)
                item["flipped"] = body.flips.get(port.name, False)
                item["swapped"] = body.swaps.get(port.name, False)
                motors.append(item)
        return {"sensors": sensors, "motors": motors}

    def view(self) -> dict:
        """Everything the page needs to draw the body, read from the world's public state."""
        body = self.body
        world = body.world
        name = shape(world)
        view = {"world": name, **world.view()}
        if name == "tracker":
            camera = world.has["camera"] and "camera" not in body.wiring.failed
            view["sees"] = bool(camera and (not world.blink or world.visible))
            sonar = world.has["sonar"] and "sonar" not in body.wiring.failed
            view["sonar"] = rounded(world.pos + world.sonar_reading) if sonar else None
            for sensor in ("retina", "ears"):
                if sensor in body.senses:
                    values = body.senses[sensor]
                    view[sensor] = rounded(np.zeros_like(values) if sensor in body.wiring.failed else values)
            view["has"] = dict(world.has)
            view["thrust"] = rounded(world._thrust(self.actions)) if self.actions else [0, 0]
        elif name == "scene":
            view["thrust"] = rounded(world.body._thrust(self.actions)) if self.actions else [0, 0]
            n = world.pixels
            picture = np.asarray(body.senses["picture"]).reshape(n, n, 3)[::-1]  # row 0 is the lowest y: top row first
            if "picture" in body.wiring.failed:
                picture = np.zeros_like(picture)
            pixels = (np.clip(picture, 0.0, 1.0) * 255).astype(np.uint8)
            view["picture"] = {"n": n, "rgb": base64.b64encode(pixels.tobytes()).decode()}
        elif name == "cartpole":
            view["max_x"] = cartpole_module.MAX_X
            view["length"] = 2 * cartpole_module.HALF_LENGTH
            view["falls"] = world.falls
            push = self.actions.get("push") if self.actions else None
            view["push"] = float(push[0]) if push is not None else 0.0
        elif name == "drone":
            view["crashes"] = world.crashes
            view["raw"] = world.raw
            view["stick"] = rounded(next(iter(self.actions.values()))) if self.actions else [0, 0]
        elif name == "forager":
            view["green"] = world.green.tolist()
            view["green_is_food"] = world.green_is_food
            view["eye"] = rounded(body.senses["eye"])
            view["fov"] = float(forager_module.FIELD_OF_VIEW)
            view["sight"] = forager_module.SIGHT
            view["eaten"] = dict(world.eaten)
            view["bumped"] = world.bumped
            view["nose"] = rounded(body.senses["nose"]) if "nose" in body.senses else None
        elif name == "arm":
            view["reach"] = float(world.lengths.sum())
            view["grown"] = bool(world.lengths[1] > 0.5)
        elif name == "quad":
            # Where the hand-written expert is at this moment, flying the same course.
            ghost = body.shadows["expert"]
            view["ghost"] = {"pos": rounded(ghost.pos), "rot": rounded(ghost.rot.ravel(), 4),
                             "down": ghost.down > 0, "thrust": rounded(ghost.thrust / F_MAX_QUAD)}
        return view
