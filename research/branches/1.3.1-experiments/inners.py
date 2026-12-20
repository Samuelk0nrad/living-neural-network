"""Cheap inner brains for testing the reflex layer."""
import numpy as np
from lab.api import Brain


class Still(Brain):
    """Sends zero to every motor."""
    def __init__(self, seed=0):
        super().__init__(seed)
        self.ports = {}
    def attach(self, port):
        self.ports[port.name] = port
    def detach(self, name):
        self.ports.pop(name, None)
    def step(self, senses, valence, dt):
        return {p.name: np.zeros(p.size) for p in self.ports.values() if p.kind == "actuator"}


class Wander(Brain):
    """Smooth random commands (time constant tau, size sigma) plus white noise."""
    def __init__(self, seed=0, sigma=0.5, tau=1.0, white=0.0):
        super().__init__(seed)
        self.ports, self.state = {}, {}
        self.sigma, self.tau, self.white = sigma, tau, white
    def attach(self, port):
        self.ports[port.name] = port
    def detach(self, name):
        self.ports.pop(name, None)
    def step(self, senses, valence, dt):
        out = {}
        for p in self.ports.values():
            if p.kind != "actuator":
                continue
            x = self.state.get(p.name, np.zeros(p.size))
            x = x - x * dt / self.tau + np.sqrt(2 * dt / self.tau) * self.sigma * self.rng.standard_normal(p.size)
            self.state[p.name] = x
            out[p.name] = np.clip(x + self.white * self.rng.standard_normal(p.size), -1, 1)
        return out


class AxisTumble(Brain):
    """Run and tumble along one motor wire at a time: an instrument variant of `lab/brains/tumble.py`.

    Like `tumble`, it keeps its command while valence rises and draws a new one when it does not,
    but a new command is +size or -size on a single wire chosen at random (the others zero). Under
    `reflex2` every request wire moves the body along one family member (a drift one way, a turn,
    a height), so a run is a straight line instead of the circle that a random mix of drift and turn
    makes. It knows nothing of the body either.
    """
    def __init__(self, seed=0, window=25, size=1.0):
        super().__init__(seed)
        self.window, self.size = window, size
        self.ports, self.command = {}, {}
        self.felt, self.count, self.before = 0.0, 0, None
        self.runs = self.tumbles = 0
    def attach(self, port):
        if port.kind == "actuator":
            self.ports[port.name] = port
            self._draw()
    def detach(self, name):
        self.ports.pop(name, None)
        self.command.pop(name, None)
    def _draw(self):
        names = list(self.ports)
        self.command = {n: np.zeros(self.ports[n].size) for n in names}
        if names:
            n = names[self.rng.integers(len(names))]
            self.command[n][self.rng.integers(self.ports[n].size)] = self.size * self.rng.choice([-1.0, 1.0])
    def step(self, senses, valence, dt):
        self.felt += valence
        self.count += 1
        if self.count >= self.window:
            now = self.felt / self.count
            if self.before is not None and now > self.before:
                self.runs += 1
            else:
                self.tumbles += 1
                self._draw()
            self.before, self.felt, self.count = now, 0.0, 0
        return {n: c.copy() for n, c in self.command.items()}
    def stats(self):
        return {"tumble_runs": self.runs / max(self.runs + self.tumbles, 1)}


class Push(Brain):
    """A bad pilot on purpose: a full request on one motor wire, drawn at random and held for `hold`
    ticks, then another, whatever happens. It never looks at valence. Under `reflex2` each request
    wire is one family member (a drift one way, a turn, a height), so this flies straight lines at
    full reach into the walls; it tests whether earned reach turns a bad pilot into a hover.
    """
    def __init__(self, seed=0, hold=500, size=1.0):
        super().__init__(seed)
        self.hold, self.size = hold, size
        self.ports, self.command, self.count = {}, {}, 0
    def attach(self, port):
        if port.kind == "actuator":
            self.ports[port.name] = port
            self._draw()
    def detach(self, name):
        self.ports.pop(name, None)
        self.command.pop(name, None)
    def _draw(self):
        names = list(self.ports)
        self.command = {n: np.zeros(self.ports[n].size) for n in names}
        if names:
            n = names[self.rng.integers(len(names))]
            self.command[n][self.rng.integers(self.ports[n].size)] = self.size * self.rng.choice([-1.0, 1.0])
    def step(self, senses, valence, dt):
        self.count += 1
        if self.count % self.hold == 0:
            self._draw()
        return {n: c.copy() for n, c in self.command.items()}


class Oracle(Brain):
    """A measuring instrument, never a brain: it reads the world and the layer's own family.

    Every tick it asks `reflex2` for the request that best moves the body toward the ball:
    the wanted pose offset is a speed toward the ball in the body's own frame (`speed` m/s, less
    when close) and the ball's height, written into the flow and updown wires (decoded with the
    life's wiring), and the request is the least-squares answer through the layer's family
    `reach * S r`. If this reaches balls, the body can be steered with the requests the layer
    offers, and a brain that does not reach them has a defect of its own. Set by `fly.py`:
    `layer`, `world` (every tick) and `wires` (alias, order, sign per world port name).
    """
    def __init__(self, seed=0, speed=0.5, height=True, before="planner"):
        super().__init__(seed)
        from lab.brains import load
        self.speed, self.height = speed, height
        self.before = load(before)(seed)  # flies until the layer holds (a still body never lets it learn)
        self.ports, self.layer, self.world, self.wires = {}, None, None, None
        self.wanted = None  # the body-frame velocity asked for at the last tick
    def attach(self, port):
        self.before.attach(port)
        if port.kind == "actuator":
            self.ports[port.name] = port
    def detach(self, name):
        self.before.detach(name)
        self.ports.pop(name, None)
    def step(self, senses, valence, dt):
        out = self.before.step(senses, valence, dt)
        lay, w = self.layer, self.world
        self.wanted = None
        if lay is None or w is None or lay.family is None or not lay.engaged:
            return out
        out = {n: np.zeros(p.size) for n, p in self.ports.items()}
        fam, mdl = lay.family, lay.model
        ch = list(fam["channels"])
        offset = w.target - w.pos
        dist = float(np.linalg.norm(offset))
        body = w.rot.T @ offset  # the world's rotation is body-to-world (flow = to_body @ vel / 2)
        v = self.speed * min(1.0, dist / 1.0) * body / max(dist, 1e-9)
        self.wanted = v
        rows, want = [], []
        alias, order, sign = self.wires["flow"]
        for k, slot in enumerate(range(lay.board.sensor_size)[lay.board.slots[alias]]):
            if slot in ch:
                rows.append(ch.index(slot)); want.append(sign[k] * v[order[k]] / 2)
        if self.height:
            alias, order, sign = self.wires["updown"]
            h = float(np.clip(w.target[2], 0.6, 3.4))
            reading = np.array([1 - h / 4, h / 4])  # down and up range readings at the ball's height
            for k, slot in enumerate(range(lay.board.sensor_size)[lay.board.slots[alias]]):
                if slot in ch:
                    i = ch.index(slot)
                    rows.append(i); want.append(sign[k] * reading[order[k]] - mdl["rest"][i])
        if not rows or lay.reach <= 0:
            return out
        A = lay.reach * fam["S"][rows]
        r = np.linalg.lstsq(A, np.array(want), rcond=1e-3)[0]
        r = r / max(1.0, float(np.linalg.norm(r)))
        name = next(iter(self.ports))
        out[name] = np.clip(r, -1, 1)
        return out
