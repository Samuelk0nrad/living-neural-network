"""Test brains to put inside the belief layer. Measuring tools only, never brains for the bench.

- `Wander`: smooth random commands; the belief is then measured on a body nobody steers.
- `Hand`: the tracker's hand-written controller (the expert's rule) steering by whatever it
  is shown (the belief, or the raw readings when there is no layer). It knows the life's
  scrambling, which a brain may never know: it measures how much a good controller could
  get out of what the inner brain sees, independent of any learning core.
"""

import numpy as np

from lab.api import Brain, Port
from lab.life import Wiring


class Wander(Brain):
    def __init__(self, seed=0, sigma=0.5, tau=1.0):
        super().__init__(seed)
        self.ports, self.state, self.sigma, self.tau = {}, {}, sigma, tau

    def attach(self, port):
        self.ports[port.name] = port

    def detach(self, name):
        self.ports.pop(name, None)

    def step(self, senses, valence, dt):
        out = {}
        for p in self.ports.values():
            if p.kind == "actuator":
                x = self.state.get(p.name, np.zeros(p.size))
                x = x - x * dt / self.tau + np.sqrt(2 * dt / self.tau) * self.sigma * self.rng.standard_normal(p.size)
                self.state[p.name] = x
                out[p.name] = np.clip(x, -1, 1)
        return out


class Hand(Brain):
    """thrust = clip(gain * offset - damp * velocity), offset from the camera if shown, else the sonar."""

    def __init__(self, seed=0, gain=12.0, damp=3.0, noise=0.1):
        super().__init__(seed)
        self.gain, self.damp, self.noise = gain, damp, noise  # noise: white noise on the thrust, like a probe
        wiring = Wiring(seed, "#0")
        self.map = {}
        for name, kind, size in [("motion", "sensor", 2), ("camera", "sensor", 2), ("camera", "sensor", 3),
                                 ("sonar", "sensor", 2), ("thrust", "actuator", 2), ("thrust_x", "actuator", 1),
                                 ("thrust_y", "actuator", 1), ("static", "sensor", 4), ("spare", "actuator", 1)]:
            w = Wiring(seed, "#0")
            alias, order, sign = w.plug(Port(name, kind, size))
            self.map[alias] = (name, order, sign)
        self.ports = {}

    def attach(self, port):
        self.ports[port.name] = port

    def detach(self, name):
        self.ports.pop(name, None)

    def _world(self, senses, want):
        for alias, value in senses.items():
            name, order, sign = self.map.get(alias, (None, None, None))
            if name == want:
                out = np.empty(len(order))
                out[order] = np.asarray(value) * sign
                return out
        return None

    def step(self, senses, valence, dt):
        motion = self._world(senses, "motion")
        offset = self._world(senses, "camera")
        if offset is None:
            offset = self._world(senses, "sonar")
        thrust = np.zeros(2)
        if motion is not None and offset is not None:
            thrust = self.gain * offset[:2] - self.damp * 2 * motion
        thrust = np.clip(thrust + self.noise * self.rng.standard_normal(2), -1, 1)
        out = {}
        for alias, p in self.ports.items():
            if p.kind != "actuator":
                continue
            name, order, sign = self.map[alias]
            world = {"thrust": thrust, "thrust_x": thrust[:1], "thrust_y": thrust[1:], "spare": np.zeros(1)}[name]
            out[alias] = world[order] * sign
        return out
