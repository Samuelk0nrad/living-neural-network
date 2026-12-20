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
