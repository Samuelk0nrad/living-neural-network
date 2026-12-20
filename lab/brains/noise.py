"""A brain that learns nothing: the zero line every other brain has to beat."""

from ..api import Brain


class Noise(Brain):
    """Sends random commands to every actuator."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.ports = {}

    def attach(self, port):
        self.ports[port.name] = port

    def detach(self, name):
        del self.ports[name]

    def step(self, senses, valence, dt):
        return {p.name: self.rng.uniform(-1, 1, p.size) for p in self.ports.values() if p.kind == "actuator"}


BRAIN = Noise
