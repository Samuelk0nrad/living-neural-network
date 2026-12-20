"""Run and tumble: the simplest brain that climbs valence. A reference, like `noise`.

A bacterium finds food without a map: it swims straight while things get better and
picks a new random direction when they do not. This brain does the same with its
motors. It holds one random command; every half second it compares how the last half
second felt with the one before; if it felt better it keeps the command (a run),
otherwise it draws a new one (a tumble).

It has no model of the body and remembers nothing but two numbers, so it learns
nothing that lasts. It is here for two reasons:

1. as a second zero line: what does climbing valence by trial alone achieve in each
   body? A brain with a model should beat it everywhere;
2. as a measuring instrument on top of a layer that holds the body (`reflex`): if even
   this brain reaches the target through the layer, the body can be steered, and a
   smarter brain that does not reach it has a defect of its own.
"""

from ..api import Brain


class Tumble(Brain):
    def __init__(
        self,
        seed=0,
        window=25,  # ticks per comparison (half a second)
        size=1.0,  # commands are drawn evenly from -size to +size
    ):
        super().__init__(seed)
        self.window, self.size = window, size
        self.ports = {}
        self.command = {}  # the command being held, per actuator
        self.felt, self.count = 0.0, 0  # valence summed over the current window
        self.before = None  # mean valence of the window before
        self.runs = self.tumbles = 0

    def attach(self, port):
        if port.kind == "actuator":
            self.ports[port.name] = port
            self.command[port.name] = self._draw(port)

    def detach(self, name):
        self.ports.pop(name, None)
        self.command.pop(name, None)

    def _draw(self, port):
        return self.rng.uniform(-self.size, self.size, port.size)

    def step(self, senses, valence, dt):
        self.felt += valence
        self.count += 1
        if self.count >= self.window:
            now = self.felt / self.count
            if self.before is not None and now > self.before:
                self.runs += 1  # it got better: keep going
            else:
                self.tumbles += 1  # it did not: try another direction
                for port in self.ports.values():
                    self.command[port.name] = self._draw(port)
            self.before, self.felt, self.count = now, 0.0, 0
        return {name: command.copy() for name, command in self.command.items()}

    def stats(self):
        total = max(self.runs + self.tumbles, 1)
        return {"tumble_runs": self.runs / total}


BRAIN = Tumble
