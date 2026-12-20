"""Bookkeeping every brain needs: what is plugged in, and where its numbers live."""

from __future__ import annotations

import numpy as np

from .api import Port


class Plugboard:
    """Lays all sensors out in one long vector and all actuators in another.

    A port gets its slots the first time it is attached and keeps them for life. When
    it is unplugged its slots stay reserved, and it returns to them if it is plugged in
    again, so whatever the brain learned about those wires stays aligned.
    """

    def __init__(self):
        self.ports: dict[str, Port] = {}  # every port ever seen
        self.slots: dict[str, slice] = {}
        self.active: set[str] = set()
        self.sensor_size = 0  # slots handed out so far; only ever grows
        self.motor_size = 0

    def attach(self, port: Port) -> bool:
        """Plug a port in. Returns True if the brain has never seen it before."""
        new = port.name not in self.slots
        if new:
            if port.kind == "sensor":
                self.slots[port.name] = slice(self.sensor_size, self.sensor_size + port.size)
                self.sensor_size += port.size
            else:
                self.slots[port.name] = slice(self.motor_size, self.motor_size + port.size)
                self.motor_size += port.size
            self.ports[port.name] = port
        self.active.add(port.name)
        return new

    def detach(self, name: str) -> None:
        self.active.discard(name)

    def plugged(self, kind: str) -> list[Port]:
        """The ports of one kind that are plugged in right now."""
        return [p for name, p in self.ports.items() if p.kind == kind and name in self.active]

    def mask(self, kind: str) -> np.ndarray:
        """True for every slot whose port is plugged in right now."""
        mask = np.zeros(self.sensor_size if kind == "sensor" else self.motor_size, dtype=bool)
        for port in self.plugged(kind):
            mask[self.slots[port.name]] = True
        return mask

    def read(self, senses: dict[str, np.ndarray]) -> np.ndarray:
        """All senses as one vector; slots of unplugged sensors are zero."""
        x = np.zeros(self.sensor_size)
        for name, value in senses.items():
            if name in self.active:
                x[self.slots[name]] = value
        return x

    def write(self, commands: np.ndarray) -> dict[str, np.ndarray]:
        """Split one motor vector into a command per plugged-in actuator."""
        return {p.name: commands[self.slots[p.name]] for p in self.plugged("actuator")}


def grown(array: np.ndarray, shape, fill: float = 0.0) -> np.ndarray:
    """`array` enlarged to `shape`; old entries keep their place, new ones are `fill`."""
    shape = tuple(shape)
    if array.shape == shape:
        return array
    out = np.full(shape, fill, dtype=array.dtype)
    out[tuple(slice(0, n) for n in array.shape)] = array
    return out


class Scaler:
    """Brings every channel to mean 0 and spread 1 with running estimates.

    New channels may appear at any time. `rate` is how fast the estimates follow the
    data once they are warmed up; early on they move faster so the first seconds are
    usable.
    """

    def __init__(self, rate: float = 1e-3):
        self.rate = rate
        self.mean = np.zeros(0)
        self.var = np.zeros(0)
        self.count = np.zeros(0)

    def __call__(self, x: np.ndarray, present: np.ndarray | None = None, update: bool = True) -> np.ndarray:
        n = len(x)
        self.mean, self.var, self.count = grown(self.mean, (n,)), grown(self.var, (n,), 1.0), grown(self.count, (n,))
        if update:
            seen = np.ones(n, dtype=bool) if present is None else present
            self.count[seen] += 1
            rate = np.maximum(self.rate, 1.0 / np.maximum(self.count, 1.0)) * seen
            delta = x - self.mean
            self.mean += rate * delta
            self.var += rate * (delta * (x - self.mean) - self.var)
        return (x - self.mean) / np.sqrt(self.var + 1e-4)
