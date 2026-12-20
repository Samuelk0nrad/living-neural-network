"""Any body, as a real machine has it: noisy and late senses, sluggish motors.

`Rough` wraps another world. The body, what feels good in it and its expert stay as
they are; the expert still sees the true state, so the yardstick does not move. What
changes is what the brain is told and how quickly its commands take effect:

- `noise`: a random error on every sense value, new at every tick (its standard
  deviation, in the units of the senses, which are of order 1);
- `delay`: every sense arrives this many ticks late;
- `lag`: the motors need about this many seconds to follow a command;
- `toss`: a body that is put back after a fall (the quadcopter) is put back a little
  differently every time: up to 5 degrees of tilt, 0.3 m higher or lower, with a
  little spin and speed (all times `toss`).

    Phase("rough", 20, {"body": "drone"})
    Phase("rough", 20, {"body": "quad", "course": "open", "noise": 0.01, "delay": 1, "lag": 0.0, "toss": 1.0})

Options that `Rough` does not know go to the body.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .base import DT, World


# The tracker in its rough form is one of the exam's bodies (and the others are exam bodies
# anyway), so the wrapper does not make them: nobody should tune on the exam by another name.
EXAM_BODIES = ("tracker", "boat", "beam", "shower")


class Rough(World):
    name = "rough"

    def __init__(self, seed=0, body="drone", noise=0.05, delay=2, lag=0.1, toss=0.0, **options):
        super().__init__(seed)
        from . import WORLDS  # complete by the time a world is made

        if body in EXAM_BODIES:
            raise ValueError(f"a rough {body} is an exam body: see 'The exam' in lab/README.md")
        if body == self.name or body not in WORLDS:
            raise ValueError(f"body must be one of {', '.join(w for w in WORLDS if w not in (self.name, *EXAM_BODIES))}")
        self.body = WORLDS[body](seed=seed, **options)
        self.noise, self.delay, self.lag, self.toss = float(noise), int(delay), float(lag), float(toss)
        # Streams of their own, so that the body's own randomness is what it would be without the wrapper.
        self.nerve_rng = np.random.default_rng([seed, 21])
        self.toss_rng = np.random.default_rng([seed, 22])
        self.applied: dict[str, np.ndarray] = {}  # what the motors give right now
        if self.toss:
            self._toss_releases()
        self.nerves = deque([self.body.sense()] * (self.delay + 1), maxlen=self.delay + 1)  # oldest first
        self._feel()

    def __getattr__(self, name):
        # Measuring scripts and viewers ask for the body's own state (position, crashes, ...).
        if name == "body":
            raise AttributeError(name)
        return getattr(self.body, name)

    def _feel(self):
        """What reaches the brain now: the oldest reading in the nerves, with fresh noise on it."""
        self.felt = {
            name: value + self.noise * self.nerve_rng.standard_normal(np.shape(value))
            for name, value in self.nerves[0].items()
        }

    def _toss_releases(self):
        body, launch, rng = self.body, getattr(self.body, "_launch", None), self.toss_rng
        if launch is None or not all(hasattr(body, key) for key in ("rot", "pos", "vel", "omega")):
            raise ValueError(f"{body.name} is never put back, so it cannot be tossed")

        def tossed(where):
            launch(where)
            axis = rng.standard_normal(3)
            axis[2] = 0.0
            axis /= np.linalg.norm(axis)
            angle = np.radians(5.0) * self.toss * rng.uniform()
            k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
            body.rot = (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ body.rot
            body.pos = body.pos + np.array([0.0, 0.0, 0.3 * self.toss * rng.uniform(-1, 1)])
            body.vel = 0.1 * self.toss * rng.standard_normal(3)
            body.omega = 0.2 * self.toss * rng.standard_normal(3)

        body._launch = tossed

    def ports(self):
        return self.body.ports()

    def sense(self):
        return {name: value.copy() for name, value in self.felt.items()}

    def step(self, actions):
        if self.lag > 0:
            rate = min(1.0, DT / self.lag)
            sluggish = {}
            for name, command in actions.items():
                command = np.asarray(command, dtype=float)
                held = self.applied.get(name)
                if held is None or held.shape != command.shape:
                    held = np.zeros_like(command)
                sluggish[name] = self.applied[name] = held + rate * (command - held)
            actions = {name: value.copy() for name, value in sluggish.items()}
        valence = self.body.step(actions)
        self.nerves.append(self.body.sense())
        self._feel()
        return valence

    def expert(self):
        return self.body.expert()

    def event(self, name):
        self.body.event(name)
        # Ports may have come or gone: a new sensor reads its present value at once,
        # a removed one disappears from what is still on its way.
        fresh = self.body.sense()
        self.nerves = deque(
            [{key: late.get(key, value) for key, value in fresh.items()} for late in self.nerves],
            maxlen=self.delay + 1,
        )
        self._feel()

    def tag(self):
        return self.body.tag()

    def view(self):
        return self.body.view()
