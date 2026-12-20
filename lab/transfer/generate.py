"""Short exploration trajectories for pretraining, with fresh mechanics per episode."""

import numpy as np

from ..worlds.base import DT
from . import TICKS

TRAIN_DELAYS = (0, 2, 4, 6, 8)  # Simulator ticks. Five ticks is reserved for evaluation.


def _wiring(rng, count):
    """A signed permutation of the two channels, held fixed through each episode."""
    swap = rng.integers(2, size=(count, 1, 1))
    signs = rng.choice([-1.0, 1.0], size=(count, 2, 1))
    return signs * np.where(swap, np.eye(2)[::-1], np.eye(2))


def generate(
    rng: np.random.Generator, count: int, steps: int, *, randomized: bool = True, vary_delay: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return target offsets (count, steps + 1, 2) and commands (count, steps, 2).

    Command t is sent at offset t, before observing offset t + 1. With the same seed,
    fixed and randomized runs share bodies, poses, goals, wiring and commands.
    In the timing follow-up each body also has its own hidden transport delay.
    """
    if count < 1 or steps < 1:
        raise ValueError("count and steps must be positive")

    pos = rng.uniform(-0.35, 0.35, (count, 2))
    goal = rng.uniform(-1.0, 1.0, (count, 2))
    vel = np.zeros_like(pos)
    load, load_vel = pos.copy(), vel.copy()
    attached = rng.integers(2, size=(count, 1))
    sensors = _wiring(rng, count)
    angle = rng.uniform(-np.pi, np.pi, count)
    c, s = np.cos(angle), np.sin(angle)
    motors = np.stack((c, -s, s, c), axis=1).reshape(count, 2, 2) @ _wiring(rng, count)

    def coefficient(low, high, width=1):
        # Consume the same random draws in both conditions for paired comparisons.
        values = rng.uniform(low, high, (count, width))
        return values if randomized else (low + high) / 2

    mass = coefficient(0.7, 1.5)
    load_mass = coefficient(0.4, 1.4)
    drag = coefficient(2, 6)
    gravity = coefficient(-1.2, 1.2, 2)  # Component of gravity along each axis of a tilted plane.
    restitution = coefficient(0.1, 0.9)
    stiffness = attached * coefficient(12, 48)
    gain = coefficient(8, 18, 2)

    def advance(x, v, force, m):
        v += DT * ((force - drag * v) / m + gravity)
        x += DT * v
        np.multiply(v, -restitution, out=v, where=np.abs(x) > 1.5)
        np.clip(x, -1.5, 1.5, out=x)

    commands = rng.uniform(-1.0, 1.0, (steps, count, 2))
    forces = np.matvec(motors, gain * commands)
    if vary_delay:
        delays = rng.choice(TRAIN_DELAYS, count)
        bodies = np.arange(count)
        # A leading zero represents the neutral command before the first sample.
        queued = np.concatenate((np.zeros((1, count, 2)), forces))
    offsets = np.empty((steps + 1, count, 2))
    offsets[0] = np.matvec(sensors, goal - pos)
    for t, force in enumerate(forces):
        for tick in range(TICKS):
            if vary_delay:
                sent = (t * TICKS + tick - delays) // TICKS
                force = queued[np.maximum(0, sent + 1), bodies]
            # A zero stiffness disconnects the payload completely. Otherwise the
            # two masses exchange equal and opposite forces through a spring.
            spring = stiffness * (load - pos)
            advance(pos, vel, force + spring, mass)
            advance(load, load_vel, -spring, load_mass)
        offsets[t + 1] = np.matvec(sensors, goal - pos)
    return offsets.swapaxes(0, 1), commands.swapaxes(0, 1)
