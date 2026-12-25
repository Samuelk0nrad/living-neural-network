"""Audit a frozen controller on two synchronized copies of the live hidden-goal test."""

from dataclasses import dataclass

import numpy as np

from .. import goals, ring, timed_goals
from .rhythm import Rhythm

TICKS = 2
PACKETS = timed_goals.DURATION // TICKS
MS = round(1000 * timed_goals.DT * TICKS)


def _first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) * MS if len(indices) else None


@dataclass(frozen=True)
class Audit:
    """Row zero receives current feedback. Both scores use the actual target every 20 ms.

    Packet j starts at j * 40 ms. Its observation and delivered float32 feedback
    precede its recurrent update and motor command, all at the same simulated time.
    Memory RMS compares the two states immediately after that update.
    """

    scores: np.ndarray
    observations: np.ndarray
    feedback: np.ndarray
    commands: np.ndarray
    memory_rms: np.ndarray

    @property
    def mean(self):
        return self.scores.mean(1)

    @property
    def late(self):
        return self.scores[:, timed_goals.CUT :].mean(1)

    @property
    def first_ms(self):
        """First differing packets in absolute time, or None for identical histories."""
        return {
            "feedback": _first(self.feedback[0] != self.feedback[1]),
            "memory": _first(self.memory_rms != 0),
            "command": _first(np.any(self.commands[0] != self.commands[1], axis=1)),
            "observation": _first(np.any(self.observations[0] != self.observations[1], axis=1)),
        }

    def check(self, *, previous):
        if not all(np.isfinite(a).all() for a in vars(self).values()):
            raise ValueError("Nonfinite hidden-goal trace")
        # A controller may ignore the evidence. Never require a particular reaction.
        events = self.first_ms
        t = {k: np.inf if v is None else v for k, v in events.items()}
        earliest = (timed_goals.CUT // TICKS + 1) * MS if previous else np.inf
        if not earliest <= t["feedback"] <= t["memory"] <= t["command"] <= t["observation"] - MS:
            raise ValueError("Histories diverged before evidence, memory or action could change")
        end = events["command"]
        cut = timed_goals.DURATION if end is None else end // MS * TICKS
        if self.scores.shape != (2, timed_goals.DURATION) or not np.array_equal(*self.scores[:, :cut]):
            raise ValueError("Unequal true scores before different actions reached physics")
        if (self.feedback[:, 0] != 0).any() or not np.array_equal(
            self.feedback[0, 1:], self.scores[0, TICKS - 1 : -1 : TICKS].astype(np.float32)
        ):
            raise ValueError("Controller missed a true endpoint reward")


def audit(net, seed, *, family="slide", previous=True):
    """Run the full-rate, zero-delay protocol on any loop.policy.Weights.

    For a negative control set previous=False. Every call starts new worlds and
    independent recurrent states with paired random draws. No target, clock of
    the reversal or comparison signal enters the controller.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer start")
    if family not in ring.FAMILIES or type(previous) is not bool:
        raise ValueError("Expected a hidden-goal family and a boolean feedback condition")
    worlds = [timed_goals._Reversal(family, seed) for _ in range(2)]
    for world in worlds:
        world.world.ticks = 1
    held = [timed_goals._Held(world) for world in worlds]
    original = worlds[1].body.target.copy()
    sensors, motors = len(worlds[0].observation), worlds[0].motors
    driver = Rhythm(net, sensors, motors, [seed, seed], score_intervals=PACKETS // 2)
    observations = np.empty((2, PACKETS, sensors))
    feedback = np.empty((2, PACKETS), np.float32)
    commands = np.empty((2, PACKETS, motors), np.float32)
    memory = np.empty(PACKETS)
    r = np.zeros(2)
    for j in range(PACKETS):
        x = np.stack([world.observation for world in worlds])
        u = driver.middle(x, r) if j % 2 else driver.start(x, r, requests=[True, True])
        agent = driver.agent
        if not np.array_equal(*agent.noise):
            raise ValueError("Random motor inputs differ between the two copies")
        observations[:, j], feedback[:, j], commands[:, j] = x, agent.r, u
        memory[j] = np.sqrt(np.mean(np.subtract(*agent.h, dtype=np.float64) ** 2))
        r = np.array([body.step(action, ticks=TICKS) for body, action in zip(held, u, strict=True)])
        if previous:
            # Independently reproduce preference.Previous on the unpermuted wires.
            # Only the reported endpoint changes. Both worlds keep their real scores.
            r[1] = goals._score(worlds[1].body.observation, original)
    trace = Audit(np.asarray([w.body.scores for w in worlds]), observations, feedback, commands, memory)
    trace.check(previous=previous)
    return trace
