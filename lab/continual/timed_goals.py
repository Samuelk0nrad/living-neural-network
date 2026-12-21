"""Compare 80 and 100 ms control over the same 1,000 physics ticks (20 s).

Plan immediately with 5,000 total proposals, two commands ahead. Generated
goals give the learner only the final reading and reward of each command.
Report scores at every 20 ms tick in (10, 20] s, including ticks between
decisions that are invisible to the learner. Consequently, 100 ms commands
and feedback reproduce the old trials but their reported averages can differ.

Motor switches retain the native bodies' mean reward over each command.
Both command intervals divide the physical scoring windows exactly.
"""

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT
from . import command_interval, planning_check, practice_check, ring, units
from .command_interval import DURATION

CUT = DURATION // 2
EARLY = DURATION // 10


class _Held:
    """Keep the original post-command feedback while logging intermediate ticks."""

    def __init__(self, body):
        self.body = body
        self.motors = body.motors

    @property
    def observation(self):
        return self.body.observation

    @property
    def crashes(self):
        return self.body.crashes

    def step(self, action, *, ticks):
        for _ in range(ticks):
            feedback = self.body.step(action)
        return feedback


class _Reversal(units.UnitBody):
    """Preserve the scrambled observer and score the original, unpermuted wires."""

    def __init__(self, family, seed):
        super().__init__(family, seed, "original")
        # UnitBody wraps a scored goal around a generated world. Disable the
        # legacy command-count flip and make the intervention in physics time.
        self.body.task = "shifted"
        self.world = self.body.body.world

    def step(self, action):
        if len(self.body.scores) == CUT:
            self.body.target = -self.body.target
        return super().step(action)


def _visit(net, body, seed, ticks, *, transform=None):
    if type(ticks) is not int or ticks not in (4, 5):
        raise ValueError("Expected 4 or 5 physics ticks per command")
    row = command_interval.visit(net, body, seed, ticks, "budget", transform=transform)
    if row["decisions"] * ticks != DURATION or row["proposals"] != 5000:
        raise ValueError("Changed duration or proposal budget")


def _generated(net, body, seed, ticks, *, transform=None):
    # Batch._read is deterministic and does not advance physics or any RNG.
    body.world.ticks = 1
    _visit(net, _Held(body), seed, ticks, transform=transform)


def objectives(net, family, seed, ticks, *, transform=None):
    """Late center, ring, ring under center feedback, and reversed-goal scores."""
    center = ring.RingTrial(family, seed, "center")
    circle = ring.RingTrial(family, seed, "ring")
    reversal = _Reversal(family, seed)
    for body in (center, circle, reversal):
        _generated(net, body, seed, ticks, transform=transform)
    scored = ring.scores(np.asarray(center.readings))
    return {
        "family": family,
        "seed": seed,
        "center": scored["center"]["late"],
        "ring": ring.scores(np.asarray(circle.readings))["ring"]["late"],
        "cross": scored["ring"]["late"],
        "reversal": float(np.mean(reversal.body.scores[CUT:])),
    }


def _targets(seed):
    # Match planning_check.Moving's multiplication order bit for bit at
    # every old endpoint. Use fractional 100 ms intervals between endpoints.
    rng = np.random.default_rng([seed, 1611])
    phase = rng.uniform(-np.pi, np.pi)
    omega = rng.choice((-1, 1)) * rng.uniform(0.4, 1.2)
    angle = phase + omega * (np.arange(1, DURATION + 1) / TICKS) * (TICKS * DT)
    return 0.45 * np.column_stack((np.cos(angle), np.sin(angle)))


def moving(net, seed, ticks, *, transform=None):
    """Score the same moving goal with moving feedback or center feedback."""
    targets = _targets(seed)
    scores = []
    for feedback in (True, False):
        body = planning_check.Moving(seed, feedback=feedback)
        body.targets = targets
        _generated(net, body, seed, ticks, transform=transform)
        scores.append(float(np.mean(body.actual[CUT:])))
    return {"seed": seed, "score": scores[0], "cross": scores[1]}


class _Cable(_Held):
    """Only the physical command changes sign. The learner sees its own choice."""

    def __init__(self, body, flip):
        super().__init__(body)
        self.flip = flip
        self.scores = []

    def step(self, action, *, ticks):
        reverse = self.flip and len(self.scores) * ticks >= CUT
        feedback = self.body.step(-action if reverse else action, ticks=ticks)
        self.scores.append(float(feedback))
        return feedback


def switched(net, name, seed, ticks, *, transform=None):
    """Compare unchanged and flipped motor wiring over (10, 12] and (10, 20] s."""
    steady, flip = [_Cable(practice_check.body(name, seed), reverse) for reverse in (False, True)]
    for body in (steady, flip):
        _visit(net, body, seed, ticks, transform=transform)
    cut, early = CUT // ticks, EARLY // ticks
    if steady.scores[:cut] != flip.scores[:cut]:
        raise ValueError("Unequal histories before a motor switch")
    return {
        "seed": seed,
        "body": name,
        "early": float(np.mean(flip.scores[cut : cut + early])),
        "late": float(np.mean(flip.scores[cut:])),
        "steady_early": float(np.mean(steady.scores[cut : cut + early])),
        "steady_late": float(np.mean(steady.scores[cut:])),
    }
