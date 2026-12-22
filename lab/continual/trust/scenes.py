"""Generate hidden changes. The learner receives only readings and reported reward."""

from copy import copy

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..goals import _score

# In the first two pairs both rows have exactly the same signal at the event.
# Their futures require different interpretations of that evidence.
PAIRS = (
    ("outlier", "reversal"),
    ("sensor-blip", "sensor-shift"),
    ("motor", "gravity"),
    ("noise", "drift"),
    ("center", "shifted"),
    ("center", "shifted"),
    ("center", "shifted"),
    ("outlier", "reversal"),
)
NAMES = tuple(dict.fromkeys(name for pair in PAIRS for name in pair))
STRESS = ((3, 4), (7, 3))
CUTS = (3, 6, 11, 14, 19, 22, 27, 30)
LENGTH = 32


class Scene:
    """World copies retain the delay queue, unobserved objective, changes and noise stream."""

    batch = worlds.Batch

    def __init__(self, rng, count, layout, family, *, stress=False):
        if count <= 0 or count % (2 * len(PAIRS)):
            raise ValueError("Generate complete groups of matched scenarios")
        if (stress and family != worlds.HOLDOUT) or (not stress and family not in worlds.FAMILIES):
            raise ValueError("Keep the stress mechanism out of training")
        sensors, motors = (STRESS if stress else SHAPES)[layout]
        groups = count // 2

        def twin(x):
            return np.repeat(x, 2, axis=0)

        self.kind = np.array(PAIRS)[rng.permutation(groups) % len(PAIRS)].ravel()
        delays = rng.choice([1, 3] if stress else [0, 2], groups)
        self.body = self.batch(
            rng,
            groups,
            family=family,
            sensors=sensors,
            motors=motors,
            ticks=4,
            delay_ticks=delays,
        ).fork(np.repeat(np.arange(groups), 2))
        self.event = twin(rng.integers(16, 36, groups) if stress else rng.integers(8, 21, groups))
        self.goal = twin(
            rng.uniform(0.22, 0.55, (groups, min(2, sensors))) * rng.choice([-1, 1], (groups, min(2, sensors)))
        )
        centered = (self.kind == "center") | (
            np.isin(self.kind, ("sensor-blip", "sensor-shift", "gravity", "motor", "noise"))
            & twin(rng.integers(2, size=groups)).astype(bool)
        )
        self.goal[centered] = 0
        self.motor = twin(rng.integers(motors, size=groups))
        self.offset = np.zeros((groups, sensors))
        self.offset[np.arange(groups), rng.integers(sensors, size=groups)] = rng.uniform(
            0.18, 0.85, groups
        ) * rng.choice([-1, 1], size=groups)
        self.offset = twin(self.offset)
        self.noise = twin(rng.normal(0, 0.30 if stress else 0.22, size=(groups, 12)))
        self.factor = twin(rng.uniform(0.05, 0.45, groups))
        self.pull = twin(rng.uniform(-1, 1, (groups, 2))) * (9 if stress else 6)
        self.time = 0

    def fork(self, rows):
        child = copy(self)
        child.body = self.body.fork(rows)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray):
                setattr(child, k, v[rows])
        return child

    def _samples(self, action):
        """Return the physical readings scored during one command, with time first."""
        self.body.step(action)
        return self.body.observation[None]

    def step(self, action):
        since = self.time - self.event
        hit = since == 0
        weak = hit & (self.kind == "motor")
        self.body._gain[weak, self.motor[weak]] *= self.factor[weak]
        gravity = hit & (self.kind == "gravity")
        if self.body.family == "rotors":
            self.body._gravity_rate[gravity] *= -1
        else:
            self.body._gravity[gravity] += self.pull[gravity]
        samples = self._samples(action)
        self.time += 1
        reading = self.body.observation
        reversed_now = (since >= 0) & (self.kind == "reversal")
        drift = np.where(self.kind == "drift", np.clip((since + 1) / 12, 0, 1), 0)
        target = self.goal * (1 - 2 * np.where(reversed_now, 1, drift)[:, None])
        # Only the reported value is corrupted. In particular do not relabel
        # a single outlier or give the controller intermediate observations.
        actual = _score(samples, target).mean(0)
        reported = actual.copy()
        bad = hit & (self.kind == "outlier")
        reported[bad] = _score(samples[:, bad], -self.goal[bad]).mean(0)
        noisy = (self.kind == "noise") & (since >= 0) & (since < self.noise.shape[1])
        reported[noisy] = np.clip(reported[noisy] + self.noise[noisy, since[noisy]], -1, 1)
        sensor = (hit & (self.kind == "sensor-blip")) | ((since >= 0) & (self.kind == "sensor-shift"))
        return reading + self.offset * sensor[:, None], reported, actual


def proposals(rng, count, motors, t):
    """The original radius-square distribution, paired across matched worlds."""
    vectors = rng.uniform(-1, 1, (count // 2, 9 + t % 2, motors))
    vectors *= np.max(np.abs(vectors), axis=-1, keepdims=True)
    return np.repeat(np.concatenate((np.zeros((count // 2, 1, motors)), vectors, -vectors), axis=1), 2, axis=0)
