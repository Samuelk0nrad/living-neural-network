"""One evolving tensor, updated by measured or predicted observations.

Every path can request another update. The hidden attention pool lets them
communicate. A real packet always reports actual history and the motor value
that was sent, independently of any hypothetical actions.
"""

import numpy as np

from .paths import Paths
from .policy import sigmoid, softmax


class Futures(Paths):
    def __init__(self, weights, sensors, motors, seeds, paths, *, prefix=False, explore=False, conditioned=False):
        super().__init__(weights, sensors, motors, seeds, paths)
        self.draws = [np.random.default_rng([s, 121313]) for s in seeds]
        self.prefix = prefix
        self.explore = explore
        self.conditioned = conditioned

    def _anchor(self, rows):
        self.positions[rows] = self.x.reshape(len(self.u), self.paths, self.sensors)[rows]
        self.feedback[rows] = self.r[rows, None]
        self.active[rows] = True
        self.at_reading[rows] = True

    def receive(self, observation, reward, **kwargs):
        result = super().receive(observation, reward, **kwargs)
        shape = (len(self.u), self.paths)
        self.active = np.empty(shape, bool)
        self.at_reading = np.empty(shape, bool)
        self.positions = np.empty((*shape, self.sensors), np.float32)
        self.feedback = np.empty(shape, np.float32)
        self.spent = np.zeros(shape, np.int32)
        self._anchor(slice(None))
        return result

    def update(self, observation, reward, rows, *, elapsed):
        result = super().update(observation, reward, rows, elapsed=elapsed)
        self._anchor(rows)
        return result

    def probabilities(self):
        p = sigmoid(self.out[..., 4].reshape(len(self.u), self.paths, -1).mean(-1))
        return 0.1 + 0.8 * p if self.explore else p

    def branch_commands(self):
        """Which command does each predicted packet describe?"""
        candidates = self.candidates()
        if self.prefix:
            return np.where(self.at_reading[..., None], self.u[:, None], candidates)
        return candidates

    def predict(self):
        out = self.out
        if self.conditioned:
            b = len(self.active)
            x, r = self.positions.reshape(b, -1), self.feedback.repeat(self.sensors, axis=1)
            commands = np.repeat(self.branch_commands(), self.sensors, axis=1)
            _, out = self.net.advance(
                self.h, x, np.zeros_like(x), r, np.zeros_like(r), commands, self.noise, 0.0, self.price
            )
        return (
            self.positions + out[..., 1].mean(-1).reshape(self.positions.shape) / 5,
            self.feedback + out[..., 2].reshape(len(self.u), self.paths, -1).mean(-1) / 5,
        )

    def project(self, mask=None, *, intervention="none"):
        """Advance only active paths, including their physical predictions.

        An explicit mask or a corrupted predicted reading is an evaluation
        intervention. The default uses the learned requests and forecasts.
        """
        if mask is None:
            # A batched caller can keep iterating after a particular life
            # stopped. Advance each generator only when that life participates,
            # just as in an independent run. Keep one draw per path in the row.
            rows = np.flatnonzero(self.active.any(1))
            mask = np.zeros_like(self.active)
            if len(rows):
                samples = np.stack([self.draws[j].random(self.paths) for j in rows])
                mask[rows] = (samples < self.probabilities()[rows]) & self.active[rows]
        else:
            mask = np.asarray(mask)
            if mask.dtype != bool or mask.shape != self.active.shape or np.any(mask & ~self.active):
                raise ValueError("Invalid request or re-activation without a real reading")
        if intervention not in ("none", "flat", "rotate", "no-motion", "no-reward", "swap-command"):
            raise ValueError("Unknown prediction intervention")
        if intervention == "swap-command" and not self.conditioned:
            raise ValueError("Only a conditioned prediction has a command input")
        self.active = mask.copy()
        lives, cols = np.nonzero(mask)
        if not len(lives):
            return self.proposal.copy()
        b, k, n, m, w = len(self.u), self.paths, self.sensors, self.u.shape[1], self.net.width
        # The attention reduction is shared. Only selected slots execute
        # the large matrix multiply and write state on this iteration.
        participating, inverse = np.unique(lives, return_inverse=True)
        joint = self.h[participating]
        pooled = (softmax(joint @ self.net.read[-1:].T, 1) * joint).sum(1, keepdims=True)
        h = self.h.reshape(b, k, n, m, w)
        y = self.out.reshape(b, k, n, m, -1)
        chosen = y[lives, cols]
        cond = self.net.motor(chosen)
        if self.prefix:
            cond = np.where(self.at_reading[lives, cols, None], self.u[lives], cond)
        x = self.positions[lives, cols]
        r = self.feedback[lives, cols]
        noise = self.noise.reshape(b, k, n, m)
        if self.conditioned:
            # Only the forecast sees a crossed command in the diagnostic.
            # The actual transition still receives its original command.
            source_col = (cols + 1) % k if intervention == "rotate" else cols
            chosen_col = (cols + 1) % k if intervention == "swap-command" else source_col
            action = (
                cond if intervention not in ("swap-command", "rotate") else self.branch_commands()[lives, chosen_col]
            )
            sx = self.positions[lives, source_col]
            sr = self.feedback[lives, source_col]
            _, source = self.net.advance(
                h[lives, source_col],
                sx,
                np.zeros_like(sx),
                sr,
                np.zeros_like(sr),
                action,
                noise[lives, source_col],
                0.0,
                self.price,
                pooled=pooled[inverse],
            )
        else:
            source = y[lives, (cols + 1) % k] if intervention == "rotate" else chosen
        self.at_reading[lives, cols] = False
        dx = source[..., 1].mean(-1) / 5
        dr = source[..., 2].mean((1, 2)) / 5
        if intervention in ("flat", "no-motion"):
            dx.fill(0.0)
        if intervention in ("flat", "no-reward"):
            dr.fill(0.0)
        updated, out = self.net.advance(
            h[lives, cols], x + dx, dx, r + dr, dr, cond, noise[lives, cols], 0.0, self.price, pooled=pooled[inverse]
        )
        h[lives, cols] = updated
        y[lives, cols] = out
        self.positions[lives, cols] = x + dx
        self.feedback[lives, cols] = r + dr
        self.spent += mask
        self.calls[participating] += 1 + int(self.conditioned)
        self.proposal[participating] = self.net.motor(self.out[participating])
        return self.proposal.copy()


class PathStream:
    """Supply real packets to a single network with parallel projections.

    A caller may use the first command immediately. While the motor moves,
    private steps read only predictions, the last command and recurrent state.
    The second command also goes out before any following projections.
    """

    def __init__(
        self, net, sensors, motors, seeds, *, paths=3, extra=2, continuous=False, price=0.25, conditioned=False
    ):
        if type(extra) is not int or extra < 0:
            raise ValueError("Expected a nonnegative projection limit")
        self.agent = Futures(net, sensors, motors, seeds, paths, prefix=True, conditioned=conditioned)
        self.extra = extra
        self.continuous = continuous
        self.elapsed = np.ones(len(seeds), np.float32)
        self.price = price

    def start(self, x, feedback):
        a = self.agent
        a.receive(x, feedback, elapsed=self.elapsed, price=self.price)
        self.first = a.issue()
        self.estimates = a.predict()[1]
        self.predicted = self.estimates.mean(1)
        self.win = sigmoid(a.out[..., 6].reshape(len(self.first), a.paths, -1).mean(-1)).mean(1)
        return self.first.copy()

    def _project(self):
        for _ in range(self.extra):
            self.agent.project()
            if not self.agent.active.any():
                break

    def middle(self, x, feedback):
        a = self.agent
        self._project()
        self.before = a.spent.copy()
        self.early = np.asarray(feedback).copy()
        a.update(x, self.early, slice(None), elapsed=0.5)
        self.elapsed.fill(0.5)
        return a.issue()

    def complete(self, feedback):
        if self.continuous:
            self._project()
        self.after = self.agent.spent - self.before
        return 0.5 * (self.early + feedback), np.asarray(feedback).copy()
