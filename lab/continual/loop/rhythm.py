"""Clock and the motor interface. Every issued value comes directly from the same recurrent cell."""

import numpy as np

from .policy import Stream, sigmoid


class Rhythm:
    """One mandatory opportunity every 80 ms, plus a requested pass at 40 ms.

    Only rows that actually requested a pass execute the extra neural update.
    Overriding rows or sensor availability is for controlled experiments.
    """

    def __init__(self, net, sensors, motors, seeds, *, price=0.25, score_intervals=None):
        self.agent = Stream(net, sensors, motors, seeds)
        self.price = price
        self.elapsed = np.ones(len(seeds), np.float32)
        # Offline scoring always draws exactly one sample per motor and interval.
        # Only the evaluator knows the length. It never enters the cell or its state.
        self.samples = None
        if score_intervals is not None:
            if type(score_intervals) is not int or score_intervals < 1:
                raise ValueError("Expected a positive number of scoring intervals")
            draws = [g.uniform(-1, 1, (score_intervals, motors)) for g in self.agent.rng]
            self.samples = iter(np.stack(draws, 1).astype(np.float32))

    def start(self, x, feedback, *, requests=None):
        a = self.agent
        noise = None if self.samples is None else next(self.samples)
        a.receive(x, feedback, elapsed=self.elapsed, price=self.price, noise=noise)
        self.probability = a.request()
        if requests is None:
            self.requested = np.array([g.random() for g in a.clock]) < self.probability
        else:
            self.requested = np.asarray(requests, dtype=bool)
            if self.requested.shape != self.probability.shape:
                raise ValueError("Provide one resource assignment per body")
        self.first = a.issue()
        # The offline scorer records actions, requests and scores. The live
        # interface also displays two summaries of the unchanged readout.
        if self.samples is None:
            self.predicted = a.r.astype(float) + a.out[..., 5].mean((1, 2)) / 5
            self.win = sigmoid(a.out[..., 6].mean((1, 2)))
        return self.first.copy()

    def middle(self, x, feedback, *, evidence="fresh"):
        a = self.agent
        self.early = np.asarray(feedback).copy()
        if self.samples is not None and evidence == "fresh" and self.requested.all():
            # Avoid gathering and scattering a copy of the full recurrent tensor.
            a.update(x, self.early, slice(None), elapsed=0.5)
            self.elapsed.fill(0.5)
            return a.issue()
        rows = np.flatnonzero(self.requested)
        self.elapsed.fill(1.0)
        if len(rows):
            if evidence == "repeat":
                a.revise(rows)
            else:
                obs, r = np.asarray(x)[rows], self.early[rows]
                if evidence == "stale":
                    obs, r = a.x[rows], a.r[rows]
                elif evidence == "erased":
                    a.h[rows] = 0.0
                elif evidence != "fresh":
                    raise ValueError("Unknown observation intervention")
                a.update(obs, r, rows, elapsed=0.5)
                self.elapsed[rows] = 0.5
        return a.issue()

    def complete(self, feedback):
        """Return full mean reward and feedback since the most recent packet separately."""
        reward = 0.5 * (self.early + feedback)
        return reward, np.where(self.elapsed == 0.5, feedback, reward)
