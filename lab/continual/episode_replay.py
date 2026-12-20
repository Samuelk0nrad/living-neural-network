"""Compare uniform and gradient-diverse lifetime replay for the shared GRU."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from .gated import RecurrentAgent, rmse
from .lifetime import ROUTE, lifetime, standard_bodies
from .memory import samples
from .memory_probe import fit_condition
from .progression import progression
from .run import arguments, run

INITS = range(260, 266)
METHODS = ("frozen", "slow", "uniform", "diverse")
BLOCK = 16
CAPACITY = 16


def _signature(gradients: list[np.ndarray]) -> np.ndarray:
    """Normalize the GRU readout gradient as a compact block signature."""
    flat = np.concatenate((gradients[9].ravel(), gradients[10].ravel()))
    norm = np.linalg.norm(flat)
    return flat / norm if norm > 0 else np.zeros_like(flat)


class EpisodeReplayAgent(RecurrentAgent):
    """Slow recurrent learner with a bounded lifetime block reservoir."""

    def __init__(self, model, method: str, seed: int):
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        super().__init__(model, "frozen" if method == "frozen" else "slow", seed)
        self.replay_method = method
        self.rng = np.random.default_rng([seed, 260])
        self.sample_rng = np.random.default_rng([seed, 261])
        self.index = 0
        self.replayed = 0
        self.pending = None
        self.reservoir = []
        self.matured = 0
        self.admissions = 0
        self.rejections = 0

    @staticmethod
    def _sequence(rows):
        return (
            np.stack([r[1] for r in rows])[None, :, :],
            np.stack([r[2] for r in rows])[None, :, :],
            rows[0][0][None, :],
        )

    def _admit(self, block):
        self.matured += 1
        if len(self.reservoir) < CAPACITY:
            self.reservoir.append(block)
            self.admissions += 1
            return
        if self.replay_method == "uniform":
            slot = int(self.rng.integers(self.matured))
            if slot < CAPACITY:
                self.reservoir[slot] = block
                self.admissions += 1
            else:
                self.rejections += 1
            return

        # Signatures have unit length or are zero. Exclude self-similarity.
        signatures = np.stack([stored["signature"] for stored in self.reservoir])
        cosine = signatures @ signatures.T
        np.fill_diagonal(cosine, 0)
        totals = cosine.sum(axis=1)
        redundant = int(self.rng.choice(np.flatnonzero(totals == totals.max())))
        prospective = signatures @ block["signature"]
        prospective[redundant] = 0
        if prospective.sum() < totals[redundant]:
            self.reservoir[redundant] = block
            self.admissions += 1
        else:
            self.rejections += 1

    def observe(self, action, change):
        action = np.asarray(action)[None, :]
        delta = np.asarray(change)[None, :]
        pre = self.hidden.copy()
        if self.replay_method in ("frozen", "slow"):
            super().observe(action[0], delta[0])
            self.index += 1
            return

        row = (pre[0].copy(), action[0].copy(), delta[0].copy(), self.index)
        self.rows.append(row)
        self.rows = self.rows[-BLOCK:]
        recent_start = self.rows[0][3]
        if self.pending is not None and self.pending["end"] <= recent_start:
            self._admit(self.pending)
            self.pending = None

        sequence_actions, sequence_delta, initial = self._sequence(self.rows)
        # A completed block coincides with the current recent window. Its
        # signature uses only that block's loss, before the online update.
        boundary = (self.index + 1) % BLOCK == 0
        if boundary or not self.reservoir:
            _, gradients = self.model.loss_and_gradients(sequence_actions, sequence_delta, initial)
            if boundary:
                self.pending = {
                    "rows": self.rows[:],
                    "end": self.index + 1,
                    "signature": _signature(gradients),
                }
        if self.reservoir:
            retained = self.reservoir[int(self.sample_rng.integers(len(self.reservoir)))]
            replay_actions, replay_delta, replay_initial = self._sequence(retained["rows"])
            _, gradients = self.model.loss_and_gradients(
                np.concatenate((sequence_actions, replay_actions)),
                np.concatenate((sequence_delta, replay_delta)),
                np.concatenate((initial, replay_initial)),
            )
            self.replayed += 1
        self.opt.step(gradients)
        self.hidden = self.model.update_state(pre, action, delta)
        self.index += 1


def _return_life(model, method, seed, source):
    agent = EpisodeReplayAgent(deepcopy(model), method, seed)
    visits = lifetime(agent, seed, standard_bodies(seed))
    return {
        "seed": seed,
        "visits": visits,
        "after": rmse(agent.model, *source),
        "updates": agent.opt.steps if agent.opt is not None else 0,
        "replayed": agent.replayed,
        "admissions": agent.admissions,
        "rejections": agent.rejections,
    }


def measure(init):
    model = fit_condition(init, "single")
    source = samples(init, 3, 32)
    before = rmse(model, *source)
    rows = []
    for method in METHODS:
        returns = [
            _return_life(model, method, seed, source)
            for seed in range(33000 + (init - 260) * 4, 33004 + (init - 260) * 4)
        ]
        arrivals = [
            {"seed": seed, "visits": progression(EpisodeReplayAgent(deepcopy(model), method, seed), seed)}
            for seed in range(33100 + (init - 260) * 4, 33104 + (init - 260) * 4)
        ]
        rows.append(
            {
                "init": init,
                "method": method,
                "parameters": sum(w.size for w in model.weights),
                "before": before,
                "returns": returns,
                "arrivals": arrivals,
            }
        )
    return rows


def main(argv=None):
    parser = arguments(__doc__)
    args = parser.parse_args(argv)
    run(
        args,
        [(init,) for init in INITS],
        measure,
        flatten=True,
        methods=METHODS,
        route=ROUTE,
        arrival_count=6,
        blocks=CAPACITY,
        block_steps=BLOCK,
    )


if __name__ == "__main__":
    main()
