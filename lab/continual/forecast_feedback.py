"""Vary only how the second prediction is trained in the two-step controller."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from ..worlds.base import DT
from . import (
    command_interval,
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    ring,
    screen,
    selection,
    timing_check,
)
from .core import advance
from .run import arguments, run

CASES = ("path", "teacher", "detached")


class SeparateSteps(rank_training.RankLoss):
    """Block both gradient paths from endpoint two back to the first prediction."""

    def __init__(self, model, strength, *, case):
        if case not in ("teacher", "detached"):
            raise ValueError("Expected teacher or detached")
        super().__init__(model, strength)
        self.case = case

    def _anchor(self, first, measured):
        # Return the position offset in model units and the raw history increment.
        return (measured / SCALE, measured) if self.case == "teacher" else (first, SCALE * first)

    def loss_and_gradients(self, packed, actions, target):
        if actions.ndim != 3 or actions.shape[1] != 2 or target.ndim != 4 or target.shape[:3] != (len(actions), 2, 2):
            raise ValueError("Expected two held commands and two endpoints per command")
        motors, sensors = actions.shape[-1], target.shape[-1] - 1
        split = motors + sensors
        past = packed[:, :-1, :split].repeat(2, axis=0)
        command = actions.reshape(-1, motors)
        changes = target[..., :-1].reshape(-1, 2, sensors)
        first, cache1 = self.dynamics._forward(past, command)
        offset, movement = self._anchor(first, changes[:, 0])
        updated = advance(past, command, movement)
        second, cache2 = self.dynamics._forward(updated, command)

        # The reward fit and sensor gains see only the common, pre-command
        # history. Even the teacher gets no first-step reward as an input.
        predicted = np.stack((first, offset + second), axis=1)
        loss, grad, readout = self._endpoint_loss(
            past.repeat(2, axis=0),
            packed[:, -1, motors:split].repeat(4, axis=0),
            packed[:, :-1, split:].repeat(4, axis=0),
            predicted.reshape(-1, sensors),
            changes.cumsum(axis=1).reshape(-1, sensors),
            target[..., -1].reshape(-1),
        )
        # The contrast still couples both rewards. Only the derivative with
        # respect to the first endpoint enters the first dynamics call.
        g1 = self.dynamics._backward(cache1, grad[::2])
        g2 = self.dynamics._backward(cache2, grad[1::2])
        return loss, [a + b for a, b in zip(g1, g2, strict=True)] + readout


def fit(init, case, *, episodes=4096, epochs=8):
    if case not in CASES:
        raise ValueError("Unknown feedback treatment")
    objective = rank_training.RankLoss if case == "path" else partial(SeparateSteps, case=case)
    return latency_training.fit(init, "ends", ticks=4, episodes=episodes, epochs=epochs, objective=objective)


def measure(init, case, directory, reference):
    seeds = latency_selection.seeds(init)
    model, updates = fit(init, case)
    parameters = sum(w.size for w in model.weights)
    if updates != 8192 or parameters != 4058:
        raise ValueError("Unexpected fit budget or model size")
    checked = case == "path" and reference is not None
    if checked:
        old = demo.load(reference / f"ends-4-{init}.npz", centered=True)
        if any(a.tobytes() != b.tobytes() for a, b in zip(model.weights, old.weights, strict=True)):
            raise ValueError(f"Original weights diverged for {init}")
    if directory:
        demo.save(model, directory / f"{case}-{init}.npz")
    stats = control_selection.assess(selection.configure(model, "p0.001"), 4, "radius-square", seeds)
    row = {"init": init, "case": case, "updates": updates, "parameters": parameters, "checked": checked, **stats}
    if directory:
        (directory / f"{case}-{init}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
    means = [np.mean([t["mean"] for t in stats[key]]) for key in ("trials", "delayed")]
    print(f"{case} {init} ordinary {means[0]:+.5f} delayed {means[1]:+.5f}", flush=True)
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, help="Optional output directory for weights and per-fit rows")
    parser.add_argument("--verify-against", type=Path, help="Check original weights against latency-selection archives")
    args = parser.parse_args()
    run(
        args,
        [(i, k, args.archives, args.verify_against) for k, i in product(CASES, selection.INITS)],
        measure,
        cases=CASES,
        inits=selection.INITS,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=timing_check.DELAY,
        ticks=4,
        calibration="p0.001",
        proposals="radius-square",
        training="ends",
        episodes=4096,
        epochs=8,
        contrast=60.0,
    )
