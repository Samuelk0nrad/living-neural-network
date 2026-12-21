"""Train the centered motion model with measured or predicted second-step history."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import balanced, demo
from .context import examples
from .core import advance, train
from .data import LENGTH, SHAPES, datasets
from .generalize import Baseline, make_body
from .goals import shifted_examples
from .lifetime import STEPS, schedule, visit_body
from .polar import PolarArm
from .rover import Rover
from .run import arguments, run
from .wired import PUBLIC

INITS = range(320, 326)
BODIES = ("polar", *PUBLIC, "rover")
EPISODES = 4096
PASSES = 8
BATCH = 64
LIVES = 4


def pairs(observations, actions, rewards, history):
    """Keep adjacent transitions together when shuffling, never joining episodes."""
    if actions.shape[1] % 2:
        raise ValueError("Training episodes must split into complete pairs")
    rows = examples(observations, actions, rewards, history)
    return tuple(x.reshape(-1, 2, *x.shape[1:]) for x in rows)


def _flatten(x):
    return x.reshape(-1, *x.shape[2:])


class PairLoss:
    """The training loss changes. The model and the real control policy stay the same."""

    def __init__(self, model, case):
        if case not in ("teacher", "path"):
            raise ValueError("Choose teacher or path")
        self.model, self.weights, self.case = model, model.weights, case

    def loss_and_gradients(self, packed, actions, target):
        if any(x.shape[:2] != (len(actions), 2) for x in (packed, actions, target)):
            raise ValueError("Expected pairs of inputs, commands and measured outcomes")
        if self.case == "teacher":
            return self.model.loss_and_gradients(_flatten(packed), _flatten(actions), _flatten(target))

        motors = actions.shape[-1]
        split = motors + target.shape[-1] - 1
        past = packed[:, 0, :-1, :split]
        now = packed[:, 0, -1, motors:split]
        memory = packed[:, 0, :-1, split:]
        dynamics = self.model.dynamics
        valid = memory[..., -1]
        first, cache1 = dynamics._forward(past, actions[:, 0], valid=valid)
        updated = advance(past, actions[:, 0], SCALE * first)
        next_valid = np.concatenate((valid[:, 1:], np.ones_like(valid[:, :1])), axis=1)
        second, cache2 = dynamics._forward(updated, actions[:, 1], valid=next_valid)

        # Score the two endpoints equally in a single batch. Both use the same
        # measured prefix. The second row's recorded history is never read.
        predicted = np.stack((first, first + second), axis=1)
        measured = np.cumsum(target[..., :-1], axis=1)
        loss, grad, readout = self.model._endpoint_loss(
            past.repeat(2, axis=0),
            now.repeat(2, axis=0),
            memory.repeat(2, axis=0),
            _flatten(predicted),
            _flatten(measured),
            target[..., -1].reshape(-1),
        )

        # The second endpoint depends on the first displacement directly and
        # through the predicted sensor frame appended to the dynamics history.
        g1, g2 = grad[::2], grad[1::2]
        weights2, state = dynamics._backward(cache2, g2, with_history=True)
        through_history = state[:, -1, motors:] * (np.abs(first) < 4)
        weights1 = dynamics._backward(cache1, g1 + g2 + through_history)
        return loss, [a + b for a, b in zip(weights1, weights2, strict=True)] + readout


def fit(init, *, episodes=EPISODES, epochs=PASSES):
    if episodes * LENGTH % (len(SHAPES) * 2 * BATCH):
        raise ValueError("The study requires complete batches in every shape")
    data = datasets(init, episodes, shapes=SHAPES, prepare=shifted_examples(pairs, init))
    models = {}
    for case in ("teacher", "path"):
        model = balanced.BalancedProbe(init, "motion", True)
        steps = train(PairLoss(model, case), data, init, epochs=epochs, batch=BATCH)
        models[case] = model
    return models, steps


def reference(body, seed, random):
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    commands = [(random, action, proposals) for _, action, proposals in draws]
    return visit_body(Baseline(), body, commands, horizon=2, reward=True, last_reward=0)[0]


def trial(models, name, seed):
    if name == "polar":
        body = PolarArm(seed)
    elif name == "rover":
        body = Rover(seed)
    else:
        body = make_body(name, seed)
    return {
        "body": name,
        "seed": seed,
        **{case: balanced.visit(model, deepcopy(body), seed) for case, model in models.items()},
        "neutral": reference(deepcopy(body), seed, False),
        "random": reference(deepcopy(body), seed, True),
    }


def measure(init, archive=None, teacher_archive=None):
    models, steps = fit(init)
    if init == INITS.start:
        if archive is not None:
            demo.save(models["path"], archive)
        if teacher_archive is not None:
            demo.save(models["teacher"], teacher_archive)
    start = 42000 + (init - INITS.start) * LIVES
    return {
        "init": init,
        "parameters": sum(w.size for w in models["path"].weights),
        "updates": steps,
        "trials": [trial(models, name, seed) for name, seed in product(BODIES, range(start, start + LIVES))],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archive", type=Path, help="Save the two-step model from initialization 320")
    parser.add_argument("--teacher-archive", type=Path, help="Save the paired one-step model from initialization 320")
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.archive, args.teacher_archive) if p is not None]
    if len(set(outputs)) != len(outputs):
        parser.error("Use a separate file for each output")
    run(
        args,
        [(i, args.archive, args.teacher_archive) for i in INITS],
        measure,
        episodes=EPISODES,
        epochs=PASSES,
        shapes=SHAPES,
        bodies=BODIES,
        pairs_per_batch=BATCH,
    )
