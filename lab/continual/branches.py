"""Train a small dynamics model on alternative actions from learned or simulated continuations."""

from copy import deepcopy
from itertools import product

import numpy as np

from ..transfer.evaluate import rmse
from ..transfer.heldout import SCENARIOS
from .core import advance, train, transitions
from .data import LENGTH
from .ports import PortPredictor
from .run import arguments, run
from .scale import source_panel, test
from .worlds import FAMILIES, Batch, generate

INITS = range(100, 106)
CASES = ("repeat", "longer", "learned_1", "physics_1", "learned_4", "physics_4", "fresh")
EPISODES = 1024
HISTORY = 8
EPOCHS = 8
WIDTH = 48


def stack(blocks):
    return tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True))


def collect(seed, family, count, stream):
    """Keep immutable episode starts so simulation and prediction can branch at the same time."""
    rng = np.random.default_rng([seed, 730, stream, FAMILIES.index(family)])
    start = Batch(rng, count, family=family)
    actions, alternatives = rng.uniform(-1, 1, (2, LENGTH, count, 2))
    return start, actions, alternatives


def base_data(start, actions):
    """Record the ordinary trajectory without any alternative commands."""
    body = deepcopy(start)
    observations = [body.observation]
    for command in actions:
        body.step(command)
        observations.append(body.observation)
    return transitions(np.stack(observations, axis=1), actions.swapaxes(0, 1), HISTORY)


def physical(start, actions, alternatives, depth):
    """Save simulated changes for a private branch at each block of decisions."""
    if depth < 1 or len(actions) % depth or actions.shape != alternatives.shape:
        raise ValueError("Need aligned recorded and alternative commands in complete blocks")
    body = deepcopy(start)
    changes = []
    for t, (command, alternative) in enumerate(zip(actions, alternatives, strict=True)):
        if t % depth == 0:
            branch = deepcopy(body)
        before = branch.observation
        branch.step(alternative)
        changes.append(branch.observation - before)
        body.step(command)
    return np.stack(changes, axis=1)


def branch_data(past, alternatives, depth, *, teacher=None, measured=None):
    """Use a real prefix every depth decisions. In between, use only this branch's state."""
    if (teacher is None) == (measured is None):
        raise ValueError("Choose exactly one source of alternative targets")
    steps, count, motors = alternatives.shape
    if depth < 1 or steps % depth or len(past) != steps * count:
        raise ValueError("Need histories and commands covering complete blocks")
    sensors = past.shape[-1] - motors
    if measured is not None and measured.shape != (count, steps, sensors):
        raise ValueError("Expected physical changes for each wire, command and prefix")
    # Process all equal-length blocks in parallel, in episode-major order.
    history = past.reshape(-1, depth, *past.shape[1:])[:, 0]
    commands = alternatives.swapaxes(0, 1).reshape(-1, depth, motors)
    labels = None if measured is None else measured.reshape(-1, depth, sensors)
    frames, targets = [], []
    for t in range(depth):
        action = commands[:, t]
        delta = teacher.predict(history, action) if teacher is not None else labels[:, t]
        frames.append(history)
        targets.append(delta)
        if t + 1 < depth:
            history = advance(history, action, delta)
    return (
        np.stack(frames, axis=1).reshape(past.shape),
        commands.reshape(-1, motors),
        np.stack(targets, axis=1).reshape(-1, sensors),
    )


def drift(teacher, seed, count=64):
    """Measure cumulative drift by branch length on independent physics and commands."""
    by_family = {}
    for family in FAMILIES:
        start, actions, alternatives = collect(seed, family, count, 1)
        past = base_data(start, actions)[0]
        reality = physical(start, actions, alternatives, 8).reshape(-1, 8, 2).cumsum(axis=1)
        predicted = branch_data(past, alternatives, 8, teacher=teacher)[2].reshape(-1, 8, 2).cumsum(axis=1)
        by_family[family] = {
            str(k): {"error": rmse(predicted[:, k - 1] - reality[:, k - 1]), "still": rmse(reality[:, k - 1])}
            for k in (1, 2, 4, 8)
        }
    return by_family


def alternatives_for(case, base, sources, teacher, seed):
    if case in ("repeat", "longer"):
        return base
    if case == "fresh":
        blocks = []
        for slot, (_, actions, _) in enumerate(sources):
            rng = np.random.default_rng([seed, 731, slot])
            observation, command, _ = generate(rng, actions.shape[1], LENGTH, family=FAMILIES[slot])
            blocks.append(transitions(observation, command, HISTORY))
        return stack(blocks)
    kind, length = case.split("_")
    depth = int(length)
    blocks = []
    for (start, actions, alternatives), past in zip(sources, np.split(base[0], len(sources)), strict=True):
        if kind == "physics":
            measured = physical(start, actions, alternatives, depth)
            block = branch_data(past, alternatives, depth, measured=measured)
        elif kind == "learned":
            block = branch_data(past, alternatives, depth, teacher=teacher)
        else:
            raise ValueError(f"Unknown source {kind}")
        blocks.append(block)
    return stack(blocks)


def fit_students(seed, *, episodes=EPISODES, epochs=EPOCHS):
    if episodes < len(FAMILIES) or episodes % len(FAMILIES):
        raise ValueError("Use a positive balanced mixture across training families")
    sources = [collect(seed, family, episodes // len(FAMILIES), 0) for family in FAMILIES]
    base = stack([base_data(start, actions) for start, actions, _ in sources])
    teacher = PortPredictor(seed + 1_000_000, width=WIDTH)
    teacher_steps = train(teacher, [base], seed + 1_000_000, epochs=2 * epochs)
    students = {}
    for case in CASES:
        model = PortPredictor(seed, width=WIDTH)
        extra = alternatives_for(case, base, sources, teacher, seed)
        data = stack([base, extra])
        steps = train(model, [data], seed, epochs=epochs * (2 if case == "longer" else 1))
        students[case] = model, steps
    return teacher, teacher_steps, students


def measure(init):
    teacher, teacher_steps, students = fit_students(init)
    first = 17000 + (init - INITS.start) * 4
    records = {}
    base_count = EPISODES * LENGTH
    for case, (model, steps) in students.items():
        generated = case.startswith("learned")
        extra = case.startswith("physics") or case == "fresh"
        records[case] = {
            "parameters": sum(w.size for w in model.weights),
            "updates": steps,
            "teacher_updates": teacher_steps if generated else 0,
            "physical": base_count * (1 + extra),
            "predicted": base_count if generated else 0,
            "source": source_panel(model, init),
            "trials": [test(model, name, s) for name, s in product(SCENARIOS, range(first, first + 4))],
        }
    return {"init": init, "drift": drift(teacher, init), "cases": records}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, [(i,) for i in INITS], measure, episodes=EPISODES, epochs=EPOCHS, families=FAMILIES, cases=CASES)
