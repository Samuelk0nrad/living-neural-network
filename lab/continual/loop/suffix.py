"""Change one command, then replay the same seven commands.

The original AF forecasts describe the first affected 40 ms interval. The
later pilots compare one and eight intervals starting when the command is
issued, even if a delayed motor means all first-interval outcomes must tie.
Closed-loop adaptation is outside this test. Only the evaluator sees forks.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from . import archive, cohort, exercises
from .compute import move
from .confidence import CHECKS
from .config import CONDITIONED, RETURN_SPANS
from .imagine import PathStream

KEY = "af3072"
SOURCE = "b6f94cb11981614acf7ed2b1a2c481f75ca0a0d5238560e3c4fd8da2c017236e"
SEEDS = tuple(range(312700, 312716))
PATHS = 3
LENGTH = 250
HORIZONS = (1, 2, 4, 8)
WINDOW = max(HORIZONS)
PRICE = 0.25
FOLLOWUP = dict(zip(("as3072", "at3072", "au3072", "av3072"), RETURN_SPANS, strict=True))


def alternatives(agent, delay):
    """Force all paths on a private copy, regardless of the live requests."""
    branch = deepcopy(agent, {id(agent.net): agent.net})
    branch.project(np.ones_like(branch.active))  # The first command is already sent.
    commands = branch.branch_commands().copy()
    if delay:
        # Forecast three describes the effect of command two in this case.
        branch.project(np.ones_like(branch.active))
    return commands, branch.predict()[1]


def replay(worlds, command, suffix):
    """Run one branch without changing the saved state or the continuation."""
    copies = deepcopy(worlds)
    rewards = [move(copies, command, 2)]
    rewards.extend(move(copies, action, 2) for action in suffix)
    return np.stack(rewards, axis=-1)


def visit(net, body, seeds, delay, *, checks=CHECKS, length=LENGTH, clock=None):
    """Record a native trajectory before replaying any alternative."""
    checks = tuple(checks)
    if delay not in archive.DELAYS or not checks or checks != tuple(sorted(set(checks))):
        raise ValueError("Invalid motor lag or unordered checks")
    if checks[0] < 0 or 2 * checks[-1] + 1 + int(delay > 0) + WINDOW > 2 * length:
        raise ValueError("Invalid motor lag or incomplete continuation")
    worlds = [motion_check.body(body, s) for s in seeds]
    stream = PathStream(
        net,
        len(worlds[0].observation),
        worlds[0].motors,
        seeds,
        paths=PATHS,
        extra=2 if clock is None else 3,
        price=PRICE,
        conditioned=clock in CONDITIONED,
    )
    pending = np.zeros_like(stream.agent.u)
    feedback = np.zeros(len(seeds))
    snapshots, predicted, proposed, sent, rewards, budget = [], [], [], [], [], []
    for t in range(length):
        first = stream.start(np.stack([w.observation for w in worlds]), feedback)
        if t in checks:
            commands, estimate = alternatives(stream.agent, delay if clock is None else 0)
            proposed.append(commands)
            predicted.append(estimate)
        early = move(worlds, pending if delay else first, 2)
        if t in checks and not delay:
            snapshots.append(deepcopy(worlds))
        second = stream.middle(np.stack([w.observation for w in worlds]), early)
        late = move(worlds, first if delay else second, 2)
        if t in checks and delay:
            snapshots.append(deepcopy(worlds))
        pending = second
        _, feedback = stream.complete(late)
        budget.append(stream.before)
        sent.extend((first, second))
        rewards.extend((early, late))

    actual, baseline = [], []
    for t, state, candidates in zip(checks, snapshots, proposed, strict=True):
        # Vary the second issued command. With lag it hits the body one
        # interval later, but the next seven *issued* commands stay the same.
        index = 2 * t + 1
        start = index + int(delay > 0)
        suffix = sent[index + 1 : index + WINDOW]
        control = replay(state, sent[index], suffix)
        if not np.array_equal(control, np.stack(rewards[start : start + WINDOW], axis=-1)):
            raise ValueError("Baseline replay diverged from the native trajectory")
        group = np.stack([replay(state, u, suffix) for u in candidates.swapaxes(0, 1)], axis=1)
        if delay and clock is not None:
            # Insert the common pre-effect interval at issue time. Do not
            # let the evaluator's knowledge of lag change prediction depth.
            first = rewards[index][:, None]
            control = np.concatenate((first, control[:, :-1]), axis=1)
            group = np.concatenate(
                (np.broadcast_to(first[:, :, None], group.shape[:-1] + (1,)), group[..., :-1]), axis=-1
            )
        baseline.append(control)
        actual.append(group)
    return np.stack(predicted), np.stack(actual), np.stack(baseline), np.stack(budget)


def metadata(key=KEY, source=SOURCE):
    extra = {}
    if key != KEY:
        extra = {"clock": FOLLOWUP[key], "target": RETURN_SPANS[FOLLOWUP[key]], "origin": "issued"}
    return dict(
        key=key,
        source=source,
        bodies=MAIN,
        delays=archive.DELAYS,
        seeds=SEEDS,
        checks=CHECKS,
        length=LENGTH,
        paths=PATHS,
        price=PRICE,
        horizons=HORIZONS,
        interval_ms=40,
        changed_command=2,
        continuation="native-open-loop",
        **extra,
    )


def validate(data, key=KEY, source=SOURCE):
    if any(not np.array_equal(data.get(k), v) for k, v in metadata(key, source).items()):
        raise ValueError("Changed AF checkpoint, visits, timing or continuation")
    axes = (len(MAIN), len(archive.DELAYS))
    cases = (*axes, len(CHECKS), len(SEEDS))
    shapes = {
        "predicted": (*cases, PATHS),
        "actual": (*cases, PATHS, WINDOW),
        "baseline": (*cases, WINDOW),
        "budget": (*axes, LENGTH, len(SEEDS), PATHS),
    }
    for k, shape in shapes.items():
        a = data.get(k)
        kinds = "iu" if k == "budget" else "f"
        if a is None or a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k} measurements")
        if k in ("actual", "baseline") and (abs(a) > 1.00001).any():
            raise ValueError("Invalid physical rewards")
        if k == "budget" and ((a < 0).any() or (a > (2 if key == KEY else 3)).any()):
            raise ValueError("Invalid path budget")
    if key != KEY and not np.all(data["actual"][:, 1, ..., 0] == data["baseline"][:, 1, ..., 0, None]):
        raise ValueError("An unexecuted command affected delayed rewards")


def compare(predicted, actual):
    """Pairwise sign accuracy, half credit for predicted ties. Omit true ties."""
    i, j = np.triu_indices(PATHS, 1)
    estimate = predicted[..., i] - predicted[..., j]
    gap = actual[..., i] - actual[..., j]
    keep = abs(gap) > 1e-8
    hits = 0.5 + 0.5 * np.sign(estimate[keep] * gap[keep])
    span = np.ptp(actual, axis=-1)
    return {
        "cases": span.size,
        "mean_range": float(span.mean()),
        "median_range": float(np.median(span)),
        "above_01": int((span > 0.01).sum()),
        "pairs": hits.size,
        "accuracy": float(hits.mean()) if hits.size else None,
        "weighted_accuracy": float(np.average(hits, weights=abs(gap[keep]))) if hits.size else None,
    }


def summary(path, key=KEY, source=SOURCE):
    """Read and validate a saved archive without requiring model files or training."""
    with np.load(path, allow_pickle=False) as data:
        validate(data, key, source)
        predicted, actual = data["predicted"], data["actual"]
    return [
        dict(delay=d, steps=n, **compare(predicted[:, j], actual[:, j, ..., :n].mean(-1)))
        for j, d in enumerate(archive.DELAYS)
        for n in HORIZONS
    ]


def trial(job):
    root, key, body, delay = job
    net, meta = exercises.model(key, root)
    if key != KEY and meta["recipe"]["clock"] != FOLLOWUP[key]:
        raise ValueError("Unexpected return study checkpoint")
    return visit(net, body, SEEDS, delay, clock=FOLLOWUP.get(key))


def measure(root, out, jobs, key=KEY):
    if jobs < 1:
        raise ValueError("Need at least one worker")
    source = archive.digest(exercises.checkpoint(key, root))
    if key == KEY and source != SOURCE:
        raise ValueError("Expected the original AF3072 pilot checkpoint")
    tasks = product((root,), (key,), MAIN, archive.DELAYS)
    with ProcessPoolExecutor(jobs) as pool:
        groups = zip(*pool.map(trial, tasks), strict=True)
    data = metadata(key, source)
    for name, group in zip(("predicted", "actual", "baseline", "budget"), groups, strict=True):
        data[name] = np.stack(group).reshape(len(MAIN), len(archive.DELAYS), *group[0].shape)
    validate(data, key, source)
    archive.output(out, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=cohort.CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--key", choices=(KEY, *FOLLOWUP), default=KEY)
    args = parser.parse_args()
    measure(args.root, args.out, args.jobs, args.key)
    for row in summary(args.out, args.key, archive.digest(exercises.checkpoint(args.key, args.root))):
        print(row)
