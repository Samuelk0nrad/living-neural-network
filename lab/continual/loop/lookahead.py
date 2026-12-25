"""Does a later forecast change an earlier action in the appropriate direction?

Two private worlds have the same first action, first 40 ms of physical motion,
reading and feedback. Starting on the *next* action, one reverses its motors.
At that point the best alternative can differ. The experimental input contains
only centered differences between later predicted rewards. We never inject
these values into the acting agent. This probes use of information, not the
ability to predict an unannounced reversal.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from . import archive, cohort, exercises, policy
from .compute import move
from .confidence import CHECKS
from .config import GROUNDED
from .imagine import Futures

FIELDS = (
    "paths",
    "different_winners",
    "range",
    "forecast_range",
    "command_difference",
    "toward",
    "truth",
    "crossed",
    "native",
    "sham_error",
    "advantage",
    "native_minus_rotated",
    "rotation_distance",
)
MODES = ("requested", "forced")
START = 308000


def winner_contrast(motors, active, truth, other):
    """Compare disjoint winning sets, giving tied commands equal weight."""

    def winners(scores):
        chosen = active & (scores == np.where(active, scores, -np.inf).max(1, keepdims=True))
        mean = (motors * chosen[..., None]).sum(1) / np.maximum(1, chosen.sum(1, keepdims=True))
        return chosen, mean

    w1, m1 = winners(truth)
    w2, m2 = winners(other)
    distinct = (active.sum(1) >= 2) & ~(w1 & w2).any(1)
    return distinct, np.where(distinct[:, None], m1 - m2, 0.0)


def intervene(branch, worlds, observation, early, plan, *, flip=-1):
    """Measure an intervention after one projection and before the next.

    Only paths which spend a second call can act on its input. Center all
    comparisons on those paths, preserving the network's mean prediction.
    """
    branch = deepcopy(branch, {id(branch.net): branch.net})
    if not branch.prefix or plan.shape != branch.active.shape or not np.isin(plan, [0, 1, 2]).all():
        raise ValueError("Expected grounded paths with up to two extra calls")
    branch.project(plan >= 1)
    active = plan >= 2
    count = active.sum(1)
    valid = count >= 2
    motors = branch.branch_commands()
    y = branch.out.reshape(*active.shape, branch.sensors, branch.u.shape[1], -1)
    predicted = branch.predict()[1].astype(float)

    def score(cmd):
        return move(deepcopy(worlds), cmd, 2)

    truth, other = [np.stack([score(sign * u) for u in motors.swapaxes(0, 1)], 1) for sign in (1, flip)]

    def center(d):
        return np.where(active, d - (d * active).sum(1, keepdims=True) / np.maximum(1, count[:, None]), 0.0)

    def spread(d):
        return np.ptp(center(d), axis=1)

    def command(delta=None):
        a = deepcopy(branch, {id(branch.net): branch.net})
        output = a.out.reshape(y.shape)
        if delta is not None:
            output[..., 2] += np.asarray(5 * delta, np.float32)[:, :, None, None]
        a.project(active)
        a.update(observation, early, slice(None), elapsed=0.5)
        return a.issue()

    pos = command(center(truth - predicted))
    neg = command(center(other - predicted))
    native = command()
    sham = command(center(predicted - predicted))
    # Rotate only the active later forecasts, leaving inactive paths untouched.
    order = np.broadcast_to(np.arange(active.shape[1]), active.shape)
    idx = np.argsort(~active, axis=1, kind="stable")
    forward = np.take_along_axis(idx, (order + 1) % np.maximum(1, count[:, None]), axis=1)
    rotated = predicted.copy()
    np.put_along_axis(rotated, idx, np.take_along_axis(predicted, forward, axis=1), axis=1)
    control = command(center(rotated - predicted))
    distinct, direction = winner_contrast(motors, active, truth, other)
    aligned = ((pos - neg) * direction).sum(-1) / np.maximum(np.linalg.norm(direction, axis=-1), 1e-12)
    proper = 0.5 * (score(pos) + score(flip * neg))
    wrong = 0.5 * (score(neg) + score(flip * pos))
    scores = score(native)
    result = np.stack(
        (
            count,
            distinct,
            0.5 * (spread(truth) + spread(other)),
            spread(predicted),
            np.abs(pos - neg).mean(1),
            aligned,
            proper,
            wrong,
            scores,
            np.abs(native - sham).max(1),
            proper - wrong,
            scores - score(control),
            np.abs(native - control).mean(1),
        ),
        -1,
    )
    if np.any(result[:, 9]) or np.any(result[~valid, 4]) or np.any(result[~valid, 10]):
        raise ValueError("A sham intervention changed behavior")
    return result, native


def probe(net, body, seeds, *, continuous=False, checks=CHECKS, paths=3):
    worlds = [motion_check.body(body, s) for s in seeds]
    agent = Futures(net, len(worlds[0].observation), worlds[0].motors, seeds, paths, prefix=True)
    feedback = np.zeros(len(seeds))
    rows = []

    def think():
        for _ in range(2):
            agent.project()
            if not agent.active.any():
                break

    for t in range(checks[-1] + 1):
        x = np.stack([w.observation for w in worlds])
        agent.receive(x, feedback, elapsed=0.5 if t else 1.0, price=0.25)
        first = agent.issue()
        if t in checks:
            copy = deepcopy(agent, {id(agent.net): net})
        think()
        early = move(worlds, first, 2)
        obs = np.stack([w.observation for w in worlds])
        agent.update(obs, early, slice(None), elapsed=0.5)
        second = agent.issue()
        if t in checks:
            requested, command = intervene(copy, worlds, obs, early, agent.spent)
            if not np.array_equal(command, second):
                raise ValueError("The unmodified audit did not reproduce the acting controller")
            forced, _ = intervene(copy, worlds, obs, early, np.full_like(agent.spent, 2))
            rows.append(np.stack((requested, forced)))
        if continuous:
            think()
        feedback = move(worlds, second, 2)
    return np.stack(rows, 2)


def task(job):
    path, body, seeds = job
    net, meta = policy.load(path)
    cfg = meta["recipe"]
    if cfg["clock"] not in GROUNDED or cfg["depth"] != 3:
        raise ValueError("Requires a shared first action and two possible extra calls")
    return probe(net, body, seeds, continuous=cfg["clock"] == "continuous", paths=cfg["fork"])


def measure(key, root, out, jobs, count=16):
    path = exercises.checkpoint(key, root)
    seeds = range(START, START + count)
    tasks = list(product((path,), MAIN, (seeds,)))
    with ProcessPoolExecutor(jobs) as pool:
        x = np.stack(list(pool.map(task, tasks)), axis=1)
    archive.output(
        out,
        values=x,
        fields=FIELDS,
        checks=CHECKS,
        bodies=MAIN,
        seeds=list(seeds),
        modes=MODES,
        key=key,
        source=archive.digest(path),
    )
    for mode, data in zip(MODES, x, strict=True):
        changed = data[..., 1] > 0
        print(
            key, mode, "of", changed.size, "compared", int((data[..., 0] >= 2).sum()), "different", int(changed.sum())
        )
        if changed.any():
            r = data[changed]
            print(dict(zip(FIELDS, r.mean(0).round(9).tolist(), strict=True)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--root", type=Path, default=cohort.CACHE)
    p.add_argument("--out", type=Path, default=cohort.CACHE)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--n", type=int, default=16)
    args = p.parse_args()
    for key in args.keys:
        measure(key, args.root, args.out / f"{key}-later.npz", args.jobs, args.n)
