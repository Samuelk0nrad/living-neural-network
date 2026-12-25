"""Separate changing preferences from changed mechanics, without privileged policy inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import goals, ring, timed_goals
from ..proposals import spec
from ..worlds import HOLDOUT, Batch
from . import archive, exercises, guards
from .rhythm import Rhythm

MODELS = ("w3072", "bc3072", "bd3072", "be3072")
METHODS = ("rank", *MODELS)
STARTS = tuple(range(318000, 318016))
CABLES = tuple(range(318500, 318508))
WINDOWS = ("before", "first_two", "last_ten")
FEEDBACK = ("true", "previous")
REFERENCE = 1020


class Previous(timed_goals._Reversal):
    """Keep actual scores on the new objective, while reporting the old one."""

    def step(self, action):
        actual = super().step(action)
        if len(self.body.scores) > timed_goals.CUT:
            return float(goals._score(self.body.observation, -self.body.target))
        return actual


def reversal_traces(net, key, seed, family):
    traces = []
    for cls in (timed_goals._Reversal, Previous):
        body = cls(family, seed)
        if key == "rank":
            timed_goals._generated(net, body, seed, 4, transform=guards.transform)
        else:
            guards.generated(net, "full", seed, body)
        traces.append(body.body.scores)
    a = np.asarray(traces)
    half = timed_goals.CUT
    end = half + (4 if key == "rank" else 2)
    if a.shape != (2, 2 * half) or not np.array_equal(a[0, :end], a[1, :end]):
        raise ValueError("Reversal affected a command before its announcement through feedback")
    return a


def windows(a):
    half = timed_goals.CUT
    return np.stack((a[:, :half].mean(1), a[:, half : half + half // 5].mean(1), a[:, half:].mean(1)), 1)


def reversed_feedback(net, key, seed, family):
    return windows(reversal_traces(net, key, seed, family))


def hidden(net, seed, *, count=32, half=250):
    """Match the visible history up to and including the first post-change action."""
    if half < 5 or count < 1:
        raise ValueError("Expected enough observations for a recovery window")
    rng = np.random.default_rng(seed)
    template = Batch(rng, count, family=HOLDOUT, sensors=5, motors=3, ticks=2)
    old, new = rng.uniform(-0.65, 0.65, (2, count, 2))
    seeds = range(seed * 100, seed * 100 + count)
    outcomes = []
    for truthful in (True, False):
        body = template.fork(np.arange(count))
        driver = Rhythm(net, 5, 3, seeds)
        r = np.zeros(count)
        trace = []
        for t in range(half * 2):
            x = body.observation
            u = driver.start(x, r, requests=np.ones(count, bool)) if t % 2 == 0 else driver.middle(x, r)
            body.step(u)
            target = old if t < half else new
            value = goals._score(body.observation, target)
            trace.append(value)
            r = value if truthful else goals._score(body.observation, old)
            if t == half:
                if truthful:
                    state = (driver.agent.h.copy(), u.copy(), body.observation.copy())
                elif any(not np.array_equal(a, b) for a, b in zip(state, (driver.agent.h, u, body.observation))):
                    raise ValueError("Controller or physics diverged before any changed feedback")
        values = np.stack(trace)
        if truthful:
            prefix = values[: half + 1]
        elif not np.array_equal(values[: half + 1], prefix):
            raise ValueError("The two counterfactuals have different starting histories")
        outcomes.append(
            np.stack([values[:half].mean(0), values[half : half + half // 5].mean(0), values[half:].mean(0)], -1)
        )
    return np.stack(outcomes)


def run(job):
    key, root, s, f = job
    net = spec.rank(REFERENCE)[0] if key == "rank" else exercises.model(key, root)[0]
    if f is None:
        return hidden(net, s)
    scores = guards.goals(net, "rank" if key == "rank" else "full", s, f)
    return scores, reversed_feedback(net, key, s, f)


def validate(data, root):
    expected = {
        "methods": METHODS,
        "seeds": STARTS,
        "families": ring.FAMILIES,
        "objectives": guards.GOALS,
        "windows": WINDOWS,
        "cables": CABLES,
        "feedback": FEEDBACK,
        "rank_source": spec.rank(REFERENCE)[1],
        "sources": [archive.digest(exercises.checkpoint(key, root)) for key in MODELS],
    }
    if set(data) != set(expected) | {"scores", "shift", "reversal"} or any(
        not np.array_equal(data[k], v) for k, v in expected.items()
    ):
        raise ValueError("Changed preference experiment metadata")
    scores, shift, reverse = data["scores"], data["shift"], data["reversal"]
    if (
        scores.shape != (len(METHODS), len(STARTS), len(ring.FAMILIES), len(guards.GOALS))
        or shift.shape != (len(MODELS), len(CABLES), len(FEEDBACK), 32, len(WINDOWS))
        or not np.array_equal(shift[:, :, 0, :, 0], shift[:, :, 1, :, 0])
        or reverse.shape != (*scores.shape[:-1], len(FEEDBACK), len(WINDOWS))
        or not np.array_equal(reverse[..., 0, 0], reverse[..., 1, 0])
        or not np.array_equal(reverse[..., 0, -1], scores[..., guards.GOALS.index("reversal")])
        or any(not np.isfinite(a).all() or np.max(abs(a)) > 1.000001 for a in (scores, shift, reverse))
    ):
        raise ValueError("Unexpected preference scores or unmatched starting histories")


def collect(root, dest, jobs):
    tasks = list(product(METHODS, [root], STARTS, ring.FAMILIES))
    cables = list(product(MODELS, [root], CABLES, [None]))
    with ProcessPoolExecutor(jobs) as pool:
        records, shifts = zip(*pool.map(run, tasks), strict=True)
        scores = np.array(records).reshape(len(METHODS), len(STARTS), len(ring.FAMILIES), -1)
        reversal = np.array(shifts).reshape(*scores.shape[:-1], len(FEEDBACK), len(WINDOWS))
        shift = np.stack(list(pool.map(run, cables))).reshape(len(MODELS), len(CABLES), len(FEEDBACK), 32, -1)
    data = {
        "methods": METHODS,
        "seeds": STARTS,
        "families": ring.FAMILIES,
        "objectives": guards.GOALS,
        "windows": WINDOWS,
        "cables": CABLES,
        "feedback": FEEDBACK,
        "rank_source": spec.rank(REFERENCE)[1],
        "sources": [archive.digest(exercises.checkpoint(key, root)) for key in MODELS],
        "scores": scores,
        "shift": shift,
        "reversal": reversal,
    }
    validate(data, root)
    archive.output(dest, **data)


def summarize(data, root):
    validate(data, root)
    values = data["scores"].mean((1, 2))
    feedback = data["shift"].mean((1, 3))

    def paired(names, measures):
        return {
            k: {m: dict(zip(WINDOWS, x.tolist())) for m, x in zip((*FEEDBACK, "difference"), (*row, row[0] - row[1]))}
            for k, row in zip(names, measures)
        }

    return {
        "generated": {k: dict(zip(guards.GOALS, row.tolist())) for k, row in zip(METHODS, values)},
        "reversal": paired(METHODS, data["reversal"].mean((1, 2))),
        "cable": paired(MODELS, feedback),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    collect(a.root, a.out, a.jobs)
