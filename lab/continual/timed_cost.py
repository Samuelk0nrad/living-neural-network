"""Combine shorter decisions with a generated-world penalty for unreliable forecasts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import command_interval, interval_training, screen, selection
from . import command_scale as scale
from .data import SHAPES
from .worlds import FAMILIES

DATA = Path(__file__).resolve().parents[2] / "research" / "round-6" / "data"
CALIBRATION = "p0.001"
TIMES = (4, 5)
RULE = "relJoint-5"
GRID = np.r_[0, np.geomspace(1e-3, 1e9, 49)]
TARGETS = (2, 3, 4, 5)
PSEUDO = np.array([0, 1, 2, 4, 8, 16, 32, 64])


def prior():
    """Only reuse the scalar calibration fixed by the earlier generated-world study."""
    source = json.loads((DATA / "scale-selection.json").read_text())
    weights = source["coefficients"]
    if source["calibration"] != CALIBRATION or len(weights) != scale.width(RULE):
        raise ValueError("Archived score scale or vector size changed")
    if weights[0] != 1 or any(weights[1:-1]) or not np.isfinite(weights[-1]) or weights[-1] > 0:
        raise ValueError("Expected the archived relative joint error penalty")
    return -weights[-1]


def coefficients(cost):
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("A command cost must be finite and nonnegative")
    weights = np.zeros(scale.width(RULE))
    weights[0], weights[-1] = 1, -cost
    return weights


def train(init, ticks):
    screen.seeds(init)
    if ticks not in TIMES:
        raise ValueError("Use the development timing pair")
    net, updates = interval_training.fit(init, (ticks,))
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    return selection.configure(net, CALIBRATION)


def quality(features, rewards):
    """Sum generated branch returns by penalty and horizon, without padding shorter menus."""
    if features.ndim != 3 or features.shape[2] != scale.width(RULE) or rewards.shape != (*features.shape[:2], 5):
        raise ValueError("Expected aligned relative cost features and five rewards per candidate")
    scores = features[:, :, :1] - features[:, :, -1:] * GRID
    winners = scores.argmax(axis=1)
    return np.stack([np.take_along_axis(rewards[:, :, :h].mean(axis=-1), winners, axis=1).sum(axis=0) for h in TARGETS])


def shrink_quality(features, rewards, count):
    """For each five-step cost, compare adding error-free pseudo-observations to both averages."""
    seen = np.repeat(scale.PREFIXES, count)
    if len(seen) != len(features):
        raise ValueError("Expected one contiguous group per generated prefix")
    # The zero-cost feature at t=0 is unchanged for every shrinkage.
    adjusted = seen[:, None] / np.maximum(seen[:, None] + PSEUDO, 1)
    factor = adjusted[:, None, :] ** 2 * GRID[None, :, None]
    score = features[:, :, 0, None, None] - features[:, :, -1, None, None] * factor[:, None]
    winners = score.argmax(axis=1)
    return rewards.mean(axis=2)[np.arange(len(features))[:, None, None], winners].sum(axis=0)


def calibration_data(model, init):
    """Use both menu phases equally since every measured prefix has even length."""
    screen.seeds(init)
    results, shrunk = [], []
    for phase, pairs in enumerate(((9, 10), (10, 9))):
        for i, j in product(range(len(SHAPES)), range(len(FAMILIES))):
            x, y = scale.collect(model, init, i, j, scale.COUNT // 2, scale.STREAM + phase, ticks=4, pairs=pairs)
            results.append(quality(x, y))
            shrunk.append(shrink_quality(x, y, scale.COUNT // 2))
    return np.sum(results, axis=0), np.sum(shrunk, axis=0)


def calibrate(groups):
    """One coefficient per horizon, pooled over all three fits and all generated families."""
    if len(groups) != len(screen.INITS):
        raise ValueError("Expected one generated calibration per development fit")
    summed = np.sum(groups, axis=0)
    if summed.shape != (len(TARGETS), len(GRID)) or not np.isfinite(summed).all():
        raise ValueError("Invalid generated reward grid")
    return {f"fit-{h}": float(GRID[row.argmax()]) for h, row in zip(TARGETS, summed, strict=True)}


def visit(model, body, seed, ticks, cost=None, pseudo=0):
    """Use the original interval menus and real observations only, with a frozen network."""
    if ticks not in TIMES:
        raise ValueError("Use four or five ticks")
    if type(pseudo) is not int or pseudo < 0 or (pseudo and cost is None):
        raise ValueError("Shrinkage requires a cost and a nonnegative integer count")
    mode = "budget" if ticks == 4 else "fixed"
    if cost is None:
        return command_interval.visit(model, body, seed, ticks, mode)
    agent = scale.ScaleAgent(model, seed, RULE, coefficients(cost))
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    initial_crashes = body.crashes
    rewards = []
    count = 0
    for menu in command_interval.proposals(seed, body.motors, ticks, mode):
        if pseudo:
            n = len(rewards)
            agent.correction[-1] = -cost * (n / (n + pseudo)) ** 2
        command = agent.choose(before, menu, horizon=2)
        reward = body.step(command, ticks=ticks)
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        rewards.append(reward)
        count += len(menu)
    scores = np.repeat(rewards, ticks)
    duration = command_interval.DURATION
    return {
        "mean": float(np.mean(rewards)),
        "early": float(scores[: duration // 4].mean()),
        "late": float(scores[duration // 2 :].mean()),
        "crashes": body.crashes - initial_crashes,
        "decisions": len(rewards),
        "proposals": count,
    }


def evaluate(model, init, ticks, cost, pseudo=0):
    return [
        {"body": name, "seed": seed, **visit(model, screen.body(name, seed), seed, ticks, cost, pseudo)}
        for name, seed in product(screen.BODIES, screen.seeds(init))
    ]


def _map(pool, method, jobs):
    if pool is None:
        return [method(*job) for job in jobs]
    tasks = [pool.submit(method, *job) for job in jobs]
    return [task.result() for task in tasks]


def conditions(costs, shrinkage):
    settings = {name: (cost, 0) for name, cost in costs.items()}
    for name, pseudo in shrinkage.items():
        settings[f"shrink-{name}"] = costs[name], pseudo
    return settings


def shrink_calibration(costs, tables):
    """Keep the original and refitted five-step coefficients fixed while estimating sample weights."""
    if len(tables) != len(screen.INITS):
        raise ValueError("Expected one generated calibration per development fit")
    totals = np.sum(tables, axis=0)
    if totals.shape != (len(GRID), len(PSEUDO)) or not np.isfinite(totals).all():
        raise ValueError("Invalid generated shrinkage grid")
    result = {}
    for name in ("published", "fit-5"):
        (index,) = np.flatnonzero(GRID == costs[name])
        result[name] = int(PSEUDO[totals[index].argmax()])
    return result


def study(pool, models=None):
    keys = list(product(screen.INITS, TIMES))
    if models is None:
        models = dict(zip(keys, _map(pool, train, keys), strict=True))
    groups, tables = zip(*_map(pool, calibration_data, [(models[i, 4], i) for i in screen.INITS]), strict=True)
    costs = {"greedy": None, "published": prior(), **calibrate(groups)}
    shrinkage = shrink_calibration(costs, tables)
    # Reuse exact duplicates in the generated grid. Never pool different model fits.
    settings = dict.fromkeys(conditions(costs, shrinkage).values())
    jobs = [(i, t, cost, pseudo) for i, t in keys for cost, pseudo in settings]
    scores = _map(pool, evaluate, [(models[i, t], i, t, cost, pseudo) for i, t, cost, pseudo in jobs])
    records = [
        {"init": i, "ticks": t, "cost": cost, "pseudo": pseudo, "trials": rows}
        for (i, t, cost, pseudo), rows in zip(jobs, scores, strict=True)
    ]
    return {
        "numpy": np.__version__,
        "inits": list(screen.INITS),
        "bodies": list(screen.BODIES),
        "steps": command_interval.DURATION,
        "dt": DT,
        "updates": 8192,
        "calibration": CALIBRATION,
        "costs": costs,
        "shrinkage": shrinkage,
        "runs": records,
    }


def encode(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()


def compare_references(data):
    """Compare every baseline field and the earlier 100 ms cost outcomes against development archives."""
    fast = json.loads((DATA / "interval-training.json").read_text())["runs"]
    ordinary = json.loads((DATA / "command-interval.json").read_text())["runs"]
    penalized = json.loads((DATA / "scale-middle.json").read_text())["runs"]
    for init in screen.INITS:

        def find(rows, init=init, **filters):
            matches = [
                row["trials"]
                for row in rows
                if row["init"] == init and all(row.get(key) == value for key, value in filters.items())
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one trial block for {init} and {filters}")
            return matches[0]

        anchors = {
            4: find(fast, training=[4], ticks=4, mode="budget"),
            5: find(ordinary, ticks=5, mode="fixed"),
        }
        for ticks, expected in anchors.items():
            if encode(find(data["runs"], ticks=ticks, cost=None)) != encode(expected):
                raise ValueError(f"Changed unpenalized outcomes for {init}, {ticks} ticks")
        observed = find(data["runs"], ticks=5, cost=data["costs"]["published"], pseudo=0)
        expected = find(penalized, rule=RULE)
        for a, b in zip(observed, expected, strict=True):
            if any(a[k] != b[k] for k in ("body", "seed", "mean", "crashes")):
                raise ValueError(f"Changed 100 ms reference cost outcomes for {init}")
            # The prior cost report averages once per command. Here each
            # reward is repeated for each physics tick before slicing.
            if any(abs(a[k] - b[k]) > 4 * np.finfo(float).eps for k in ("early", "late")):
                raise ValueError(f"Changed 100 ms partial windows for {init}")


def summarize(data):
    """Pool equal-duration lives. Report scores and matched wins within each timing condition."""
    trials = {}
    settings = conditions(data["costs"], data["shrinkage"])
    for row in data["runs"]:
        group = trials.setdefault((row["ticks"], row["cost"], row["pseudo"]), {})
        for trial in row["trials"]:
            key = row["init"], trial["body"], trial["seed"]
            if key in group:
                raise ValueError("Duplicate visit in timing study")
            group[key] = trial
    for (ticks, cost, pseudo), group in trials.items():
        base = trials[ticks, None, 0]
        if group.keys() != base.keys():
            raise ValueError("The paired visits must cover identical cases")

        def describe(keys, group=group, base=base):
            means = [group[k]["mean"] for k in keys]
            changes = [group[k]["mean"] - base[k]["mean"] for k in keys]
            return {
                "n": len(keys),
                "mean": float(np.mean(means)),
                "gain": float(np.mean(changes)),
                "wins": sum(change > 0 for change in changes),
                "crashes": sum(group[k]["crashes"] for k in keys),
            }

        yield {
            "ticks": ticks,
            "rules": [key for key, value in settings.items() if value == (cost, pseudo)],
            "cost": cost,
            "pseudo": pseudo,
            **describe(list(group)),
            "bodies": {name: describe([k for k in group if k[1] == name]) for name in data["bodies"]},
            "fits": {i: describe([k for k in group if k[0] == i]) for i in data["inits"]},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DATA / "timed-cost.json")
    parser.add_argument("--check", action="store_true", help="Repeat the experiment and compare all bytes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.jobs == 1:
        data = study(None)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            data = study(executor)
    compare_references(data)
    blob = encode(data)
    if args.check:
        if blob != args.output.read_bytes():
            raise SystemExit("Results differ from the stored run")
        print("Reproduced all", len(blob), "bytes")
    else:
        args.output.write_bytes(blob)
