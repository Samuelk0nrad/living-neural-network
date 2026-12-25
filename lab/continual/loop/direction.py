"""Evaluation only. Can a reader distinguish small changes to W's issued command?"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import motion_check
from . import archive, confidence, effects, streaming
from .compute import move
from .rhythm import Rhythm

STARTS = tuple(range(328000, 328016))
STEP = 0.1
TAPE = 120457


def commands(first, starts, cycle):
    """Axes are life, command (original, plus, minus), motor. Never consume a controller draw."""
    if first.ndim != 2 or len(starts) != len(first):
        raise ValueError("Provide one motor vector for each start")
    signs = np.stack([np.random.default_rng([s, cycle, TAPE]).integers(2, size=first.shape[1]) for s in starts])
    delta = (2 * signs - 1).astype(np.float32) * STEP
    return np.stack((first, np.clip(first + delta, -1, 1), np.clip(first - delta, -1, 1)), axis=1)


def _visit(task):
    readers, actor, body, delay, starts, checks, length, propose = task
    worlds = [motion_check.body(body, s) for s in starts]
    agents = {k: Rhythm(w, len(worlds[0].observation), worlds[0].motors, starts) for k, w in readers.items()}
    driver = agents[actor]
    peers = [v for k, v in agents.items() if k != actor]
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(starts))
    full = np.ones(len(starts), bool)
    proposals, forecasts, traces, actual = [], [], [], []
    for t in range(length):
        x = np.stack([w.observation for w in worlds])
        first = driver.start(x, feedback, requests=full)
        for peer in peers:
            peer.start(x, feedback, requests=full)
            peer.agent.issue(first)
        if t in checks:
            choices = propose(first, starts, t)
            proposals.append(choices)
            # Commit every forecast on the same history before any private outcome exists.
            forecasts.append(
                np.stack(
                    [
                        np.stack([v.agent.forecast(u)[1] - v.agent.r for u in choices.swapaxes(0, 1)], axis=1)
                        for v in agents.values()
                    ]
                )
            )
            traces.append(
                np.stack([effects.follow(worlds, driver, delay, pending, u) for u in choices.swapaxes(0, 1)], axis=1)
            )
        early = move(worlds, pending if delay else first, 2)
        x = np.stack([w.observation for w in worlds])
        second = driver.middle(x, early)
        for peer in peers:
            peer.middle(x, early)
            peer.agent.issue(second)
        late = move(worlds, first if delay else second, 2)
        _, feedback = driver.complete(late)
        for peer in peers:
            peer.complete(late)
        pending = second
        actual.extend((early, late))
    return np.stack(proposals, 1), np.stack(forecasts, 2), np.stack(traces, 1), np.stack(actual, 1)


def _metadata(keys, actor, *, bodies=streaming.MAIN, starts=STARTS, checks=confidence.CHECKS, length=250):
    keys, bodies, starts, checks = map(tuple, (keys, bodies, starts, checks))
    if (
        actor not in keys
        or any(not isinstance(k, str) or not k for k in keys)
        or any(not a or len(set(a)) != len(a) for a in (keys, bodies, starts, checks))
        or not set(bodies) <= set(streaming.MAIN)
        or any(not isinstance(i, (int, np.integer)) or i < 0 for i in (*starts, *checks, length))
        or tuple(sorted(checks)) != checks
        or checks[-1] + 2 > length
    ):
        raise ValueError("Check readers, starts, bodies and time for four events after every command")
    return {
        "readers": keys,
        "actor": actor,
        "bodies": bodies,
        "delays": archive.DELAYS,
        "starts": starts,
        "checks": checks,
        "motors": [motion_check.body(b, starts[0]).motors for b in bodies],
        "length": length,
        "step": STEP,
        "tape": TAPE,
        "choices": ("original", "plus", "minus"),
    }


def collect(readers, jobs, *, actor="w3072", **study):
    """Run a common physical tape for all readers. Only the actor can move the bodies."""
    return _collect(readers, jobs, _metadata(readers, actor, **study), commands)


def _collect(readers, jobs, meta, propose):
    """Share the physical clock and original-action checks across command interventions."""
    if jobs < 1:
        raise ValueError("Use a positive number of workers")
    tasks = [
        (readers, meta["actor"], b, d, meta["starts"], meta["checks"], meta["length"], propose)
        for b, d in product(meta["bodies"], archive.DELAYS)
    ]
    if jobs == 1:
        rows = list(map(_visit, tasks))
    else:
        with ProcessPoolExecutor(min(jobs, len(tasks))) as pool:
            rows = list(pool.map(_visit, tasks))
    data = {k: np.asarray(v) for k, v in meta.items()}
    # Pad only the stored command array. No padded coordinate enters the controller.
    width = max(meta["motors"])
    arrays = list(zip(*rows, strict=True))
    arrays[0] = [np.pad(a, [(0, 0)] * 3 + [(0, width - a.shape[-1])]) for a in arrays[0]]
    for k, values in zip(("commands", "forecast", "trace", "actual"), arrays, strict=True):
        data[k] = np.stack(values).reshape(len(meta["bodies"]), len(archive.DELAYS), *values[0].shape)
    data["forecast"] = np.moveaxis(data["forecast"], 2, 0)
    _validate(data, meta, propose)
    return data


def validate(data, reader_keys, *, actor="w3072", **study):
    _validate(data, _metadata(reader_keys, actor, **study), commands)


def _validate(data, meta, propose):
    lead = (len(meta["bodies"]), len(archive.DELAYS), len(meta["starts"]))
    query = (*lead, len(meta["checks"]), len(meta["choices"]))
    shapes = {
        "commands": (*query, max(meta["motors"])),
        "forecast": (len(meta["readers"]), *query),
        "trace": (*query, 4),
        "actual": (*lead, 2 * meta["length"]),
    }
    if (
        set(data) != meta.keys() | shapes.keys()
        or any(data[k].dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items())
        or any(
            data[k].shape != shape
            or data[k].dtype != (np.float32 if k in ("commands", "forecast") else np.float64)
            or not np.isfinite(data[k]).all()
            for k, shape in shapes.items()
        )
        or any(np.abs(data[k]).max() > 1 for k in ("commands", "trace", "actual"))
    ):
        raise ValueError("Mismatched direction study, invalid rewards or forecasts")
    for b, motors in enumerate(meta["motors"]):
        proposals = data["commands"][b]
        if proposals[..., motors:].any():
            raise ValueError("Unexpected motor coordinates")
        for d, (j, t) in product(range(len(archive.DELAYS)), enumerate(meta["checks"])):
            row = proposals[d, :, j, :, :motors]
            if not np.array_equal(row, propose(row[:, 0], meta["starts"], t)):
                raise ValueError("The changes do not match the independent direction tape")
    actual = np.stack([data["actual"][..., 2 * t : 2 * t + 4] for t in meta["checks"]], axis=-2)
    if not np.array_equal(data["trace"][..., 0, :], actual):
        raise ValueError("The unchanged command did not reproduce the original visit")
    delayed = data["trace"][:, archive.DELAYS.index(40), ..., 0]
    if not np.all(delayed == delayed[..., :1]):
        raise ValueError("An intervention affected the reward before the delayed motor acted")


def _order(estimate, truth):
    nonzero = truth != 0
    error = estimate - truth
    credit = (0.5 + 0.5 * np.sign(estimate) * np.sign(truth))[nonzero]
    return {
        "count": int(nonzero.sum()),
        "pairs": truth.size,
        "ties": int((~nonzero).sum()),
        "forecast_ties": int((estimate == 0).sum()),
        "accuracy": float(credit.mean()) if credit.size else None,
        "weighted": float(np.average(credit, weights=abs(truth[nonzero]))) if credit.size else None,
        "mae": float(abs(error).mean()),
        "bias": float(error.mean()),
        "zero_mae": float(abs(truth).mean()),
    }


def metrics(forecast, score):
    """A tie in the predicted direction splits its credit and reward evenly."""
    if forecast.shape != score.shape or score.shape[-1] != 3:
        raise ValueError("Align the original, positive and negative commands")
    estimate = forecast[..., 1] - forecast[..., 2]
    truth = score[..., 1] - score[..., 2]
    random = score[..., 1:].mean(-1)
    own = score[..., 0]
    best = score[..., 1:].max(-1)
    gain = 0.5 * np.sign(estimate) * truth
    return {
        "order": _order(estimate, truth),
        "choice": effects.choice(forecast, score),
        "vs_w": _order(forecast[..., 1:] - forecast[..., :1], score[..., 1:] - score[..., :1]),
        "gain_random": float(gain.mean()),
        "gain_w": float((random + gain - own).mean()),
        "best_w": float((best - own).mean()),
        "best_random": float((best - random).mean()),
        "random_w": float((random - own).mean()),
        "neither": float((best <= own).mean()),
    }


def summary(data, **study):
    keys = data["readers"].tolist()
    validate(data, keys, actor=str(data["actor"]), **study)
    result = {k: {} for k in keys}
    for d, delay in enumerate(archive.DELAYS):
        separation, clipped = [], []
        for c, m in zip(data["commands"][:, d], data["motors"], strict=True):
            separation.append(abs(c[..., 1, :m] - c[..., 2, :m]).mean(dtype=float))
            clipped.append((abs(c[..., 0, :m]) + STEP > 1).mean())
        for reader, name in enumerate(keys):
            row = result[name][str(delay)] = {}
            for ms in effects.TIMES:
                score = data["trace"][:, d, ..., : ms // 40].mean(-1)
                row[str(ms)] = dict(
                    **metrics(data["forecast"][reader, :, d].astype(float), score),
                    separation=float(np.mean(separation)),
                    clipped=float(np.mean(clipped)),
                )
    return result
