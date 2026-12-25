"""Paired motor wiring. Only past commands distinguish the two physical histories."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from . import archive, direction, effects, policy, streaming
from .compute import move
from .rhythm import Rhythm

TAPE = 120477
PULSES = 12
ZEROS = 2
CONDITIONS = ("initial", "silent", "probed")
CHOICES = ("plus", "minus", "matched", "exchanged")
WIRING = (1, -1)
PILOTS = ("w3072", "bo3072", "bx3072", "by3072", "bz3072")
STARTS = tuple(range(336000, 336016))


@dataclass
class _Wired:
    """Keep the sign entirely on the far side of the controller interface."""

    body: object
    sign: int

    @property
    def observation(self):
        return self.body.observation

    def step(self, sent, *, ticks):
        return self.body.step(self.sign * sent, ticks=ticks)


def _tape(starts, motors):
    return np.stack([np.random.default_rng([s, TAPE]).uniform(-1, 1, (PULSES + 1, motors)) for s in starts]).astype(
        np.float32
    )


def _swap(a):
    return np.roll(a, len(a) // 2, axis=0)


def _same(*fields):
    for a in fields:
        if not np.array_equal(a[: len(a) // 2], a[len(a) // 2 :]):
            raise ValueError("Opposite wirings have distinguishable packets")


def _observe(worlds):
    x = np.stack([body.observation for body in worlds])
    _same(x)
    return x


def _release(readers, body, delay, starts, condition, tape):
    """Advance independent physical copies. Reuse exactly the normal packet clock."""
    worlds = [_Wired(motion_check.body(body, s), sign) for sign in WIRING for s in starts]
    sensors, motors = len(worlds[0].observation), worlds[0].body.motors
    drivers = [Rhythm(net, sensors, motors, starts + starts) for net in readers.values()]
    pending = np.zeros((len(worlds), motors), np.float32)
    feedback = np.zeros(len(worlds))
    use = np.ones(len(worlds), bool)
    x = _observe(worlds)

    def force(t):
        if condition != "probed" or t >= PULSES:
            return np.zeros_like(pending)
        return np.concatenate([tape[:, t], -tape[:, t]])

    for t in range(0, 0 if condition == "initial" else PULSES + ZEROS, 2):
        first, second = force(t), force(t + 1)
        for driver in drivers:
            driver.start(x, feedback, requests=use)
            driver.agent.issue(first)
            _same(driver.agent.noise)
        early = move(worlds, pending if delay else first, 2)
        x = _observe(worlds)
        _same(early)
        for driver in drivers:
            driver.middle(x, early)
            driver.agent.issue(second)
        late = move(worlds, first if delay else second, 2)
        x = _observe(worlds)
        _same(late)
        for driver in drivers:
            _, feedback = driver.complete(late)
        pending = second
    if pending.any():
        raise ValueError("The delayed queue was not cleared before release")

    query = np.tile(tape[:, -1], (2, 1))
    committed = []
    for driver in drivers:
        a = driver.agent
        _same(a.u, a.r, feedback, driver.elapsed)
        if a.x is not None:
            _same(a.x)
        # Replay the current update, changing only the incoming recurrent state.
        altered = deepcopy(driver, {id(a.net): a.net})
        altered.agent.h = _swap(a.h)
        memory = abs(a.h - altered.agent.h).mean((1, 2, 3), dtype=float)
        matched = driver.start(x, feedback, requests=use)
        exchanged = altered.start(x, feedback, requests=use)
        _same(a.noise)
        if not np.array_equal(exchanged, _swap(matched)):
            raise ValueError("Swapping memory failed to recover the opposite command")
        forecasts = np.stack([a.forecast(u)[1] - a.r for u in (query, -query)], 1)
        committed.append((memory, forecasts, (query, -query, matched, exchanged)))
    return worlds, drivers, pending, committed


def _coast(worlds, delay, command):
    copies = deepcopy(worlds)
    zero = np.zeros_like(command)
    return np.stack([move(copies, command if t == int(bool(delay)) else zero, 2) for t in range(4)], 1)


def _visit(task):
    readers, body, delay, starts = task
    tape = _tape(starts, motion_check.body(body, starts[0]).motors)
    conditions = []
    for condition in CONDITIONS:
        worlds, drivers, pending, committed = _release(readers, body, delay, starts, condition, tape)
        rows = []
        # The two fixed query trajectories are common to every reader.
        shared = [_coast(worlds, delay, command) for command in committed[0][2][:2]]
        for driver, (memory, forecast, choices) in zip(drivers, committed, strict=True):
            coast = [*shared, *(_coast(worlds, delay, command) for command in choices[2:])]
            # Only replace the issued command. Later decisions use the correct
            # wiring's original memory and the actual command sent on this fork.
            closed = [effects.follow(worlds, driver, delay, pending, command) for command in choices]
            rows.append((memory, choices[2], forecast, np.stack(coast, 1), np.stack(closed, 1)))
        # Each field now has axes reader, start, sign, then its private dimensions.
        conditions.append([np.stack(np.split(np.stack(field), 2, axis=1), 2) for field in zip(*rows, strict=True)])
    return {
        k: np.stack(v, 2)
        for k, v in zip(
            ("memory", "command", "forecast", "coast", "closed"), zip(*conditions, strict=True), strict=True
        )
    }


def _digest(net):
    options = (net.width, bool(net.attention), float(net.change), bool(net.time_feature), net.query)
    h = hashlib.sha256(json.dumps(options).encode())
    for a in net.arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def _metadata(readers, starts, bodies, *, identities=None):
    names, starts, bodies = map(tuple, (readers, starts, bodies))
    if (
        any(not a or len(set(a)) != len(a) for a in (names, bodies, starts))
        or any(not isinstance(k, str) or not k for k in names)
        or any(not isinstance(s, (int, np.integer)) or s < 0 for s in starts)
        or not set(bodies) <= set(archive.BODIES)
    ):
        raise ValueError("Check reader names, bodies and starts")
    if identities is None:
        identities = tuple(_digest(readers[k]) for k in names)
    if len(identities) != len(names) or any(
        not isinstance(s, str) or len(s) != 64 or set(s) - set("0123456789abcdef") for s in identities
    ):
        raise ValueError("Check wiring reader identities")
    return {
        "readers": names,
        "identities": identities,
        "bodies": bodies,
        "starts": starts,
        "delays": archive.DELAYS,
        "motors": [motion_check.body(b, starts[0]).motors for b in bodies],
        "conditions": CONDITIONS,
        "signs": WIRING,
        "choices": CHOICES,
        "tape": TAPE,
        "pulses": PULSES,
        "zeros": ZEROS,
    }


def collect(readers, starts, jobs=1, *, bodies=streaming.MAIN):
    """Evaluate every reader at both motor delays without touching files or training state."""
    if jobs < 1:
        raise ValueError("Use a positive number of workers")
    meta = _metadata(readers, starts, bodies)
    tasks = [(readers, b, d, meta["starts"]) for b, d in product(meta["bodies"], archive.DELAYS)]
    if jobs == 1:
        rows = list(map(_visit, tasks))
    else:
        with ProcessPoolExecutor(min(jobs, len(tasks))) as pool:
            rows = list(pool.map(_visit, tasks))
    data = {k: np.asarray(v) for k, v in meta.items()}
    width = max(meta["motors"])

    def padded(x):
        return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])])

    data["stimulus"] = np.stack([padded(_tape(meta["starts"], m)) for m in meta["motors"]])
    for field in rows[0]:
        values = [padded(row[field]) if field == "command" else row[field] for row in rows]
        data[field] = np.stack(values, 1).reshape(
            len(readers), len(meta["bodies"]), len(archive.DELAYS), *values[0].shape[1:]
        )
    _validate(data, meta)
    return data


def validate(data, readers, starts, *, bodies=streaming.MAIN):
    """Check all arrays, including reader order, weights, clock and physical pairing."""
    _validate(data, _metadata(readers, starts, bodies))


def _validate(data, meta):
    n, b, d, s = map(len, (meta["readers"], meta["bodies"], meta["delays"], meta["starts"]))
    lead = (n, b, d, s, len(CONDITIONS), 2)
    width = max(meta["motors"])
    shapes = {
        "stimulus": (b, s, PULSES + 1, width),
        "memory": lead,
        "command": (*lead, width),
        "forecast": (*lead, 2),
        "coast": (*lead, len(CHOICES), 4),
        "closed": (*lead, len(CHOICES), 4),
    }
    if (
        set(data) != meta.keys() | shapes.keys()
        or any(data[k].dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items())
        or any(
            data[k].shape != shape
            or data[k].dtype != (np.float32 if k in ("stimulus", "command", "forecast") else np.float64)
            or not np.isfinite(data[k]).all()
            for k, shape in shapes.items()
        )
        or any(np.abs(data[k]).max() > 1 for k in ("command", "coast", "closed"))
        or (data["memory"] < 0).any()
        or (data["memory"] > 2.00001).any()
    ):
        raise ValueError("Invalid paired wiring measurements")
    for j, motors in enumerate(meta["motors"]):
        if (
            data["command"][:, j, ..., motors:].any()
            or data["stimulus"][j, ..., motors:].any()
            or not np.array_equal(data["stimulus"][j, ..., :motors], _tape(meta["starts"], motors))
        ):
            raise ValueError("Different forced command tape or motor count")
    if (
        not np.array_equal(data["memory"][..., 0], data["memory"][..., 1])
        or data["memory"][..., :2, :].any()
        or any(not np.array_equal(data[k][..., :2, 0, :], data[k][..., :2, 1, :]) for k in ("command", "forecast"))
    ):
        raise ValueError("A controller distinguished wirings without identifying experience")
    coast, closed = data["coast"], data["closed"]
    if (
        not np.array_equal(coast[..., 0, :2, :], coast[..., 1, 1::-1, :])
        or not np.all(coast[..., :2, :] == coast[:1, ..., :2, :])
        or any(not np.array_equal(a[..., :2, :, 2, :], a[..., :2, :, 3, :]) for a in (coast, closed))
    ):
        raise ValueError("Fixed pulses or matched negative controls disagree")
    for j, lag in enumerate(archive.DELAYS):
        common = 1 + int(bool(lag))
        if not np.array_equal(coast[:, :, j, ..., :common], closed[:, :, j, ..., :common]):
            raise ValueError("A revision changed an earlier physical outcome")
        first = coast[:, :, j, ..., 0]
        if lag and not np.all(first == first[:1, ..., :1, :1]):
            raise ValueError("A command affected reward before the delayed motor acted")


def _scores(prediction, values, bodies, alignment):
    gap = values[..., 0] - values[..., 1]
    flips = gap[..., 0] * gap[..., 1] < 0
    strict = np.all(prediction * gap > 0, -1)
    gain = values[..., 2] - values[..., 3]
    without = {}
    if len(bodies) > 1:
        for i, body in enumerate(bodies):
            keep = np.arange(len(bodies)) != i
            without[body] = direction._order(prediction[keep], gap[keep])["weighted"]
    return {
        "matched": float(values[..., 2].mean()),
        "exchanged": float(values[..., 3].mean()),
        "gain": float(gain.mean()),
        "order": direction._order(prediction, gap),
        "alignment": direction._order(alignment, gap)["weighted"],
        "flip_count": int(flips.sum()),
        "predicted_flips": int((prediction[..., 0] * prediction[..., 1] < 0).sum()),
        "both": float(strict[flips].mean()) if flips.any() else None,
        "by_body": dict(zip(bodies, gain.mean((1, 2)).tolist(), strict=True)),
        "without": without,
    }


def summary(data, starts, *, bodies=streaming.MAIN):
    """Summarize within each physical pair. Call validate with the actual readers to verify weights."""
    meta = _metadata(data["readers"].tolist(), starts, bodies, identities=data["identities"].tolist())
    _validate(data, meta)
    result = {}
    for i, name in enumerate(meta["readers"]):
        result[name] = {}
        for j, lag in enumerate(archive.DELAYS):
            row = result[name][str(lag)] = {}
            for t, condition in enumerate(CONDITIONS):
                pick = (i, slice(None), j, slice(None), t)
                forecast, command = data["forecast"][pick].astype(float), data["command"][pick].astype(float)
                prediction = forecast[..., 0] - forecast[..., 1]
                # Offline proxy for information present in the immediate
                # command. The near pulse (v or -v) has the larger dot product.
                pulse = data["stimulus"][:, :, -1, None, :].astype(float)
                alignment = (command * pulse).sum(-1)
                distance = abs(command[..., 0, :] - command[..., 1, :]).sum(-1) / data["motors"][:, None]
                row[condition] = {
                    "memory_gap": float(data["memory"][pick].mean()),
                    "command_gap": float(distance.mean()),
                    "first": _scores(prediction, data["coast"][pick][..., 0], meta["bodies"], alignment),
                    **{
                        k: _scores(prediction, data[k][pick].mean(-1), meta["bodies"], alignment)
                        for k in ("coast", "closed")
                    },
                }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", nargs=2, action="append", required=True, metavar=("NAME", "FILE"))
    p.add_argument("--starts", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(dict(a.reader)) != len(a.reader) or a.out.exists():
        p.error("Use unique reader names and a new output file")
    archive.output(a.out, **collect({k: policy.load(path)[0] for k, path in a.reader}, a.starts, a.jobs))
