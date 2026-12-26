"""Measure motor effects on anonymous sensors using matched 40 ms simulator forks."""

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from . import archive, cohort, policy
from .compute import move

BODIES = ("arm", "polar", "arm3", "tracker", "rover", "tanks")
HISTORY = (0, 2, 4, 8, 16, 32, 64)
STARTS = tuple(range(2202000, 2202064))
FITS = (1240, 1241, 1242)
REST = 2
AMPLITUDE = 0.7
CASES = ("fresh", "rewired")


def queries(m):
    """Neutral, positive single motors, negative singles and every simultaneous sign pattern."""
    basis = np.eye(m)
    corners = list(product((-1, 1), repeat=m))
    return (AMPLITUDE * np.vstack((np.zeros(m), basis, -basis, corners))).astype(np.float32)


def coupling(name, seed):
    """Map external motor wires to the two already anonymized actuator inputs."""
    if name != "arm3":
        return np.eye(2, dtype=np.float32)
    # A redundant drive contributes opposite commands to the two actuators.
    # Randomize which wire is shared and the polarity of all three.
    matrix = 0.5 * np.array([[1, 0], [0, 1], [1, -1]], np.float32)
    rng = np.random.default_rng([seed, 220211])
    return matrix[rng.permutation(3)] * rng.choice([-1, 1], (3, 1)).astype(np.float32)


def old_wiring(m, seed):
    """No motor keeps its index. The transpose restores the original physical input."""
    rng = np.random.default_rng([seed, 220212])
    order = np.roll(np.arange(m), rng.integers(1, m))
    return np.eye(m, dtype=np.float32)[order] * rng.choice([-1, 1], (m, 1)).astype(np.float32)


def apply(commands, mapping):
    return np.einsum("...bm,bmn->...bn", commands, mapping)


def setup(name, seeds):
    if name not in BODIES or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use a supported body and unique starts")
    worlds = [motion_check.body("arm" if name == "arm3" else name, s) for s in seeds]
    return worlds, np.stack([coupling(name, s) for s in seeds])


@dataclass
class History:
    x: np.ndarray
    reward: np.ndarray
    sent: np.ndarray
    noise: np.ndarray

    def suffix(self, n, previous=None):
        """Cut the history or transform earlier commands only. Keep the final two coasts."""
        cut = len(self.sent) - REST - n
        if n < 0 or cut < 0:
            raise ValueError("Invalid history length")
        if previous is None:
            return History(self.x[cut:], self.reward[cut:], self.sent[cut:], self.noise[cut:])
        sent = self.sent.copy()
        sent[:cut] = apply(self.sent[:cut], previous)
        if not np.array_equal(apply(sent[:cut], previous.swapaxes(1, 2)), self.sent[:cut]):
            raise ValueError("Old commands fail to reconstruct the same physical trajectory")
        return History(self.x, self.reward, sent, self.noise)


def trajectory(name, seeds, length):
    """Run a single independently excited physical trajectory per start."""
    worlds, mapping = setup(name, seeds)
    m = mapping.shape[1]
    command = np.stack([np.random.default_rng([s, 220213]).uniform(-1, 1, (length, m)) for s in seeds], 1)
    sent = np.pad(command.astype(np.float32), ((0, REST), (0, 0), (0, 0)))
    # Full-rate Rhythm draws once per pair of packets. Keep the same final draw
    # when a reader starts late, even if it has no context from earlier pairs.
    noise = np.stack([np.random.default_rng([s, 121311]).uniform(-1, 1, (len(sent) // 2 + 1, m)) for s in seeds], 1)
    x = [np.stack([b.observation for b in worlds])]
    reward = [np.zeros(len(seeds))]
    for u in apply(sent, mapping):
        reward.append(move(worlds, u, 2))
        x.append(np.stack([b.observation for b in worlds]))
    tape = History(np.array(x), np.array(reward), sent, np.repeat(noise.astype(np.float32), 2, axis=0)[:-1])
    return worlds, mapping, tape


def predict(net, seeds, tape, commands):
    """Replay the issued motor record. Commit all forecasts before simulating any query."""
    reader = policy.Stream(net, tape.x.shape[-1], tape.sent.shape[-1], seeds)
    for t, (x, r, noise) in enumerate(zip(tape.x, tape.reward, tape.noise, strict=True)):
        reader.receive(x, r, elapsed=0.5 if t else 1.0, price=0.25, noise=noise)
        if t < len(tape.sent):
            reader.issue(tape.sent[t])
    forecast = np.stack([reader.forecast(np.broadcast_to(q, reader.u.shape))[0] for q in commands], 1)
    return forecast.astype(float) - forecast[:, :1].astype(float)


def linear(tape, commands):
    """Offline ridge regression of each sensor increment on its own lag and all motors."""
    dx = np.diff(tape.x.astype(np.float32).astype(float), axis=0).transpose(1, 2, 0)
    lag = np.pad(dx[..., :-1], ((0, 0), (0, 0), (1, 0)))
    lag -= lag.mean(-1, keepdims=True)
    lag /= np.maximum(1e-12, np.sqrt(np.mean(lag**2, axis=-1, keepdims=True)))
    u = tape.sent.transpose(1, 0, 2).astype(float)
    inputs = np.broadcast_to((u - u.mean(1, keepdims=True))[:, None], (*dx.shape, u.shape[-1]))
    a = np.concatenate((inputs, lag[..., None]), axis=-1)
    at = a.swapaxes(-1, -2)
    beta = np.linalg.solve(at @ a + 0.1 * np.eye(a.shape[-1]), at @ (dx - dx.mean(-1, keepdims=True))[..., None])
    return commands @ beta[..., :-1, 0].swapaxes(-1, -2)


def forks(worlds, mapping, commands):
    """No prior action or query changes a later fork. Retain the native sensor precision."""
    packets = []
    for q in commands:
        copies = deepcopy(worlds)
        move(copies, apply(np.broadcast_to(q, mapping.shape[:2]), mapping), 2)
        packets.append(np.stack([b.observation for b in copies]))
    return np.stack(packets, 1) - packets[0][:, None]


def collect(name, readers, seeds=STARTS, lengths=HISTORY):
    if (
        not lengths
        or lengths[0] != 0
        or tuple(sorted(set(lengths))) != tuple(lengths)
        or any(n % 2 for n in lengths)
        or not readers
    ):
        raise ValueError("Use readers and even increasing history lengths from zero")
    worlds, mapping, tape = trajectory(name, seeds, lengths[-1])
    m = mapping.shape[1]
    commands = queries(m)
    previous = np.stack([old_wiring(m, s) for s in seeds])
    rows = []
    for wiring in (None, previous):
        estimates = []
        for n in lengths:
            view = tape.suffix(n, wiring)
            values = [predict(net, seeds, view, commands) for net in readers]
            estimates.append(np.stack([*values, linear(view, commands)]))
        rows.append(np.stack(estimates))
    if not np.array_equal(rows[0][-1], rows[1][-1]):
        raise ValueError("Identical full histories gave different forecasts")
    return {
        "body": name,
        "starts": seeds,
        "lengths": lengths,
        "cases": CASES,
        "commands": commands,
        "prediction": np.stack(rows),
        "measured": forks(worlds, mapping, commands),
    }


def acting(name, net, seeds=STARTS, length=64):
    """Follow actual commands with no coasts. Center local queries on the next proposed command."""
    if length <= 0 or length % 2:
        raise ValueError("Complete at least one pair of motor commands")
    worlds, mapping = setup(name, seeds)
    m = mapping.shape[1]
    driver = policy.Stream(net, len(worlds[0].observation), m, seeds)
    x = [np.stack([b.observation for b in worlds])]
    reward = [np.zeros(len(seeds))]
    noise, sent = [], []
    for t in range(length + 1):
        u = driver.receive(
            x[-1], reward[-1], elapsed=0.5 if t else 1.0, price=0.25, noise=driver.noise if t % 2 else None
        )
        noise.append(driver.noise)
        if t < length:
            sent.append(driver.issue())
            reward.append(move(worlds, apply(u, mapping), 2))
            x.append(np.stack([b.observation for b in worlds]))
    tape = History(np.array(x), np.array(reward), np.array(sent), np.array(noise))
    pattern = queries(m)
    local = np.clip(u + 0.1 * np.sign(pattern[:, None]), -1, 1)
    wide = np.broadcast_to(pattern[:, None], local.shape)
    # Each private question is a single 40 ms query. Replaying all inputs must
    # reproduce the predictions from the actual driver before examining either fork.
    coefficients = linear(tape, np.eye(m))
    estimates = []
    for commands in (wide, local):
        y = np.stack([driver.forecast(q)[0] for q in commands], axis=1).astype(float)
        delta = y - y[:, :1]
        if not np.array_equal(delta, predict(net, seeds, tape, commands)):
            raise ValueError("Replayed forecasts differ from the actual controller")
        offset = commands.astype(float) - commands[:1].astype(float)
        estimates.append(np.stack([delta, offset.swapaxes(0, 1) @ coefficients]))
    return {
        "body": name,
        "starts": seeds,
        "lengths": (length,),
        "cases": ("wide", "local"),
        "commands": pattern,
        "proposal": u,
        "prediction": np.stack(estimates)[:, None],
        "measured": np.stack([forks(worlds, mapping, q) for q in (wide, local)]),
    }


def divide(a, b):
    return float(a / b) if b else None


def direction(prediction, measured):
    """Give an exact prediction tie half credit and weight by the physical effect."""
    support = np.abs(measured).sum()
    return divide(0.5 * (support + (np.sign(prediction) * measured).sum()), support)


def scores(prediction, measured):
    p, y = np.asarray(prediction, float), np.asarray(measured, float)
    if p.shape != y.shape or not p.size or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Expected matched finite predictions and measurements")
    pp, yy = np.sum(p * p), np.sum(y * y)
    return {
        "cosine": divide((p * y).sum(), np.sqrt(pp * yy)),
        "scale": divide(np.sqrt(pp), np.sqrt(yy)),
        "skill": divide(yy - np.sum((y - p) ** 2), yy),
        "sign": direction(p, y),
    }


def metrics(prediction, measured, commands):
    m = commands.shape[-1]
    if not np.array_equal(commands, queries(m)) or prediction.shape[1] != len(commands):
        raise ValueError("Changed single-motor or simultaneous commands")
    end = 2 * m + 1
    axes = slice(1, end)
    result = {
        "single": scores(prediction[:, axes], measured[:, axes]),
        "joint": scores(prediction[:, end:], measured[:, end:]),
    }

    def contrast(x):
        return x[:, 1 : m + 1] - x[:, m + 1 : end]

    p, y = contrast(prediction), contrast(measured)
    i, j = np.triu_indices(m, 1)
    result["rank"] = direction(abs(p[:, i]) - abs(p[:, j]), abs(y[:, i]) - abs(y[:, j]))
    # Measure cross-talk separately. A dominant reading can hide weak secondary effects.
    weak = abs(y) < abs(y).max(axis=1, keepdims=True)
    result["secondary_sign"] = direction(p[weak], y[weak])

    def residual(x):
        singles = np.where(commands[end:] > 0, np.arange(m) + 1, np.arange(m) + m + 1)
        return x[:, end:] - x[:, singles].sum(2)

    for label, x in (("physical", measured), ("predicted", prediction)):
        result[label + "_interaction"] = divide(np.linalg.norm(residual(x)), np.linalg.norm(measured[:, end:]))
    return result


def summarize(data, labels):
    measured = np.broadcast_to(data["measured"], data["prediction"][:, 0, 0].shape)
    return {
        case: {
            str(length): {
                label: metrics(p, truth, data["commands"]) for label, p in zip(labels, estimates, strict=True)
            }
            for length, estimates in zip(data["lengths"], rows, strict=True)
        }
        for case, rows, truth in zip(data["cases"], data["prediction"], measured, strict=True)
    }


def sign_gain(data, n=8):
    """Rewired history, n correct pulses versus none. Resample starts, holding trained fits fixed."""
    m = data["commands"].shape[1]
    axes = slice(1, 2 * m + 1)
    truth = data["measured"][:, axes]
    # Keep every selected fit together and exclude the last (linear) control.
    p = data["prediction"][tuple(data["cases"]).index("rewired"), :, :-1, :, axes]
    change = np.sign(p[tuple(data["lengths"]).index(n)]) - np.sign(p[0])
    per_start = 0.5 * (change * truth).sum((2, 3)).mean(0)
    weight = abs(truth).sum((1, 2))
    if not weight.sum():
        return None
    index = np.random.default_rng(2202064).integers(0, len(weight), (10000, len(weight)))
    support = weight[index].sum(1)
    valid = support > 0
    samples = per_start[index].sum(1)[valid] / support[valid]
    low, high = np.quantile(samples, (0.025, 0.975))
    return {"gain": float(per_start.sum() / weight.sum()), "low": float(low), "high": float(high)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--acting", action="store_true", help="Follow one network's own commands, then test local and wide effects"
    )
    parser.add_argument("--fits", nargs="+", type=int, default=FITS, choices=cohort.FITS)
    parser.add_argument("--starts", type=int, default=len(STARTS), choices=range(1, len(STARTS) + 1))
    args = parser.parse_args()
    if len(set(args.fits)) != len(args.fits) or (args.acting and len(args.fits) != 1):
        parser.error("Choose unique fits and only one for --acting")
    paths = [cohort.FOLDER / f"frequency/models/long_changing-{i}.npz" for i in args.fits]
    readers = [policy.load(p)[0] for p in paths]
    labels = [*map(str, args.fits), "linear"]
    result = {}
    for body in BODIES:
        seeds = STARTS[: args.starts]
        data = acting(body, readers[0], seeds) if args.acting else collect(body, readers, seeds)
        archive.output(args.out / f"{body}.npz", **data, labels=labels, sources=[archive.digest(p) for p in paths])
        result[body] = summarize(data, labels)
        if not args.acting:
            result[body]["sign_gain_8"] = sign_gain(data)
        print(body, result[body][data["cases"][0]][str(data["lengths"][-1])][labels[0]], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
