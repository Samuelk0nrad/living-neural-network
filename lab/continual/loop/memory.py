"""Paired cue retention on an unseen spring cable, with motor records clamped."""

import argparse
from pathlib import Path

import numpy as np

from ..worlds import HOLDOUT, Batch
from .policy import Stream, load

GAPS = (1, 2, 4, 8, 16)
FIELDS = ("own", "opposite", "neutral", "difference", "separation", "hidden")


def go(body, commands):
    """Issue a single command and measure the next 320 ms, including release."""
    rewards = [body.step(commands)]
    for _ in range(3):
        rewards.append(body.step(np.zeros_like(commands)))
    return np.mean(rewards, axis=0)


def cue(net, seed, *, count=256, gap=4, depth=1, adaptive=False, price=0.0, interrupt=True):
    """Ask if a brief target cue changes a later appropriate action.

    Opposite cues are presented on the same body. Neither the last command, new
    sensor input, its time difference, nor the random draws can encode the cue
    at the test. The answer cannot rely on re-reading a permanent target offset.
    """
    if gap < 1:
        raise ValueError("Leave a full packet between the cue and the probe")
    rng = np.random.default_rng([seed, 437])
    template = Batch(rng, count, family=HOLDOUT, sensors=4, motors=2, ticks=4)
    indices = np.tile(np.arange(count), 2)
    body = template.fork(indices)
    stream = Stream(net, 4, 2, list(range(seed, seed + count)) * 2)
    feedback = np.zeros(2 * count)
    for _ in range(14):
        issued = stream.step(body.observation, feedback, depth=depth, adaptive=adaptive, price=price)
        feedback = body.step(issued)
    # A matched external displacement while the goal is obscured. Both
    # twins receive the same pulse and have exactly the same motion trace.
    external = np.zeros((gap + 1, 2 * count, 2))
    if interrupt:
        external[1] = rng.uniform(-0.85, 0.85, (count, 2))[indices]
    # Choose the target at cue time. It does not get recomputed after the gap.
    angle = rng.uniform(-np.pi, np.pi, count)
    offset = 0.48 * np.column_stack((np.cos(angle), np.sin(angle)))
    body._goal = body._x[0] + np.concatenate((offset, -offset))
    body._observation = body._read()
    stream.receive(body.observation, feedback, price=price)
    # Keep conditional compute identical on the matched tape. In particular,
    # no extra hidden budget or random-stream position can carry cue identity.
    for _ in range(1, depth):
        stream.revise()
    body.step(stream.issue(external[0]))
    for j in range(1, gap + 1):
        signal = body.observation.copy()
        signal[:, :2] = 0.0
        stream.receive(signal, np.zeros(2 * count), price=price)
        for _ in range(1, depth):
            stream.revise()
        body.step(stream.issue(external[j]))
    probe = body.observation.copy()
    probe[:, :2] = 0.0
    for info in (probe, stream.x, stream.r, stream.u, body._x[0]):
        if not np.array_equal(*np.split(info, 2)):
            raise ValueError("A physical difference reveals the cue")
    previous = stream.h.copy()
    stream.receive(probe, np.zeros(2 * count), price=price)
    for _ in range(1, depth):
        stream.revise()
    action = stream.issue()
    opposite = np.roll(action, count, axis=0)
    actual = go(body.fork(np.arange(2 * count)), action)
    swapped = go(body.fork(np.arange(2 * count)), opposite)
    neutral = go(body.fork(np.arange(2 * count)), np.zeros_like(action))
    fields = (
        actual,
        swapped,
        neutral,
        actual - swapped,
        np.abs(action - opposite).mean(1),
        np.abs(previous - np.roll(previous, count, axis=0)).mean((1, 2, 3)),
    )
    return np.stack(fields, axis=-1).reshape(2, count, -1).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=305000)
    parser.add_argument("--price", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    values = []
    for path in args.paths:
        net, meta = load(path)
        price = (
            args.price if args.price is not None else (0.0 if meta["recipe"].get("clock", "fixed") == "fixed" else 0.25)
        )
        v = np.stack([cue(net, args.seed, count=args.count, gap=g, depth=args.depth, price=price) for g in GAPS])
        print(path, "own minus other", v[:, :, 3].mean(1).round(6), "motor separation", v[:, :, 4].mean(1).round(4))
        values.append(v)
    if args.out:
        np.savez_compressed(args.out, values=values, fields=FIELDS, gaps=GAPS)


if __name__ == "__main__":
    main()
