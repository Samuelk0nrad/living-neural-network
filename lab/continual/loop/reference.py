"""Age-, wiring- and delay-matched controls using the original CPU checkouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import command_interval, motion_check, proposal_sampling, timing_check
from ..proposals import spec

CASES = ("rank", "fit460", "idle")


def control(case, fit, name, delay, seed):
    if case in ("rank", "rank40"):
        agent = spec.rank(fit)[0].make_agent(seed)
    elif case == "fit460":
        from ...watch.experiment import MODELS

        agent = MODELS["candidate"].load("frozen", seed)
    elif case == "idle":
        agent = None
    else:
        raise ValueError(f"Unknown control {case}")
    body = motion_check.body(name, seed)
    short = case == "rank40"
    if delay not in (0, 40):
        raise ValueError("This comparator supports 0 or 40 ms delay")
    pending = np.zeros(body.motors)
    if delay and not short:
        body = timing_check.Delay(body, delay // 20)
    before = np.append(body.observation, 0.0)
    if agent is not None:
        agent.connect(len(before), body.motors)
    rewards, power = [], []
    ticks = 2 if short else 4
    total = 0
    for raw in command_interval.proposals(seed, body.motors, ticks, "budget"):
        menu = proposal_sampling.transform(raw, "radius-square")
        total += len(menu)
        u = agent.choose(before, menu, horizon=2) if agent is not None else np.zeros(body.motors)
        reward = body.step(pending if short and delay else u, ticks=ticks)
        pending = u.copy()
        after = np.append(body.observation, reward)
        if agent is not None:
            agent.observe(u, after - before, before=before)
        before = after
        rewards.append(reward)
        power.append(np.square(u).mean())
    if len(rewards) * ticks != 1000 or total != 5000:
        raise ValueError("Incomplete visit")
    r = np.repeat(rewards, ticks)
    return [r.mean(), r[:250].mean(), r[500:].mean(), body.crashes, np.mean(power)]


def one(args):
    return control(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--start", type=int, default=300100)
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.n)
    tasks = [
        (k, 1020 + i % 12, b, d, seed)
        for k, b, d in product(CASES, spec.BODIES, (0, 40))
        for i, seed in enumerate(seeds)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        mat = np.array(list(pool.map(one, tasks, chunksize=2))).reshape(len(CASES), len(spec.BODIES), 2, args.n, 5)
    np.savez_compressed(args.out, values=mat, seeds=list(seeds), cases=CASES)
    for k, body in zip(CASES, mat, strict=True):
        print(k, body[:7, ..., 0].mean(), body[..., 0].mean((1, 2)), body[..., 3].mean((1, 2)))


if __name__ == "__main__":
    main()
