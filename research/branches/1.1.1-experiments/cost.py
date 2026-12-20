"""One worker. Time just brain.step on matched lives, excluding the simulator."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lab.brains import load
from lab.life import live
from lab.suite import LIVES
from lab.worlds import DT


class Timer:
    def __init__(self, core):
        self.core = core
        self.cpu_ms = []

    def step(self, *args):
        t = time.process_time_ns()
        commands = self.core.step(*args)
        self.cpu_ms.append((time.process_time_ns() - t) / 1e6)
        return commands

    def __getattr__(self, key):
        return getattr(self.core, key)


def cost(spec, name, seed, seconds):
    timed = Timer(load(spec)(seed))
    record = live(LIVES[name].scaled(seconds / 1200), seed, brain=timed)
    assert not record.error and not record.faults
    cpu = np.array(timed.cpu_ms)
    settled = cpu[round(10 / DT):]
    return dict(spec=spec, life=name, seed=seed, seconds=seconds, ticks=len(cpu),
                mean=float(cpu.mean()), median=float(np.median(cpu)), p95=float(np.quantile(cpu, .95)),
                after_10s=float(settled.mean()), active=record.stats.get("echo", 0.))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("specs", nargs="*", default=["steady", "echo"])
    args = p.parse_args()
    if args.seconds <= 10:
        p.error("Use more than 10 seconds")
    if args.out and args.out.exists():
        p.error(f"{args.out} already exists")
    for life in ("arm", "rough_arm", "rough_drone", "rough_cartpole"):
        for spec in args.specs:
            result = cost(spec, life, args.seed, args.seconds)
            if args.out:
                with args.out.open("a") as f:
                    print(json.dumps(result), file=f)
            print(json.dumps(result), flush=True)
