"""Measure changes in the readings while a controller works, once per 2-second block.

Run from repository root with PYTHONPATH=. and single-threaded BLAS.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np

from lab.brains.belief import Belief
from lab.brains.steady import Steady
from lab.life import live, Life, Phase
from lab.suite import LIVES


class Recorder(Steady):
    def __init__(self, seed):
        super().__init__(seed)
        self.stream = []

    def step(self, senses, valence, dt):
        self.stream.append(self.board.read(senses))
        return super().step(senses, valence, dt)


def task(job):
    name, around, seed, length = job
    brain = Recorder(seed)
    phase = LIVES[name].phases[0]
    life = Life(name, (Phase(phase.world, length / 60, phase.options),))
    rec = live(life, seed, brain=Belief(seed, inner=brain) if around else brain)
    assert not rec.error, rec.error
    raw = np.array(brain.stream)
    report = []
    for z in np.split(raw, len(raw)//100):
        d = np.diff(z, axis=0)
        d1 = np.median(np.abs(d),axis=0)
        d2 = np.median(np.abs(np.diff(d,axis=0)),axis=0)
        # sqrt(6/2) for independent white noise, close to zero for smooth motion
        # and below 1.4 when changes are almost independent from one tick to the next.
        ratio = d2 / (d1 + .0005)
        score = np.mean((d1 > .001) & (ratio > 1.35))
        report.append((d1, ratio, score))
    d1, ratio, score = map(np.array,zip(*report))
    fmt = lambda x: ' '.join(f'{v:.3f}' for v in x)
    return (f"{name:16s} {'belief' if around else 'plain ':6s} s{seed} "
            f"{fmt(score)}\n  size {fmt(np.median(d1,axis=0))}\n  ratio {fmt(np.median(ratio,axis=0))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--seeds", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--seconds", type=int, default=20)
    args = parser.parse_args()
    worlds = ("rough_drone", "rough_arm", "rough_cartpole", "tracker", "cartpole", "arm", "drone", "junk", "blink", "plug_sensor")
    work = [(name, around, seed, args.seconds) for seed in range(args.seeds) for name in worlds for around in [False, True]]
    with ProcessPoolExecutor(args.jobs) as pool:
        for report in pool.map(task,work):
            print(report,flush=True)
