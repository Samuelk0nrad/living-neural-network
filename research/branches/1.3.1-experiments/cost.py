"""Measure the layer's CPU time separately from the inner planner's CPU time.

    PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        uv run python research/branches/1.3.1-experiments/cost.py pilot 0 1

One process, one thread. Time the entire brain step and the inner call inside
it. Their difference includes the wrapper overhead. Show elapsed wall time
separately because it also includes any time the process waited to run.
"""
import os
import sys
import time
from importlib import import_module

import numpy as np

from lab.life import live
from lab.suite import LIVES


def timed(call, samples):
    def invoke(*args):
        start = time.process_time_ns()
        result = call(*args)
        samples.append(time.process_time_ns() - start)
        return result

    return invoke


def describe(name, times):
    print(f"  {name} CPU ms/tick: mean {times.mean():.4f}, median {np.median(times):.4f}, "
          f"p99 {np.percentile(times, 99):.4f}, max {times.max():.4f}")


def measure(life_name, seed, scale, name):
    layer = import_module(f"lab.brains.{name}").BRAIN(seed)
    outer, inner = [], []
    layer.inner.step = timed(layer.inner.step, inner)
    layer.step = timed(layer.step, outer)
    start = time.perf_counter()
    rec = live(LIVES[life_name].scaled(scale), seed, layer)
    elapsed = time.perf_counter() - start
    if rec.error or rec.faults:
        raise RuntimeError(rec.error or f"{rec.faults} command faults")
    if len(outer) != len(inner) or len(outer) != len(rec.valence):
        raise AssertionError("each tick must call both the layer and the inner brain once")
    print(f"{name} on {life_name} seed {seed} scale {scale}: {len(outer)} ticks, "
          f"elapsed including world and scheduler {elapsed / len(outer) * 1000:.3f} ms/tick")
    o, i = np.asarray(outer) * 1e-6, np.asarray(inner) * 1e-6
    describe("layer + inner", o)
    describe("inner", i)
    describe("layer only", o - i)
    print(f"  active share {layer.stats()['reflex_engaged_share']:.4f}, "
          f"layer ticks over 1 ms {int(np.sum(o - i > 1))}")


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.getenv(key) != "1":
            raise ValueError(f"set {key}=1 for the CPU timing run")
    measure(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "reflex2")
