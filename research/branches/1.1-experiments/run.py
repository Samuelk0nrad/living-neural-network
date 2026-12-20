"""Run brain specs through lives, seed by seed, and keep per-seed numbers and diagnostics.

From the repository root:
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/run.py \
    --spec steady --lives arm,tracker --seeds 0,1,2 --scale 0.5 --jobs 2 --out name
Several specs: --spec "a;b;c" (separated by ';'). A spec is `brain:options` as for the
bench, or `@snap:options` for a frozen copy in snaps/ (see README.md). Results go to
results/<name>.json next to this file.

Per seed it keeps the bench metrics and, for diagnosis: the performance per minute, the
share of ticks per minute at a wall (tracker family) or a joint stop (arm), Fable's
"pinned time" (share of ticks at a tracker wall with valence below -0.8) and the norm of
the valence weights once a minute. The wall checks read the world's state; they are
measurements only and never reach the brain.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getcwd())

from lab.bench import _source_stamp, reference  # noqa: E402
from lab.brains import load  # noqa: E402
from lab.life import live  # noqa: E402
from lab.suite import LIVES, Performance, measure  # noqa: E402
from lab.worlds import DT  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


SNAPS = Path(__file__).resolve().parent / "snaps"


def make(spec):
    """`name:opts` from lab/brains, or `@snap:opts` from the frozen copies in snaps/."""
    if not spec.startswith("@"):
        return load(spec)
    import importlib.util
    from ast import literal_eval

    module, _, options = spec[1:].partition(":")
    name = f"lab.brains.{module}"
    if name not in sys.modules:
        found = importlib.util.spec_from_file_location(name, SNAPS / f"{module}.py")
        mod = importlib.util.module_from_spec(found)
        mod.__package__ = "lab.brains"
        sys.modules[name] = mod
        found.loader.exec_module(mod)
    kwargs = {}
    for item in filter(None, options.split(",")):
        key, _, value = item.partition("=")
        kwargs[key] = literal_eval(value)
    cls = sys.modules[name].BRAIN
    return lambda seed: cls(seed=seed, **kwargs)


def job(args):
    spec, life_name, seed, scale, stamp = args
    life = LIVES[life_name].scaled(scale)
    brain = make(spec)(seed)
    minute = round(60 / DT)
    walls = []  # per tick: at a wall / end stop (tracker family, arm)
    pinned = []  # per tick: at a tracker wall with valence below -0.8 (Fable's "pinned time")
    norms = []  # per minute: norm of the valence weights in use

    def watch(tick, world, senses, actions, valence):
        if hasattr(world, "pos") and world.name == "tracker":
            walls.append(bool(np.any(np.abs(world.pos) >= 1.5 - 1e-9)))
            pinned.append(walls[-1] and valence < -0.8)
        elif world.name == "arm":
            from lab.worlds.arm import LIMITS

            walls.append(bool(np.any((world.angles <= LIMITS[:, 0] + 1e-9) | (world.angles >= LIMITS[:, 1] - 1e-9))))
        else:
            walls.append(False)
        if len(pinned) < len(walls):
            pinned.append(False)
        if tick % minute == minute - 1:
            w = getattr(brain, "wv", None)
            if w is None and hasattr(brain, "val"):
                w = brain.val.W[0]
            norms.append(float(np.linalg.norm(w)) if w is not None else 0.0)

    t0 = time.process_time()
    rec = live(life, seed, brain=brain, watch=watch)
    cpu = time.process_time() - t0
    ref = reference(life_name, seed, scale, stamp)
    perf = Performance([rec], [ref])
    metrics = measure(life_name, perf) if not rec.error else None
    curve = perf.curve()
    per_min = [round(float(np.mean(curve[i : i + 6])), 2) for i in range(0, len(curve), 6)]
    w = np.array(walls, dtype=float)
    wall_min = [round(float(w[i : i + minute].mean()), 2) for i in range(0, len(w), minute)]
    q = np.array(pinned, dtype=float)
    pinned_min = [round(float(q[i : i + minute].mean()), 2) for i in range(0, len(q), minute)]
    return dict(spec=spec, life=life_name, seed=seed, metrics=metrics, curve_min=per_min, wall_min=wall_min, pinned_min=pinned_min,
                pinned=float(q.mean()) if len(q) else 0.0,
                norms=norms, ms=cpu / len(rec.valence) * 1000, error=rec.error[-400:], stats=rec.stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--lives", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    specs = [s for s in a.spec.split(";") if s]
    lives = a.lives.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    stamp = _source_stamp()
    work = [(s, life, seed, a.scale, stamp) for s in specs for life in lives for seed in seeds]
    work.sort(key=lambda j: -sum(p.minutes for p in LIVES[j[1]].phases))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{a.out}.json"
    results = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for r in pool.map(job, work, chunksize=1):
            results.append(r)
            path.write_text(json.dumps(dict(scale=a.scale, results=results), indent=1))
            m = r["metrics"]
            ms = "  ".join(f"{k} {v:+.2f}" for k, v in m.items()) if m else "CRASH " + r["error"]
            print(f"[{time.time() - started:5.0f}s] {r['spec']:40s} {r['life']:11s} s{r['seed']}  {ms}  "
                  f"({r['ms']:.2f} ms)", flush=True)
            print(f"        curve/min {r['curve_min']}", flush=True)
            if any(r["wall_min"]):
                print(f"        wall/min  {r['wall_min']}", flush=True)
            print(f"        |wv|/min  {[round(x, 1) for x in r['norms']]}", flush=True)
    summary(results)


def summary(results):
    print("\n=== means over seeds ===")
    by = {}
    for r in results:
        by.setdefault((r["spec"], r["life"]), []).append(r)
    for (spec, life), rs in by.items():
        if any(r["metrics"] is None for r in rs):
            print(f"{spec:40s} {life:11s} CRASHED")
            continue
        keys = rs[0]["metrics"].keys()
        parts = []
        for k in keys:
            vals = [r["metrics"][k] for r in sorted(rs, key=lambda r: r["seed"])]
            parts.append(f"{k} {np.mean(vals):+.2f} [{' '.join(f'{v:+.2f}' for v in vals)}]")
        print(f"{spec:40s} {life:11s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
