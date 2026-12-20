"""One hidden motor reversal in a noisy body. No event is sent to the brain."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lab.brains import load
from lab.life import Life, Phase, live
from lab.suite import Performance, segment_means
from lab.worlds import DT

PORTS = {"drone": "stick", "arm": "muscles", "cartpole": "push"}


def test(job):
    spec, name, seed, minutes = job
    flip = (minutes, "flip:" + PORTS[name])
    life = Life("change", (Phase("rough", 2 * minutes, {"body": name}, (flip,)),))
    brain = load(spec)(seed)
    every = round(10 / DT)
    switches = []
    ticks = []

    def watch(t, world, senses, actions, valence):
        ticks.append(int(brain.engaged and brain.motion.prefer_short))
        if (t + 1) % every == 0:
            switches.append(round(sum(ticks) / len(ticks), 4))
            ticks.clear()

    rec = live(life, seed, brain=brain, watch=watch)
    assert not rec.error and not rec.faults, (rec.error, rec.faults)
    # Independent reference per seed and segment, as in run.py.
    ref = {p: segment_means(live(life, seed, policy=p)) for p in ("random", "still", "expert")}
    perf = Performance([rec], [ref])
    return dict(spec=spec, body=name, seed=seed, minutes=minutes,
                before=perf(0, last=1), first=perf(1, first=1), after=perf(1), last=perf(1, last=1),
                curve=perf.curve(), short=switches, stats=rec.stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", nargs="+")
    p.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--seeds", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--minutes", type=float, default=4.)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    done = set()
    if args.out and args.out.exists():
        if not args.resume:
            p.error(f"{args.out} already exists. Use --resume only with unchanged code and settings")
        for r in map(json.loads, args.out.read_text().splitlines()):
            assert r["minutes"] == args.minutes
            done.add((r["spec"], r["body"], r["seed"]))
    work = [(spec, name, seed, args.minutes)
            for spec in args.specs for seed in range(args.seeds) for name in PORTS
            if (spec, name, seed) not in done]
    with ProcessPoolExecutor(args.jobs) as pool:
        for fut in as_completed([pool.submit(test, job) for job in work]):
            result = fut.result()
            if args.out:
                with args.out.open("a") as f:
                    print(json.dumps(result), file=f)
            print(f"{result['spec']:30s} {result['body']:10s} {result['seed']} "
                  f"{result['before']:.3f} {result['first']:.3f} {result['after']:.3f} {result['last']:.3f}")
