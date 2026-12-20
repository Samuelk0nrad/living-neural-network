"""Short tuning runs. Store scores for each seed against its own reference trajectory.

The bench uses *pooled* reference trajectories instead. Use lab.bench for hand-in.
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lab.bench import _source_stamp, reference
from lab.brains import load
from lab.life import live
from lab.suite import EXAM, LIVES, Performance


def create(spec, seed, variant):
    if variant == "final":
        return load(spec)(seed)
    if variant == "draft":
        from draft import Echo
    elif variant == "future":
        from future import Echo
    else:
        from variants import Echo
    name, _, options = spec.partition(":")
    assert name == "echo"
    args = (item.split("=") for item in options.split(",") if item)
    return Echo(seed, **{k: ast.literal_eval(v) for k, v in args})


def test(job):
    spec, name, seed, scale, stamp, metric, variant = job
    brain = create(spec, seed, variant)
    t = time.process_time()
    rec = live(LIVES[name].scaled(scale), seed, brain=brain)
    ms = 1000 * (time.process_time() - t) / len(rec.valence)
    assert not rec.error and not rec.faults, (rec.error, rec.faults)
    perf = Performance([rec], [reference(name, seed, scale, stamp)])
    return dict(spec=spec, life=name, seed=seed, scale=scale, metric=metric, variant=variant,
                first=perf(0, first=1), learn=perf(0), last=perf(0, last=metric),
                pred=perf.prediction_skill(), jerk=rec.jerk, ms=ms, stats=rec.stats, curve=perf.curve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", nargs="+")
    p.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--lives", default="rough_drone,rough_arm,rough_cartpole")
    p.add_argument("--seeds", default="0")
    p.add_argument("--scale", type=float, default=.15)
    p.add_argument("--metric", type=float, default=1)
    p.add_argument("--variant", choices=("final", "draft", "variants", "future"), default="final")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true", help="skip finished seeds from an unchanged experiment")
    args = p.parse_args()
    if not set(args.seeds.split(",")).issubset({"0", "1", "2"}):
        p.error("Use builder seeds 0, 1 and 2 only.")
    if not set(args.lives.split(",")).issubset(set(LIVES) - set(EXAM)):
        p.error("Use the standard lives only.")
    stamp = _source_stamp()
    done = set()
    if args.out and args.out.exists():
        if not args.resume:
            p.error(f"{args.out} already exists. Use --resume only with unchanged code and settings.")
        for row in map(json.loads, args.out.read_text().splitlines()):
            assert row["scale"] == args.scale and row["metric"] == args.metric and row["variant"] == args.variant
            done.add((row["spec"], row["life"], row["seed"]))
    work = [(spec, name, int(seed), args.scale, stamp, args.metric, args.variant)
            for spec in args.specs for seed in args.seeds.split(",") for name in args.lives.split(",")
            if (spec, name, int(seed)) not in done]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for fut in as_completed([pool.submit(test, job) for job in work]):
            result = fut.result()
            s = result["stats"]
            if args.out:
                with args.out.open("a") as f:
                    print(json.dumps(result), file=f)
            print(f"{result['spec']:42s} {result['life']:16s} s{result['seed']} "
                  f"{result['first']:+.3f} {result['learn']:+.3f} {result['last']:+.3f} "
                  f"pred={result['pred']:+.3f} jerk={result['jerk']:.3f} "
                  f"active={s.get('echo', 0):.2f} {result['ms']:.2f}ms", flush=True)
