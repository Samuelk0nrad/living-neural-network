"""Run tuning comparisons on the same rough lives with per-seed progress, one row per job."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from lab.bench import _one_life, _source_stamp
from lab.suite import Performance


def test(job):
    spec, name, seed, scale, stamp, metric = job
    t = time.process_time()
    _, _, rec, ref = _one_life((spec, name, seed, scale, stamp))
    ms = 1000 * (time.process_time() - t) / len(rec.valence)
    assert not rec.error and not rec.faults, (rec.error, rec.faults)
    perf = Performance([rec], [ref])
    result = dict(spec=spec, life=name, seed=seed, scale=scale, metric=metric,
                  first=perf(0, first=1), learn=perf(0), last=perf(0,last=metric),
                  pred=perf.prediction_skill(), jerk=rec.jerk, ms=ms, stats=rec.stats, curve=perf.curve())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", nargs="+")
    p.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--lives", default="rough_drone,rough_arm,rough_cartpole")
    p.add_argument("--seeds", default="0")
    p.add_argument("--scale", type=float, default=.15)
    p.add_argument("--metric", type=float, default=1)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if not set(args.seeds.split(",")).issubset({"0", "1", "2"}):
        p.error("Use builder seeds 0, 1 and 2 only.")
    stamp = _source_stamp()
    work = [(spec, name, int(seed), args.scale, stamp, args.metric) for seed in args.seeds.split(",")
            for spec in args.specs for name in args.lives.split(",")]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for fut in as_completed([pool.submit(test, job) for job in work]):
            result = fut.result()
            s = result["stats"]
            if args.out:
                with open(args.out, "a") as f:
                    print(json.dumps(result), file=f)
            print(f"{result['spec']:42s} {result['life']:16s} s{result['seed']} "
                  f"{result['first']:+.3f} {result['learn']:+.3f} {result['last']:+.3f} "
                  f"pred={result['pred']:+.3f} jerk={result['jerk']:.3f} "
                  f"active={s.get('echo',0):.2f} {result['ms']:.2f}ms", flush=True)
