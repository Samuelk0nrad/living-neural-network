"""Additional conditions for the frozen models. Same seeds and natural wiring.

Each row records the expert, random and still references and mean raw valences.
These are extra measurements, separate from the standard bench lives.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lab.brains import load
from lab.life import Life, Phase, live
from lab.suite import Performance, segment_means

BODIES = ("drone", "arm", "cartpole")
PROFILES = {
    "noise": dict(noise=.05, delay=0, lag=0.),
    "late": dict(noise=0., delay=2, lag=.1),
    "light": dict(noise=.01, delay=1, lag=.05),
    "heavy": dict(noise=.10, delay=4, lag=.20),
}


def job(item):
    profile, body, seed, minutes = item
    life = Life("probe", (Phase("rough", minutes, dict(body=body, **PROFILES[profile])),))
    ref = {p: segment_means(live(life, seed, policy=p)) for p in ("random", "still", "expert")}
    scores = {}
    for spec in ("steady", "echo"):
        record = live(life, seed, brain=load(spec)(seed))
        assert not record.error and not record.faults
        perf = Performance([record], [ref])
        scores[spec] = dict(raw=float(record.valence.mean()), learn=perf(0), last=perf(0, last=minutes / 2),
                            steering=record.stats.get("echo", 0.))
    return dict(profile=profile, body=body, seed=seed, minutes=minutes, settings=PROFILES[profile],
                references=ref, **scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--minutes", type=float, default=4.)
    p.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    done = set()
    if args.out and args.out.exists():
        if not args.resume:
            p.error(f"{args.out} already exists. Use --resume only with unchanged code and settings")
        for r in map(json.loads, args.out.read_text().splitlines()):
            assert r["minutes"] == args.minutes and r["settings"] == PROFILES[r["profile"]]
            done.add((r["profile"], r["body"], r["seed"]))
    work = [(profile, body, seed, args.minutes)
            for profile in args.profiles for body in BODIES for seed in range(3)
            if (profile, body, seed) not in done]
    with ProcessPoolExecutor(args.jobs) as pool:
        for fut in as_completed([pool.submit(job, item) for item in work]):
            result = fut.result()
            if args.out:
                with args.out.open("a") as f:
                    print(json.dumps(result), file=f)
            print(f"{result['profile']:8s} {result['body']:10s} {result['seed']} "
                  f"{result['steady']['last']:+.3f} {result['echo']['last']:+.3f} "
                  f"active={result['echo']['steering']:.2f}", flush=True)
