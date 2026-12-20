"""Which part of a rough life costs a brain how much: the noise, the late readings or the slow motors?

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/rough_parts.py planner drone 4
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/rough_parts.py planner drone 4 "late only,all three"

Runs the brain for 20 minutes in the body behind the `rough` wrapper with every
combination of the three ingredients (seeds 0 to 2), or with the ones named, and
prints the performance on the bench's scale: over the whole life and in the last 5
minutes. "all three" is the bench's own `rough_<body>` life and has to reproduce its
number.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from lab.brains import load
from lab.life import Life, Phase, live
from lab.suite import Performance, segment_means

VARIANTS = {
    "exact": {"noise": 0.0, "delay": 0, "lag": 0.0},
    "noise only": {"noise": 0.05, "delay": 0, "lag": 0.0},
    "late only": {"noise": 0.0, "delay": 2, "lag": 0.0},
    "slow motors only": {"noise": 0.0, "delay": 0, "lag": 0.1},
    "noise + late": {"noise": 0.05, "delay": 2, "lag": 0.0},
    "noise + slow motors": {"noise": 0.05, "delay": 0, "lag": 0.1},
    "late + slow motors": {"noise": 0.0, "delay": 2, "lag": 0.1},
    "all three": {"noise": 0.05, "delay": 2, "lag": 0.1},
}
SEEDS = (0, 1, 2)


def one(job):
    spec, body, variant, seed = job
    life = Life(f"rough_{body}", (Phase("rough", 20, {"body": body, **VARIANTS[variant]}),))
    record = live(life, seed, brain=load(spec)(seed))
    reference = {policy: segment_means(live(life, seed, policy=policy)) for policy in ("expert", "random", "still")}
    return variant, seed, record, reference


if __name__ == "__main__":
    spec, body, jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    chosen = sys.argv[4].split(",") if len(sys.argv) > 4 else list(VARIANTS)
    work = [(spec, body, variant, seed) for variant in chosen for seed in SEEDS]
    records = {variant: {} for variant in chosen}
    references = {variant: {} for variant in chosen}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for variant, seed, record, reference in pool.map(one, work, chunksize=1):
            assert not record.error, record.error
            records[variant][seed], references[variant][seed] = record, reference
    print(f"{spec} in the {body}, seeds {list(SEEDS)}: whole life / last 5 minutes (per seed)")
    for variant in chosen:
        refs = [references[variant][s] for s in SEEDS]
        perf = Performance([records[variant][s] for s in SEEDS], refs)
        alone = [Performance([records[variant][s]], refs)(0, last=5) for s in SEEDS]
        print(f"  {variant:18s} {perf(0):+.2f} / {perf(0, last=5):+.2f}   (" + "  ".join(f"{x:+.2f}" for x in alone) + ")", flush=True)
