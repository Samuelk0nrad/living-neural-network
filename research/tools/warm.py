"""Compute the bench's reference runs ahead of time, so that builders do not all compute them at once.
Needed after any change in lab/worlds/ or lab/life.py (the cache is keyed by their content):

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/warm.py 10      # 10 processes
"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from lab.bench import reference, _source_stamp
from lab.suite import LIVES

def one(job):
    reference(*job)
    return job

if __name__ == "__main__":
    stamp = _source_stamp()
    jobs = [(life, seed, scale, stamp) for scale, seeds in ((1.0, range(6)), (0.25, range(6)), (0.5, range(3)), (0.1, range(3))) for life in LIVES for seed in seeds]
    jobs.sort(key=lambda j: -j[2])
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        for n, _ in enumerate(pool.map(one, jobs, chunksize=1), 1):
            pass
    print(f"{len(jobs)} references in {time.perf_counter() - t:.0f} s, stamp {stamp}")
