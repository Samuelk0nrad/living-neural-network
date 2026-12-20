"""What does a brain still know when it returns to a body or a wiring? A closer look than the bench's.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/memory_windows.py steady 6
    PYTHONPATH=. uv run python research/tools/memory_windows.py steady        # print again from the saved run

The original bench compared 30 seconds after a return with the first 30
seconds of the first meeting. A brain that learns quickly can already be
good in both windows. The current bench separates the first five seconds
from the next 25. This tool keeps the wider set of diagnostic windows.

This script runs the two memory lives (`motor_flip`, `two_bodies`; seeds 0 to 2), keeps
the valence of every tick (research/tools/data/memory-<name>.npz), and prints

1. the comparison with windows of 2, 5, 10 and 30 seconds:

       new      performance in the first seconds of the first meeting (after the first flip)
       back     performance in the first seconds after the return (after the flip back)
       trained  performance in the last minute before leaving
       kept     (back - new) / (trained - new), between 0 and 1; "-" where there was
                nothing to learn within the window (trained - new below 0.15)

2. what happens after the return, stretch by stretch (0-5 s, 5-10 s, 10-30 s, 30-60 s,
   1-2 min), because a brain can come back knowing a body and then lose it.

Every number is on a scale of its own stretch: 0 = the better of "doing nothing" and
"flailing" in those same seconds, 1 = the expert in those same seconds (means over the
seeds, as in the bench). The original bench used one scale per phase. In the arm that
misled for short stretches, because the target jumps and even the expert's valence
swings between -0.8 and +1.0. The reference policies' valence at every tick is kept in
research/tools/data/memory-references.npz and computed again when the worlds change.
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lab.bench import _source_stamp
from lab.brains import load
from lab.life import DT, live
from lab.suite import LIVES

DATA = pathlib.Path(__file__).parent / "data"
REFERENCES = DATA / "memory-references.npz"
SEEDS = (0, 1, 2)
POLICIES = ("expert", "random", "still")
WINDOWS = (2, 5, 10, 30)  # seconds
AFTER = ((0, 5), (5, 10), (10, 30), (30, 60), (60, 120))  # seconds after the return
# life -> what is compared: (label, segment of the first meeting, segment of the return, segment before leaving)
CASES = {
    "motor_flip": [("reversed motor", 1, 2, 0)],
    "two_bodies": [("body a (tracker)", 0, 2, 0), ("body b (arm)", 1, 3, 1)],
}


def one(job):
    spec, life_name, seed, policy = job
    if policy:
        record = live(LIVES[life_name], seed, policy=policy)
    else:
        record = live(LIVES[life_name], seed, brain=load(spec)(seed))
    assert not record.error, record.error
    return life_name, seed, policy, record.valence, np.array([(s.start, s.stop) for s in record.segments])


def references(jobs: int):
    """Valence of the three reference policies at every tick (cached until the worlds change)."""
    stamp = _source_stamp()
    if REFERENCES.exists():
        data = np.load(REFERENCES)
        if "stamp" in data and str(data["stamp"]) == stamp:
            return data
    out = {"stamp": np.array(stamp)}
    work = [("", life_name, seed, policy) for life_name in CASES for seed in SEEDS for policy in POLICIES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for life_name, seed, policy, valence, bounds in pool.map(one, work, chunksize=1):
            out[f"{life_name}/{seed}/{policy}"] = valence
            out[f"{life_name}/{seed}/bounds"] = bounds
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCES, **out)
    return np.load(REFERENCES)


def run(spec: str, jobs: int, path: pathlib.Path):
    out = {}
    work = [(spec, life_name, seed, "") for life_name in CASES for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for life_name, seed, _, valence, bounds in pool.map(one, work, chunksize=1):
            out[f"{life_name}/{seed}/valence"] = valence
            out[f"{life_name}/{seed}/bounds"] = bounds
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)


class Scale:
    def __init__(self, data, refs):
        self.data, self.refs = data, refs

    def __call__(self, life_name: str, segment: int, start: float, stop: float, from_end=False) -> list[float]:
        """Performance of every seed between `start` and `stop` seconds of a segment (or counted back from its end)."""

        def stretch(valence, seed):
            a, b = self.refs[f"{life_name}/{seed}/bounds"][segment]
            if from_end:
                lo, hi = max(a, b - round(stop / DT)), b - round(start / DT)
            else:
                lo, hi = a + round(start / DT), min(b, a + round(stop / DT))
            return float(valence[lo:hi].mean())

        mean = {p: np.mean([stretch(self.refs[f"{life_name}/{s}/{p}"], s) for s in SEEDS]) for p in POLICIES}
        floor, ceiling = max(mean["random"], mean["still"]), mean["expert"]
        return [(stretch(self.data[f"{life_name}/{s}/valence"], s) - floor) / (ceiling - floor) for s in SEEDS]


def numbers(values, form="+.2f") -> str:
    return " ".join("-" if np.isnan(x) else format(x, form) for x in values)


def show(name: str, path: pathlib.Path, refs):
    scale = Scale(np.load(path), refs)
    print(f"{name}: what it still knows on a return (mean, and seeds {list(SEEDS)} in brackets)")
    for life_name, cases in CASES.items():
        for label, first, again, before in cases:
            trained = scale(life_name, before, 0, 60, from_end=True)
            print(f"  {life_name}, {label}: trained {np.mean(trained):+.2f} ({numbers(trained)})")
            for window in WINDOWS:
                new = scale(life_name, first, 0, window)
                back = scale(life_name, again, 0, window)
                kept = [float(np.clip((b - n) / (t - n), 0, 1)) if t - n > 0.15 else np.nan for n, b, t in zip(new, back, trained)]
                gap = np.mean(trained) - np.mean(new)
                pooled = float(np.clip((np.mean(back) - np.mean(new)) / gap, 0, 1)) if gap > 0.15 else np.nan
                print(
                    f"    first {window:2d} s   new {np.mean(new):+.2f} ({numbers(new)})   back {np.mean(back):+.2f} ({numbers(back)})"
                    f"   kept {numbers([pooled], '.2f')} ({numbers(kept, '.2f')})"
                )
            parts = []
            for start, stop in AFTER:
                values = scale(life_name, again, start, stop)
                parts.append(f"{start}-{stop} s {np.mean(values):+.2f} ({numbers(values)})")
            print("    after the return:  " + "   ".join(parts))


if __name__ == "__main__":
    spec = sys.argv[1]
    name = sys.argv[3] if len(sys.argv) > 3 else spec.split(":")[0]
    path = DATA / f"memory-{name}.npz"
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if len(sys.argv) > 2:
        run(spec, jobs, path)
    show(name, path, references(jobs))
