"""Within-training diagnostics. None of these measurements selects a confirmation fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import archive, cohort, interrupt, memory, policy, retention
from .config import ONLINE

RECALL = ("o6144", "q4096", "r3072", "s2304", "s4096", "t8192", "u4096", "v3072", "w3072")
REHEARSAL = (
    "t2048",
    "t4096",
    "t6144",
    "t8192",
    "aa2048",
    "aa6144",
    "aa8192",
    "ab4096",
    "ab8192",
    "ab12288",
    "ab16384",
    "ac2048",
    "ac4096",
    "ac6144",
)
START = 305000
COUNT = 128
BLOCKS = 6


def parts(key):
    name = key.rstrip("0123456789")
    if not name or not name.isalpha() or name == key:
        raise ValueError(f"Unknown pilot {key}")
    return name, int(key[len(name) :])


def checkpoint(key, root):
    name, n = parts(key)
    return root / f"pilot-{name}" / f"step-{n}.npz"


def model(key, root):
    net, meta = policy.load(checkpoint(key, root))
    if meta["step"] != parts(key)[1] or meta["recipe"]["seed"] != 1200:
        raise ValueError("Wrong pilot or training step")
    return net, meta


def trial(task):
    key, root, kind, seed = task
    net, meta = model(key, root)
    if kind == "forecast":
        return retention.prediction(net, seed, count=COUNT)
    online = meta["recipe"].get("clock", "fixed") in ONLINE
    cue = np.stack([memory.cue(net, seed, count=COUNT, gap=g, price=0.25 if online else 0.0) for g in memory.GAPS])
    points = []
    for gap in interrupt.GAPS:
        samples = interrupt.probe(net, seed, count=COUNT, gap=gap, online=online)
        points.append(np.stack([v.mean(2) for v in (samples[:, :, 1 : gap + 1], samples[:, :, gap + 1 :])], 2))
    return cue, np.stack(points)


def measure(kind, keys, root, output, jobs):
    seeds = [START + 1000 * i for i in range(BLOCKS)]
    fixed = {
        "keys": keys,
        "seeds": seeds,
        "count": COUNT,
        "sources": [archive.digest(checkpoint(key, root)) for key in keys],
    }

    def cube(values):
        x = np.stack(values)
        return x.reshape(len(keys), len(seeds), *x.shape[1:])

    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(trial, product(keys, (root,), (kind,), seeds)))
    if kind == "forecast":
        f = cube(rows)
        if not np.all(f[..., 6] == f[:1, ..., 6]):
            raise ValueError("Physics practice changed the probe")
        archive.output(output, values=f, fields=retention.PRED_FIELDS, **fixed)
        for k, r in zip(keys, f, strict=True):
            print(k, "after eight", r[:, 2].mean((0, 1)).round(6))
    else:
        a, b = map(cube, zip(*rows, strict=True))
        archive.output(
            output,
            memory=a,
            interrupt=b,
            gaps=memory.GAPS,
            fields=memory.FIELDS,
            arms=interrupt.ARMS,
            windows=interrupt.GAPS,
            moving=interrupt.FIELDS,
            **fixed,
        )
        for k, m, p in zip(keys, a, b, strict=True):
            print(k, "cue effect", m[..., 3].mean((0, 2)).round(5), "kick", p[:, 1, :, :, 0, 0].mean((0, 2)).round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("recall", "forecast"))
    p.add_argument("--root", type=Path, default=cohort.CACHE)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    defaults = RECALL if args.kind == "recall" else REHEARSAL
    measure(args.kind, args.keys or defaults, args.root, args.out, args.jobs)
