"""Close the update-count comparison after matched online practice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, cohort, post, statistics, streaming

ROOT = cohort.FOLDER / "equal"
MODE = "equal"


def path(i):
    if i not in cohort.FITS:
        raise ValueError("Unknown training block")
    return ROOT / "trials" / f"{i}.npz"


def model(i):
    return post.check(post.path(MODE, i), MODE, i)


def identity(i):
    return {
        "fit": i,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "seeds": post.seeds(i),
        "fields": streaming.FIELDS,
        "checkpoint": post.identity(MODE, i),
        "initial": archive.digest(post.initial(MODE, i)),
        "calls": 500,
    }


def read(i):
    with np.load(path(i), allow_pickle=False) as data:
        rows = dict(data)
    original = identity(i)
    if set(rows) != set(original) | {"values"} or any(not np.array_equal(rows[k], v) for k, v in original.items()):
        raise ValueError("Incomplete or mismatched trial")
    x = rows["values"]
    if (
        x.shape != (len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
        or not np.isfinite(x).all()
        or np.any(np.abs(x[..., :3]) > 1.00001)
        or np.any(x[..., 3] < 0)
        or np.any(x[..., 3] % 1)
        or np.any(x[..., 5] != 2)
        or np.any(x[..., 4] < 0)
        or np.any(x[..., 4] > 1.00001)
    ):
        raise ValueError("Invalid closed-loop result")
    return x


def fit(i, *, resume):
    if resume and post.path(MODE, i).is_file():
        model(i)
        return
    post.fit(MODE, i, resume)
    print("Trained", i, flush=True)


def _run(args):
    i, b, d = args
    scores, steps = streaming.rollout(
        model(i), b, post.seeds(i), d, schedule=np.full((250, cohort.LIVES), 2, dtype=np.uint8)
    )
    if not np.all(steps == 2):
        raise ValueError("Lost a real packet")
    return scores


def collect(pool, i, *, resume, replay):
    if resume and not replay and path(i).exists():
        model(i)
        read(i)
        return
    expected = read(i) if replay else None
    x = np.stack(list(pool.map(_run, product([i], archive.BODIES, archive.DELAYS))))
    x = x.reshape(len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
    if replay:
        np.testing.assert_array_equal(x, expected)
    else:
        if path(i).exists():
            raise FileExistsError(path(i))
        archive.output(path(i), values=x, **identity(i))
        np.testing.assert_array_equal(read(i), x)
    print("Replayed" if replay else "Measured", i, flush=True)


def validate():
    inventory = set()
    for i in cohort.FITS:
        model(i)
        read(i)
        inventory.update((path(i), post.path(MODE, i)))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected update-count archive")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(data):
    main = len(streaming.MAIN)
    values = {}
    for k, a in data.items():
        v = a[:, :main, ..., 0]
        values[k] = {
            "blocks": v.mean((1, 2, 3)).tolist(),
            "mean": float(v.mean()),
            "transfer": float(a[:, main:, ..., 0].mean()),
            "delays": v.mean((0, 1, 3)).tolist(),
            "failures": int(a[:, :main, ..., 3].sum()),
            "bodies": dict(zip(archive.BODIES, a[..., 0].mean((0, 2, 3)).tolist(), strict=True)),
        }
    return {
        "records": values,
        "tests": {
            a + "-" + b: statistics.effect(values[a]["blocks"], values[b]["blocks"])
            for a, b in (("equal", "direct"), ("physics", "equal"))
        },
    }


def summary():
    x, _ = post.results()
    return summarize(
        {
            **dict(zip(post.CASES, x[:, post.METHODS.index("twice")], strict=True)),
            MODE: np.stack([read(i) for i in cohort.FITS]),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.train:
        for i in args.fits:
            fit(i, resume=args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i in args.fits:
                collect(pool, i, resume=args.resume, replay=args.replay)
