"""Cross independently trained models with the same physical starts. Keep both sources of variation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, cohort, external

ROOT = cohort.FOLDER / "crossed"
STARTS = tuple(range(840000, 840048))
FITS = {
    case: cohort.FITS[:1] if case in ("idle", "random") else cohort.FITS
    for case in ("idle", "random", "rank", "rank40", "direct", "physics", "equal", "visible", "changing", "mixed")
}
REPEATS = 20_000
SEED = 12071
ADDITIONAL = (("physics", "rank40"), ("equal", "direct"), ("physics", "equal"))


def path(case, i):
    if i not in FITS.get(case, ()):
        raise ValueError("Unregistered crossed comparison")
    return ROOT / f"{case}-{i}.npz"


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    external.check(case, i, rows, draws=STARTS)
    return rows


def _visit(args):
    case, i, b, d, offset = args
    net = external.source(case, i)[0]
    return list(
        zip(*(external.episode(b, s, d, case, net) for s in STARTS[offset : offset + cohort.LIVES]), strict=True)
    )


def collect(pool, case, i, *, resume, replay):
    target = path(case, i)
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(case, i)
        return
    original = read(case, i) if replay else None
    data = external.identity(case, i, draws=STARTS)
    if len(STARTS) % cohort.LIVES:
        raise ValueError("Use complete batches of starts")
    tasks = product([case], [i], external.TASKS, archive.DELAYS, range(0, len(STARTS), cohort.LIVES))
    for k, arrays in zip(("values", "initial", "actions"), zip(*pool.map(_visit, tasks), strict=True), strict=True):
        a = np.asarray(arrays)
        data[k] = a.reshape(len(external.TASKS), len(archive.DELAYS), len(STARTS), *a.shape[2:])
    external.check(case, i, data, draws=STARTS)
    if case != "idle" and path("idle", cohort.FITS[0]).exists():
        np.testing.assert_array_equal(read("idle", cohort.FITS[0])["initial"], data["initial"])
    if replay:
        external.compare(original, data)
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    inventory = set()
    common = read("idle", cohort.FITS[0])["initial"]
    for case, ids in FITS.items():
        for i in ids:
            if not np.array_equal(read(case, i)["initial"], common):
                raise ValueError("Changed the physical world or the order of the wires across blocks")
            inventory.add(path(case, i))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected crossed records")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def contrast(gap):
    """gap is indexed by training block, fixed domain and common starting draw."""
    if gap.shape != (len(cohort.FITS), len(external.DOMAINS), len(STARTS)) or not np.isfinite(gap).all():
        raise ValueError("Expected the complete set of training blocks, domains and shared starts")
    x = gap.mean(1)
    n, m = x.shape
    rng = np.random.default_rng(SEED)
    fits = rng.multinomial(n, np.full(n, 1 / n), size=REPEATS) / n
    draws = rng.multinomial(m, np.full(m, 1 / m), size=REPEATS) / m

    def limits(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()

    by_domain = gap.mean((0, 2))
    remaining = (by_domain.sum() - by_domain) / (len(by_domain) - 1)
    return {
        "gain": float(x.mean()),
        "fit_interval": limits(fits @ x.mean(1)),
        "start_interval": limits(draws @ x.mean(0)),
        "both_interval": limits(np.einsum("ij,ij->i", fits @ x, draws)),
        "fits": int(np.sum(x.mean(1) > 0)),
        "starts": int(np.sum(x.mean(0) > 0)),
        "omit": dict(zip(external.DOMAINS, remaining.tolist(), strict=True)),
        "domains": dict(zip(external.DOMAINS, by_domain.tolist(), strict=True)),
    }


def summary():
    metrics = {}
    reduced = {}
    for case, ids in FITS.items():
        a = np.stack([read(case, i)["values"] for i in ids])
        metrics[case] = external.summarize(a)
        reduced[case] = external.reduce_tasks(a)[..., 0].mean(2)
    return {
        "records": metrics,
        "tests": {a + "-" + b: contrast(reduced[a] - reduced[b]) for a, b in (*external.CONTRASTS, *ADDITIONAL)},
        "starts": len(STARTS),
        "fits": len(cohort.FITS),
        "domains": list(external.DOMAINS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    p.add_argument("--cases", nargs="+", choices=FITS)
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    external.environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for case in args.cases or FITS:
            for i in args.fits or FITS[case]:
                if i not in FITS[case] and args.cases is None:
                    continue
                collect(pool, case, i, resume=args.resume, replay=args.replay)
