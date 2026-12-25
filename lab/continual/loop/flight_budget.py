"""An independent replication of the fourfold increase in physical practice."""

import argparse
from dataclasses import asdict, replace

import numpy as np

from . import archive, batch_scale, cohort, coverage, development, policy

ROOT = cohort.FOLDER / "flight-budget"
FITS = tuple(range(1241, 1249))
CASES = ("parent", "extended", "long_run")
DISCOVERY = batch_scale.FIT
UPDATES = batch_scale.schedule("long_run").updates


def schedule(i):
    if i not in (DISCOVERY, *FITS):
        raise ValueError("Unregistered flight replication fit")
    return replace(coverage.schedule("extended", i), updates=UPDATES)


def path(case, i):
    if case not in CASES or i not in (DISCOVERY, *FITS):
        raise ValueError("Unregistered flight replication condition")
    if i == DISCOVERY:
        return batch_scale.path(case)
    if case == "long_run":
        return ROOT / "models" / f"long_run-{i}.npz"
    return coverage.path(case, i)


def folder(i):
    if i not in FITS:
        raise ValueError("The discovery file has its own training folder")
    return cohort.TRAIN / f"flight-budget-{i}"


def model(case, i, *, file=None):
    target = path(case, i)
    if i == DISCOVERY or case != "long_run":
        if file is not None:
            raise ValueError("Reuse the original reference files")
        return batch_scale.model(case) if i == DISCOVERY else coverage.model(case, i)
    net, info = policy.load(file or target)
    expected = {
        "seed": i,
        "step": coverage.schedule("parent", i).updates,
        "sha256": archive.digest(path("parent", i)),
        "coverage": coverage.setting("extended"),
        "threads": 1,
        "execution": coverage.EXECUTION,
    }
    history = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(schedule(i))
        or info["step"] != UPDATES
        or info.get("source") != expected
        or net.count != 101640
        or history.shape != (UPDATES // coverage.REPORT, 9)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(coverage.REPORT, UPDATES + 1, coverage.REPORT))
        or (history[:, 7:] < 0).any()
        or (history[:, 7:] > 1).any()
    ):
        raise ValueError("Wrong flight training budget, schedule, parent or reporting history")
    return net


def validate():
    inventory = {path("long_run", i) for i in FITS}
    if set((ROOT / "models").rglob("*.npz")) != inventory:
        raise ValueError("Missing or unexpected replication weights")
    for i in (DISCOVERY, *FITS):
        for case in CASES:
            model(case, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def fit(fits, *, resume):
    """Use the exact Extended inputs. Stretch the original cosine once, from step zero."""
    import torch

    from . import coverage_parallel, independent, train

    if not fits or len(set(fits)) != len(fits) or not set(fits).issubset(FITS):
        raise ValueError("Expected distinct independent replication fits")
    torch.set_num_threads(1)
    if not torch.set_flush_denormal(True):
        raise RuntimeError("Physical practice requires denormal flushing")
    members = []
    for i in fits:
        model("parent", i)
        dest, work = path("long_run", i), folder(i)
        if not resume and (dest.exists() or work.exists()):
            raise FileExistsError("Verify the existing replication before resuming")
        if dest.exists():
            model("long_run", i)
        else:
            members.append(independent.Member("extended", i, work, schedule(i), path("parent", i), physical=True))
    if len(members) == 1:
        m = members[0]
        train.fit(
            m.recipe,
            m.folder,
            report=coverage.REPORT,
            initial=m.initial,
            resume=True,
            record_clipping=True,
            **m.options(),
        )
    elif members:
        coverage_parallel.together(members, stop=UPDATES)
    for m in members:
        last = m.folder / f"step-{UPDATES}.npz"
        model("long_run", m.i, file=last)
        development.copy_once(last, path("long_run", m.i))
    for i in fits:
        model("long_run", i)
        print("Verified flight budget", i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", nargs="+", required=True, type=int, choices=FITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    fit(args.fits, resume=args.resume)


if __name__ == "__main__":
    main()
