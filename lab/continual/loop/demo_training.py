"""Bounded continuations for the one-file Round 12 demonstration."""

import argparse
from dataclasses import asdict, replace

import numpy as np

from . import archive, cohort, coverage, development, flight_budget, long_wiring, policy

ROOT = cohort.FOLDER / "demonstration"
PARENT = "reference"
PILOTS = ("original", "reordered", "persistent")
FITS = (1240, 1241, 1242, 1243)
FINAL = tuple(f"long_{i}" for i in FITS)
CASES = (PARENT, *PILOTS, *FINAL)
UPDATES = 65536


def schedule(recipe, i, *, final):
    """Match the frequency of every layout, including duplicate ordinary layouts."""
    if recipe not in PILOTS or i not in (FITS if final else FITS[:1]):
        raise ValueError("Unexpected demonstration schedule")
    cfg = flight_budget.schedule(i)
    layouts = cfg.layouts.split(",")
    if len(layouts) != 16 or any(s != "8x2" for j, s in enumerate(layouts) if j % 8 < 4):
        raise ValueError("Expected the two original physical practice blocks")
    if recipe != PILOTS[0]:
        ordinary = [s for j, s in enumerate(layouts) if j % 8 >= 4]
        layouts = [s for shape in ordinary for s in (["8x2"] * 4 + [shape] * 4)]
    return replace(cfg, layouts=",".join(layouts), updates=UPDATES if final else cfg.updates)


def treatment(recipe, *, partial=False):
    if recipe not in PILOTS:
        raise ValueError("Unexpected demonstration recipe")
    if partial:
        return "both_long_one" if recipe == "persistent" else "both_one"
    return "both_long" if recipe == "persistent" else "both_changes"


def path(case):
    if case not in CASES:
        raise ValueError("Unexpected demonstration controller")
    if case == PARENT:
        return coverage.path("parent", FITS[0])
    if case == PILOTS[0]:
        return long_wiring.path(long_wiring.CONDITION)
    return ROOT / "models" / f"{case}.npz"


def folder(recipe, i, *, final):
    schedule(recipe, i, final=final)
    if not final and recipe == PILOTS[0]:
        return long_wiring.TRAIN
    return cohort.TRAIN / f"demo-{'final' if final else 'pilot'}-{recipe}-{i}"


def model(case, *, saved=None):
    target = path(case)
    if case in (PARENT, PILOTS[0]):
        if saved is not None:
            raise ValueError("Use the existing demonstration references")
        if case == PARENT:
            return coverage.model("parent", FITS[0])
        return long_wiring.model(long_wiring.CONDITION)
    final = case in FINAL
    if final:
        from .demo_selection import selected_recipe

        recipe, partial = selected_recipe()
        i = FITS[FINAL.index(case)]
    else:
        recipe, i, partial = case, FITS[0], False
    cfg = schedule(recipe, i, final=final)
    net, info = policy.load(saved or target)
    expected = {
        "seed": i,
        "step": coverage.schedule("parent", i).updates,
        "sha256": archive.digest(coverage.path("parent", i)),
        "coverage": coverage.setting(treatment(recipe, partial=partial)),
        "threads": 1,
        "execution": coverage.EXECUTION,
    }
    history = np.asarray(info["history"])
    if (
        info.get("source") != expected
        or info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or net.count != 101640
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in net.arrays)
        or history.shape != (cfg.updates // coverage.REPORT, 9)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(coverage.REPORT, cfg.updates + 1, coverage.REPORT))
        or (history[:, 7:] < 0).any()
        or (history[:, 7:] > 1).any()
    ):
        raise ValueError("Wrong demonstration parent, practice schedule or endpoint")
    return net


def fit(recipe, fits, *, final, resume):
    import torch

    from . import coverage_parallel, independent, train

    partial = False
    if final:
        from .demo_selection import selected_recipe

        chosen, partial = selected_recipe(verify=True)
        if recipe != chosen:
            raise ValueError("Only train the selected demonstration recipe")
    if not fits or len(set(fits)) != len(fits) or (not final and recipe == PILOTS[0]):
        raise ValueError("Expected distinct new demonstration fits")
    torch.set_num_threads(1)
    if not torch.set_flush_denormal(True):
        raise RuntimeError("Physical practice requires denormal flushing")
    members = []
    cases = {}
    for i in fits:
        cfg = schedule(recipe, i, final=final)
        coverage.model("parent", i)
        case = FINAL[FITS.index(i)] if final else recipe
        cases[i] = case
        work = folder(recipe, i, final=final)
        if not resume and (work.exists() or path(case).exists()):
            raise FileExistsError("Verify the existing demonstration run before resuming")
        if path(case).exists():
            model(case)
        else:
            members.append(
                independent.Member(
                    treatment(recipe, partial=partial), i, work, cfg, coverage.path("parent", i), physical=True
                )
            )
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
        case = cases[m.i]
        endpoint = m.folder / f"step-{m.recipe.updates}.npz"
        model(case, saved=endpoint)
        development.copy_once(endpoint, path(case))
        model(case)
        print("Verified demonstration endpoint", case, archive.digest(path(case)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", choices=PILOTS[1:])
    mode.add_argument("--final", type=int, nargs="+", choices=FITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        fit(args.pilot, FITS[:1], final=False, resume=args.resume)
    else:
        from .demo_selection import selected_recipe

        fit(selected_recipe()[0], args.final, final=True, resume=args.resume)


if __name__ == "__main__":
    main()
