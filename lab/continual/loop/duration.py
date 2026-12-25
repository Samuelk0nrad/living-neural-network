"""Paired physics and control training durations followed by matched goal variation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from ..proposals import spec
from . import (
    archive,
    capacity,
    cohort,
    development,
    guards,
    policy,
    post,
    preference,
    reference,
    statistics,
    streaming,
    utility,
)

ROOT = cohort.FOLDER / "duration"
FITS = cohort.FITS
PARENTS = ("short", "long")
CONTINUATIONS = tuple(a + "_" + b for a, b in product(PARENTS, ("visible", "mixed")))
LEARNED = (*PARENTS, *CONTINUATIONS)
CASES = ("rank", *LEARNED)
CHANGING = ("short_changing", "long_changing")
FREQUENCY = (*PARENTS, "short_mixed", "short_changing", "long_mixed", "long_changing")
FREQUENCY_ROOT = cohort.FOLDER / "frequency"
TESTS = {
    "versus_short": ("ordinary", "short_mixed"),
    "versus_visible": ("reversal", "long_visible"),
    "versus_rank": ("ordinary", "rank"),
}


@dataclass(frozen=True)
class Comparison:
    name: str
    first: int
    learned: tuple
    trained: tuple
    low: str
    high: str
    tests: dict

    @property
    def cases(self):
        return ("rank", *self.learned)

    @property
    def target(self):
        return "long_" + self.high

    @property
    def root(self):
        return ROOT if self.name == "duration" else FREQUENCY_ROOT


ORIGINAL = Comparison("duration", 1070000, LEARNED, CONTINUATIONS, "visible", "mixed", TESTS)
FOLLOWUP = Comparison(
    "frequency",
    1100000,
    FREQUENCY,
    CHANGING,
    "mixed",
    "changing",
    {
        "versus_short": ("ordinary", "short_changing"),
        "versus_mixed": ("reversal", "long_mixed"),
        "versus_rank": ("ordinary", "rank"),
        "reversal_rank": ("reversal", "rank"),
    },
)


def starts(i, plan=ORIGINAL):
    first = plan.first + cohort.LIVES * FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def schedule(case, i):
    if case not in (*CONTINUATIONS, *CHANGING):
        raise ValueError("Unexpected goal continuation")
    b = FITS.index(i)
    original = utility.schedule(case.split("_")[1], utility.FITS[b])
    return replace(original, seed=i, stream=1060000 + b)


def path(case, i):
    if case not in (*LEARNED, *CHANGING) or i not in FITS:
        raise ValueError("Unregistered duration file")
    if case == "short":
        return post.path("physics", i)
    if case == "long":
        return capacity.path("longer", i, "online")
    root = FREQUENCY_ROOT if case in CHANGING else ROOT
    return root / "models" / f"{case}-{i}.npz"


def rank(i):
    return cohort.RANKS[FITS.index(i)]


def initial(case, i):
    if case not in (*CONTINUATIONS, *CHANGING):
        raise ValueError("Unexpected continuation")
    parent = case.split("_")[0]
    return {"sha256": archive.digest(path(parent, i)), "seed": i, "step": 3072 if parent == "short" else 12288}


def model(case, i, *, file=None):
    if case == "rank":
        return spec.rank(rank(i))[0]
    src = path(case, i)
    if case in PARENTS:
        if file is not None:
            raise ValueError("Only continuations accept a temporary file")
        if case == "short":
            return post.check(src, "physics", i)
        return capacity.model("longer", i, "online")
    net, info = policy.load(file or src)
    cfg = schedule(case, i)
    h = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or net.count != 101640
        or h.shape != (cfg.updates // capacity.REPORT, 7)
        or not np.isfinite(h).all()
        or not np.array_equal(h[:, 0], np.arange(capacity.REPORT, cfg.updates + 1, capacity.REPORT))
        or info.get("source") != initial(case, i)
    ):
        raise ValueError("Changed the duration parent, schedule or training history")
    return net


def fit(case, i, *, resume):
    if case == "long" and i in FITS and i not in capacity.FITS:
        capacity.fit("longer", i, resume=resume)
        return
    cfg = schedule(case, i)
    parent = case.split("_")[0]
    model(parent, i)
    dest = path(case, i)
    folder = cohort.TRAIN / f"duration-{case}-{i}"
    if not resume and (dest.exists() or folder.exists()):
        raise FileExistsError(dest)
    if dest.exists():
        model(case, i)
        return
    src = folder / f"step-{cfg.updates}.npz"
    if not src.is_file():
        import torch

        from . import train

        train.fit(cfg, folder, report=capacity.REPORT, initial=path(parent, i), resume=resume)
        torch.cuda.empty_cache()
    model(case, i, file=src)
    development.copy_once(src, dest)
    model(case, i)
    print("Completed duration", case, i, flush=True)


def trial(i, plan=ORIGINAL):
    if i not in FITS:
        raise ValueError("Unregistered duration experiment")
    return plan.root / "trials" / f"{i}.npz"


def metadata(i, plan=ORIGINAL, *, checkpoint=path):
    return {
        "seed": i,
        "starts": starts(i, plan),
        "cases": plan.cases,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": archive.RESULTS,
        "lag_fields": guards.LAG,
        "scenarios": guards.SCENARIOS,
        "switches": guards.motor_switch.BODIES,
        "change_fields": guards.SWITCH,
        "families": guards.ring.FAMILIES,
        "goals_fields": guards.GOALS,
        "moving_fields": ("score", "cross"),
        "feedback": preference.FEEDBACK,
        "windows": preference.WINDOWS,
        "reference": rank(i),
        "sources": [spec.rank(rank(i))[1], *[archive.digest(checkpoint(k, i)) for k in plan.learned]],
    }


def shapes(plan=ORIGINAL):
    n, l = len(plan.cases), cohort.LIVES
    f = len(guards.ring.FAMILIES)
    return {
        "values": (n, len(archive.BODIES), len(archive.DELAYS), l, len(archive.RESULTS)),
        "lag": (n, l, 2, len(streaming.MAIN), 4),
        "switch": (n, l, len(guards.motor_switch.BODIES), 4),
        "goals": (n, l, f, 4),
        "moving": (n, l, 2),
        "reversal": (n, l, f, 2, 3),
    }


def check(i, d, plan=ORIGINAL):
    meta = metadata(i, plan)
    check_values(meta, d, plan)


def check_values(meta, d, plan):
    """Apply the same axis, range and matched-history checks to every native panel."""
    axes = shapes(plan)
    if (
        set(d) != meta.keys() | axes.keys()
        or any(np.asarray(d[k]).dtype != np.asarray(v).dtype or not np.array_equal(d[k], v) for k, v in meta.items())
        or any(
            d[k].dtype != np.float64 or d[k].shape != shape or not np.isfinite(d[k]).all() for k, shape in axes.items()
        )
    ):
        raise ValueError("Different duration files, visits or axes")
    for x in (d["values"], d["lag"]):
        if np.max(abs(x[..., :3])) > 1.00001 or (x[..., 3] < 0).any() or (x[..., 3] % 1).any():
            raise ValueError("Invalid physical rewards or failures")
    power = d["values"][..., 4]
    r = d["reversal"]
    if (
        power.min() < 0
        or power.max() > 1.00001
        or any(np.max(abs(d[k])) > 1.00001 for k in ("switch", "goals", "moving", "reversal"))
        or not np.array_equal(r[..., 0, 0], r[..., 1, 0])
        or not np.array_equal(r[..., 0, 2], d["goals"][..., guards.GOALS.index("reversal")])
    ):
        raise ValueError("Invalid physical outcomes or unmatched changes of goal")
    rows = {k: x[None] for k, x in zip(plan.cases, d["values"], strict=True)}
    guards.signals(plan.cases, rows, *(d[k][:, None] for k in ("lag", "switch", "goals", "moving")))


def read(i, plan=ORIGINAL):
    with np.load(trial(i, plan), allow_pickle=False) as t:
        row = dict(t)
    check(i, row, plan)
    return row


def measure(job, *, load=model):
    k, i, body, d, plan = job
    net = load(k, i)
    if body is None:
        kind = "rank" if k == "rank" else "full"
        stress = guards.trials(net, kind, d)
        reversal = np.stack([preference.reversed_feedback(net, kind, d, f) for f in guards.ring.FAMILIES])
        return (*stress, reversal)
    seeds = starts(i, plan)
    if k == "rank":
        return np.asarray([reference.control(k, rank(i), body, d, s) for s in seeds])
    schedule = np.full((250, len(seeds)), 2, np.uint8)
    values, _ = streaming.rollout(net, body, list(seeds), d, schedule=schedule)
    return values[:, : len(archive.RESULTS)]


def collect(pool, i, *, resume, replay, plan=ORIGINAL):
    dest = trial(i, plan)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i, plan)
        return
    original = read(i, plan) if replay else None
    data = metadata(i, plan)
    axes = shapes(plan)
    native = pool.map(measure, product(plan.cases, [i], archive.BODIES, archive.DELAYS, [plan]))
    risks = pool.map(measure, product(plan.cases, [i], [None], starts(i, plan), [plan]))
    data["values"] = np.stack(list(native)).reshape(axes["values"])
    for k, x in zip(utility.RISK, zip(*risks, strict=True), strict=True):
        data[k] = np.stack(x).reshape(axes[k])
    check(i, data, plan)
    if replay:
        for k in axes:
            np.testing.assert_array_equal(original[k], data[k])
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", plan.name, i, flush=True)


def validate(plan=ORIGINAL):
    inventory = set()
    for i in FITS:
        read(i, plan)
        inventory.add(trial(i, plan))
        for k in plan.learned:
            model(k, i)
            if k in plan.trained:
                inventory.add(path(k, i))
        if plan == ORIGINAL and i not in capacity.FITS:
            for stage in capacity.STAGES:
                capacity.model("longer", i, stage)
                inventory.add(capacity.path("longer", i, stage))
    if inventory != set(plan.root.rglob("*.npz")):
        raise ValueError("Incomplete duration study")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(data, plan=ORIGINAL):
    rows = dict(zip(plan.cases, data["values"], strict=True))
    signals = guards.signals(plan.cases, rows, *(data[k] for k in ("lag", "switch", "goals", "moving")))
    goal = dict(zip(plan.cases, data["reversal"].mean((2, 3)), strict=True))
    scores = {
        "ordinary": {k: statistics.endpoint(v) for k, v in rows.items()},
        "additional": {k: v[:, statistics.EXTRA, ..., 0].mean((1, 2, 3)) for k, v in rows.items()},
        "reversal": {k: v[:, 0, 2] for k, v in goal.items()},
        "feedback": {k: v[:, 0, 2] - v[:, 1, 2] for k, v in goal.items()},
    }

    def contrasts(v):
        return {k: statistics.effect(v[plan.target], v[k]) for k in plan.cases if k != plan.target} | {
            "interaction": statistics.effect(
                v[plan.target] - v["long_" + plan.low], v["short_" + plan.high] - v["short_" + plan.low]
            )
        }

    changes = {k: contrasts(v) for k, v in scores.items()}
    return {
        "records": {k: statistics.summary(v) for k, v in rows.items()},
        "goals": {
            k: {
                "actual": float(v[:, 0, 2].mean()),
                "previous": float(v[:, 1, 2].mean()),
                "first": float(v[:, 0, 1].mean()),
                "gain": statistics.effect(v[:, 0, 2], v[:, 1, 2]),
            }
            for k, v in goal.items()
        },
        "guards": statistics.safety(rows, signals, plan.learned),
        "changes": changes,
        "tests": statistics.family({k: changes[m][ref] for k, (m, ref) in plan.tests.items()}),
    }


def summary(plan=ORIGINAL):
    trials = [read(i, plan) for i in FITS]
    return summarize({k: np.stack([t[k] for t in trials], axis=1) for k in shapes(plan)}, plan)


def results(study, plan=ORIGINAL):
    from .tables import estimate, guard_checks, label, number, table

    rows, goals = study["records"], study["goals"]

    def record(k):
        r, g = rows[k], goals[k]
        return [
            label(k),
            *[number(x) for x in (*r["margins"], r["mean"], r["transfer"], g["first"], g["actual"], g["previous"])],
            estimate(g["gain"]),
        ]

    def test(name):
        t = study["tests"][name]
        metric, reference = plan.tests[name]
        return [
            label(metric),
            label(reference),
            estimate(t),
            str(t["positive"]) + "/12",
            number(t["adjusted"], 6),
            "Yes" if t["passed"] else "No",
        ]

    comparisons = (*[k for k in plan.cases if k != plan.target], "interaction")
    title = (
        "Can one controller keep both improvements?" if plan == ORIGINAL else "How often should a training goal change?"
    )
    context = (
        "Visible and Mixed add equally long training from those parents. Mixed includes hidden goal changes in 20% of practice lives."
        if plan == ORIGINAL
        else "Mixed includes hidden changes in 20% of practice lives. Changing raises the probability to 60% with the same parent and training budget. We started this follow-up after the Long Mixed file failed the earlier reversal check against Rank."
    )
    target = "Long " + plan.high.title()
    parts = [
        "# " + title,
        f"[Design]({plan.name}-design.md) · [Second simulator]({plan.name}-transfer.md) · [Exact viewer files]({plan.name}-fixed.md) · [Overview](README.md)",
        f"Twelve independent training blocks. Each uses eight starts on every body and both delays. Short and Long differ by a factor of four in the number of generated lives and updates. {context} Only Rank uses a menu.",
        "## Ordinary control and a hidden goal reversal",
        "Primary averages the seven main bodies and both delays. Additional averages four more bodies. After a hidden goal change we score the first two seconds and the full ten seconds. Previous gives a second copy feedback from the earlier goal and scores its last ten seconds on the new goal. Benefit compares the two copies with the same weights.",
        table(
            "Training|0 ms|40 ms|Primary|Additional|First 2 s|Full 10 s|Previous|Benefit [95% interval]",
            [record(k) for k in plan.cases],
        ),
        "## Planned checks of " + target,
        "Positive counts refer to paired training blocks. The last two columns use a Holm correction across the planned one-sided sign tests. The intervals resample paired blocks.",
        table(
            "Measure|Compared with|Difference [95% interval]|Positive|Adjusted p|Pass", [test(k) for k in plan.tests]
        ),
        "## What changed?",
        f"Each row subtracts the named controller from {target}. The last row subtracts the Short effect of switching from {plan.low.title()} to {plan.high.title()} from the Long effect. Intervals outside the planned comparisons describe the observed variation across runs.",
        table(
            "Comparison|Primary|Additional|After reversal|Benefit of new feedback",
            [
                [
                    label(k),
                    *[estimate(study["changes"][f][k]) for f in ("ordinary", "additional", "reversal", "feedback")],
                ]
                for k in comparisons
            ],
        ),
        "## Protected outcomes",
        "These checks preserve the previous thresholds against Rank, including every individual failure count at zero delay. A loss here can outweigh an average improvement. The separate comparison of the exact viewer files also includes Fit 460.",
        guard_checks(study, plan.learned),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    parser.add_argument("--cases", nargs="+", choices=("long", *CONTINUATIONS, *CHANGING))
    parser.add_argument("--frequency", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    plan = FOLLOWUP if args.frequency else ORIGINAL
    allowed = plan.trained if args.frequency else ("long", *plan.trained)
    if args.cases and any(k not in allowed for k in args.cases):
        parser.error("Choose only training conditions belonging to the selected study")
    if args.jobs < 1 or args.replay and args.resume or args.cases and not args.train:
        parser.error("Use positive jobs, replay without resume and cases only for training")
    if len(set(args.fits)) != len(args.fits) or args.cases and len(set(args.cases)) != len(args.cases):
        parser.error("Repeated seed or case")
    if args.train:
        if args.cases and "long" in args.cases and any(i in capacity.FITS for i in args.fits):
            parser.error("Long parents 1240 to 1247 come from the scaling study")
        for i in args.fits:
            cases = args.cases or (plan.trained if args.frequency or i in capacity.FITS else ("long", *plan.trained))
            for k in cases:
                fit(k, i, resume=args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i in args.fits:
                collect(pool, i, resume=args.resume, replay=args.replay, plan=plan)


if __name__ == "__main__":
    main()
