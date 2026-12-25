"""Replicate paid private computation against matched steering practice across training seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import (
    archive,
    between,
    cohort,
    consequence,
    development,
    opportunity,
    policy,
    post,
    pretraining,
    spare,
    spare_exchange,
    statistics,
    streaming,
)

ROOT = cohort.FOLDER / "private-timing"
PRICE = 0.25
RATE = 0.01
CAP = 2
SEED = 120906
FIRST = consequence.FIRST
TAPES = tuple(f"exchange_{j + 1}" for j in range(spare_exchange.TAPES))
FIXED = ("none", "one", "two")
REFERENCES = ("parent", "practice")
ARMS = ("metered", *spare.METHODS[1:], *TAPES, *REFERENCES)
PRIMARY = ("exchanged", *FIXED, "practice")
METHODS = ("metered", "exchanged", "shuffled", "even", "age", *FIXED, "practice", "parent")


def starts(i):
    offset = 720000 + cohort.LIVES * cohort.FITS.index(i)
    return tuple(range(offset, offset + cohort.LIVES))


def folder(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered private timing seed")
    return cohort.TRAIN / f"private-timing-{i}"


def path(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered private timing seed")
    return ROOT / "models" / f"metered-{i}.npz"


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered private timing seed")
    return ROOT / "trials" / f"{i}.npz"


def schedule(i):
    control = FIRST.schedule("practice", i)
    meter = opportunity.schedule("metered")
    if (
        control.clock != "motor_only"
        or control.stream != 930000 + i
        or control.variety != 4
        or control.cost != 0
        or meter.clock != "metered"
        or meter.cost != RATE
    ):
        raise ValueError("Practice and Metered no longer match their registered schedules")
    return replace(control, clock=meter.clock, cost=meter.cost)


def parent(i):
    """Verify the physics training source as well as the post-training weights."""
    src = FIRST.path("parent", i)
    pretraining.read(i, 8192)
    return post.check(src, "physics", i)


def model(i, *, file=None):
    return checked_model(i, schedule(i), file or path(i))


def checked_model(i, cfg, file):
    parent(i)
    w, meta = policy.load(file)
    expected = {"sha256": archive.digest(FIRST.path("parent", i)), "seed": i, "step": post.schedule(i).updates}
    points = np.asarray(meta["history"])
    report = consequence.REPORT
    if (
        meta["recipe"] != asdict(cfg)
        or meta.get("source") != expected
        or meta["step"] != cfg.updates
        or w.count != 101640
        or points.shape != (cfg.updates // report, 7)
        or not np.isfinite(points).all()
        or not np.array_equal(points[:, 0], np.arange(report, cfg.updates + 1, report))
    ):
        raise ValueError("Mismatched Metered schedule, parent or training history")
    return w


def fit(i, *, resume):
    dest, cache = path(i), folder(i)
    if resume and dest.is_file():
        model(i)
        return
    if not resume and (dest.exists() or cache.exists()):
        raise FileExistsError("Use --resume to validate existing private timing weights")
    parent(i)
    cfg = schedule(i)
    src = cache / f"step-{cfg.updates}.npz"
    if not src.is_file():
        import torch

        from . import train

        train.fit(cfg, cache, report=consequence.REPORT, initial=FIRST.path("parent", i), resume=resume)
        torch.cuda.empty_cache()
    model(i, file=src)
    development.copy_once(src, dest)
    model(i)
    print("Verified Metered", i, flush=True)


def identity(i):
    return {
        "fit": i,
        "starts": starts(i),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": spare.FIELDS,
        "arms": ARMS,
        "cycles": between.CYCLES,
        "price": PRICE,
        "rate": RATE,
        "cap": CAP,
        "seed": SEED,
        "clock": spare.CLOCK,
        "age": spare.AGE,
        "tapes": len(TAPES),
        "rounds": spare_exchange.ROUNDS,
        "physics": archive.digest(post.initial("physics", i)),
        "parent": archive.digest(FIRST.path("parent", i)),
        "practice": archive.digest(FIRST.path("practice", i)),
        "metered": archive.digest(path(i)),
    }


def plans(i, body, delay, counts, *, seeds=None, randomization=SEED):
    """Every exchange starts independently from the controller's actual choice of depths."""
    result = spare.schedules(counts, starts(i) if seeds is None else seeds)
    for j, k in enumerate(TAPES):
        rng = np.random.default_rng([randomization, i, archive.BODIES.index(body), delay, j])
        result[k] = spare_exchange.trade(counts, rng, rounds=spare_exchange.ROUNDS)
    for k in REFERENCES:
        result[k] = np.zeros_like(counts)
    return result


def check(i, rows):
    meta = identity(i)
    if set(rows) != set(meta) | {"counts", "values"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Different training block, source weights or private timing protocol")
    used, v = rows["counts"], rows["values"]
    check_visits(i, used, v, seeds=starts(i), randomization=SEED)


def check_visits(i, used, v, *, seeds, randomization):
    shape = len(archive.BODIES), len(archive.DELAYS), len(ARMS)
    if (
        used.shape != (*shape, 2 * between.CYCLES, cohort.LIVES)
        or used.dtype != np.uint8
        or np.any(used > CAP)
        or v.shape != (*shape, cohort.LIVES, len(spare.FIELDS))
        or not np.isfinite(v).all()
        or np.any(abs(v[..., :2]) > 1.00001)
        or np.any(v[..., 2] < 0)
        or np.any(v[..., 2] % 1)
        or np.any(v[..., 4] < 0)
        or np.any(v[..., 4] > 1.00001)
        or not np.array_equal(2 + used.sum(-2) / between.CYCLES, v[..., 3])
    ):
        raise ValueError("Invalid private depths, real packet budget or measurements")
    for b, body in enumerate(archive.BODIES):
        for d, delay in enumerate(archive.DELAYS):
            assigned = plans(i, body, delay, used[b, d, 0], seeds=seeds, randomization=randomization)
            for j, key in enumerate(ARMS[1:], 1):
                if not np.array_equal(used[b, d, j], assigned[key]):
                    raise ValueError(f"Incorrect private depth assignment for {key}")


def read(i):
    model(i)
    consequence.model(FIRST, "practice", i)
    with np.load(trial(i), allow_pickle=False) as data:
        rows = dict(data)
    check(i, rows)
    return rows


def visit(i, body, delay, nets, *, replay, seeds=None, randomization=SEED):
    seeds = starts(i) if seeds is None else seeds
    weights = nets["metered"]

    def run(net, override=None):
        return spare.visit(net, body, seeds, delay, cycles=between.CYCLES, price=PRICE, cap=CAP, override=override)

    score, counts = run(weights)
    if replay:
        # A forced copy of the exact request tape must produce the same physical visit.
        original, used = run(weights, counts)
        np.testing.assert_array_equal(original, score)
        np.testing.assert_array_equal(used, counts)
    values, writes = [score], [counts]
    assigned = plans(i, body, delay, counts, seeds=seeds, randomization=randomization)
    for key in ARMS[1:]:
        w = nets[key] if key in REFERENCES else weights
        plan = assigned[key]
        v, used = run(w, plan)
        np.testing.assert_array_equal(used, plan)
        if replay and key in (*FIXED, *REFERENCES):
            # The fixed-depth evaluator has its own schedule and clock loop.
            depth = key if key in FIXED else "none"
            control, _ = between.visit(w, body, seeds, delay, depth, cycles=between.CYCLES)
            np.testing.assert_array_equal(v, control)
        values.append(v)
        writes.append(used)
    return np.stack(values), np.stack(writes)


def _run(args):
    i, body, delay, replay = args
    nets = {"metered": model(i)}
    for k in REFERENCES:
        nets[k] = consequence.model(FIRST, k, i)
    return visit(i, body, delay, nets, replay=replay)


def collect(pool, i, *, resume, replay):
    dest = trial(i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i)
        return
    expected = read(i) if replay else None
    rows = identity(i)
    jobs = product([i], archive.BODIES, archive.DELAYS, [replay])
    for field, column in zip(("values", "counts"), zip(*pool.map(_run, jobs), strict=True), strict=True):
        stack = np.stack(column)
        rows[field] = stack.reshape(len(archive.BODIES), len(archive.DELAYS), *stack.shape[1:])
    if replay:
        for field in ("values", "counts"):
            np.testing.assert_array_equal(rows[field], expected[field])
    else:
        check(i, rows)
        archive.output(dest, **rows)
    print("Replayed" if replay else "Measured", "private timing", i, flush=True)


def validate():
    files = {f(i) for i in cohort.FITS for f in (path, trial)}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected private timing files")
    for i in cohort.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def describe(v, calls, bodies):
    """Keep the same grain for physical reward, charges and net reward in every breakdown."""
    cost = RATE * PRICE * calls
    fields = {
        "mean": v[..., 0],
        "late": v[..., 1],
        "failures": v[..., 2],
        "calls": calls,
        "cost": cost,
        "net": v[..., 0] - cost,
    }

    def by(axis, names):
        return {
            str(name): {k: float(a.take(j, axis=axis).mean()) for k, a in fields.items()}
            for j, name in enumerate(names)
        }

    return {
        **{k: float(a.mean()) for k, a in fields.items()},
        "blocks": by(0, cohort.FITS),
        "bodies": by(1, bodies),
        "delays": by(2, archive.DELAYS),
    }


def summarize(values, counts):
    n = len(streaming.MAIN)
    if tuple(archive.BODIES[:n]) != tuple(streaming.MAIN) or n == len(archive.BODIES):
        raise ValueError("Unexpected division of main and transfer bodies")
    groups = {"main": slice(n), "transfer": slice(n, None)}
    by_method = dict(zip(ARMS, np.moveaxis(values, 3, 0), strict=True))
    depths = dict(zip(ARMS, np.moveaxis(counts, 3, 0), strict=True))
    calls = {k: a.mean(-2) for k, a in depths.items()}
    # All three tapes preserve each life's cost exactly. Average the changes
    # within each visit, so identical outcomes remain exact ties.
    base = by_method["metered"]
    change = np.stack([by_method[k] - base for k in TAPES])
    by_method["exchanged"] = base + change.mean(0)
    calls["exchanged"] = calls["metered"]
    if any(not np.array_equal(calls[k], calls["metered"]) for k in TAPES):
        raise ValueError("The matched exchange changed a life's private budget")
    records = {
        k: {group: describe(by_method[k][:, s], calls[k][:, s], archive.BODIES[s]) for group, s in groups.items()}
        for k in METHODS
    }

    def blocks(k):
        return [records[k]["main"]["blocks"][str(i)]["net"] for i in cohort.FITS]

    tests = statistics.family({f"metered-{k}": statistics.effect(blocks("metered"), blocks(k)) for k in PRIMARY})
    exchange = {}
    for group, s in groups.items():
        changed = np.stack([depths[k][:, s] != depths["metered"][:, s] for k in TAPES])
        exchange[group] = {
            "cells": int(changed.size),
            "changed_cells": int(changed.sum()),
            "changed": float(changed.mean()),
            "by_tape": changed.reshape(len(TAPES), -1).mean(1).tolist(),
            "gains": (-change[:, :, s, ..., 0].reshape(len(TAPES), -1).mean(1)).tolist(),
        }
    return {"records": records, "tests": tests, "exchange": exchange}


def summary():
    rows = [read(i) for i in cohort.FITS]
    return summarize(*(np.stack([r[k] for r in rows]) for k in ("values", "counts")))


def results(study):
    from .tables import estimate, label, number, table

    names = {k: label(k) for k in METHODS}
    names.update(age="Same age", none="Zero", even="Even", exchanged="Exchanged")
    parts = [
        "# Does paid private computation help across training runs?",
        "[Protocol and interpretation](private-timing-design.md) · [Single-parent pilots](spare.md) · [Pilot exchanges](spare-exchange.md)",
        (
            "All controllers get 500 real packets in 20 seconds and issue a command immediately on every packet. "
            "Only the private memory can change between them. Metered and Practice start from the same Parent "
            "in each block and see the same training draws. The schedule interventions use Metered's own weights."
        ),
        "## Five planned comparisons on the seven main bodies",
        (
            "Net reward subtracts 0.0025 per private call, averaged over real packets. "
            "Positive values favor Metered's requests. The interval and one-sided sign test use twelve paired "
            "training blocks. The adjusted probabilities account for this family of five comparisons."
        ),
        table(
            "Comparison|Net gain [95% interval]|Improved blocks|Adjusted p|Cleared criteria",
            (
                (
                    f"Metered − {names[k]}",
                    estimate(t, 6),
                    f"{t['positive']}/{len(cohort.FITS)}",
                    number(t["adjusted"], 6),
                    "yes" if t["passed"] else "no",
                )
                for k in PRIMARY
                for t in [study["tests"][f"metered-{k}"]]
            ),
        ),
        (
            "The remaining comparisons are descriptive. Calls and charge are means per 40 ms packet. "
            "Late is raw reward over the final ten seconds. Failures are events per twenty-second visit. "
            "Exchanged averages three matched schedules within each visit."
        ),
    ]
    for group, title in (("main", "Seven main bodies"), ("transfer", "Four additional bodies")):
        rows = {k: study["records"][k][group] for k in METHODS}
        x = study["exchange"][group]
        parts.extend(
            [
                f"## {title}",
                table(
                    "Controller or schedule|Raw reward|Calls|Charge|Net reward|Late|Failures",
                    (
                        (names[k], *(number(r[f], 6) for f in ("mean", "calls", "cost", "net", "late", "failures")))
                        for k, r in rows.items()
                    ),
                ),
                (
                    f"Exchanges changed {x['changed_cells']:,} of {x['cells']:,} depth assignments "
                    f"({x['changed']:.2%}). Metered's gain over each individual exchange was "
                    + ", ".join(number(g, 6) for g in x["gains"])
                    + "."
                ),
                (
                    "The table gives Metered's physical score, spending and net score for each slice. "
                    "The last columns subtract each alternative's net score from Metered's. "
                    "All methods' breakdowns are in `data/evidence.json`."
                ),
                table(
                    "Slice|Raw|Calls|Charge|Net|" + "|".join(f"Over {names[k]}" for k in (*PRIMARY, "parent")),
                    (
                        (
                            name,
                            *(number(m[f], 6) for f in ("mean", "calls", "cost", "net")),
                            *(number(m["net"] - rows[k][kind][j]["net"], 6) for k in (*PRIMARY, "parent")),
                        )
                        for kind in ("delays", "bodies", "blocks")
                        for j, m in rows["metered"][kind].items()
                        for name in [f"{j} ms" if kind == "delays" else label(j) if kind == "bodies" else f"Fit {j}"]
                    ),
                ),
            ]
        )
    parts.append(
        "A gain over exchanged calls alone can reflect sensitivity to the order of writes. A gain over zero alone "
        "can reflect dependence on extra writes. Neither establishes that the model plans internally. "
        "The charge is a chosen reward cost. These clocks do not measure processor time."
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if len(args.fits) != len(set(args.fits)) or args.jobs < 1 or (args.replay and args.resume):
        p.error("Expected unique blocks, a positive worker count and --resume only with --train or --evaluate")
    if args.train:
        for i in args.fits:
            fit(i, resume=args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i in args.fits:
                collect(pool, i, resume=args.resume, replay=args.replay)
