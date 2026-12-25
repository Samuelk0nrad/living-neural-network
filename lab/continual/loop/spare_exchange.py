"""Reassign private calls while preserving every life and packet depth histogram."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, between, cohort, opportunity, spare, streaming

ROOT = opportunity.ROOT / "exchange"
ROUNDS = 64
TAPES = 3
SEED = 120905


def trade(counts, rng, *, rounds=ROUNDS):
    """Randomize orientations of 0/1, 0/2 or 1/2 pairs within two lives at a time."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.size == 0
        or counts.dtype.kind not in "iu"
        or counts.min() < 0
        or counts.max() > 2
        or type(rounds) is not int
        or rounds < 1
    ):
        raise ValueError("Expected bounded integer depths and a positive number of rounds")
    out = counts.copy()
    for _ in range(rounds):
        order = rng.permutation(out.shape[1])
        choices = rng.integers(1, 4, size=len(order) // 2)
        for a, b, total in zip(order[::2], order[1::2], choices):
            left, right = out[:, a], out[:, b]
            # Among distinct depths a sum of 1, 2 or 3 uniquely specifies
            # the unordered pair. Equal depths must remain untouched.
            rows = np.flatnonzero((left != right) & (left + right == total))
            if len(rows) > 1:
                left[rows] = rng.permutation(left[rows])
                right[rows] = total - left[rows]
    for axis, depth in product((0, 1), range(3)):
        if not np.array_equal((counts == depth).sum(axis), (out == depth).sum(axis)):
            raise ValueError("A life or packet histogram changed")
    return out


def schedules(body, delay, counts):
    """Independent random streams across tapes, bodies and motor delays. Shared across treatments."""
    return np.stack(
        [trade(counts, np.random.default_rng([SEED, archive.BODIES.index(body), delay, tape])) for tape in range(TAPES)]
    )


def path(key):
    if key not in opportunity.SPARE:
        raise ValueError("Unregistered voluntary-call controller")
    return ROOT / f"{key}.npz"


def identity(key):
    return {
        "case": key,
        "model": archive.digest(opportunity.path(key)),
        "source": archive.digest(opportunity.trial(key)),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "starts": opportunity.STARTS,
        "fields": spare.FIELDS,
        "cycles": between.CYCLES,
        "price": 0.25,
        "cap": 2,
        "rounds": ROUNDS,
        "tapes": TAPES,
        "seed": SEED,
    }


def original(key):
    opportunity.model(key)
    rows = opportunity.read(key)
    j = opportunity.MAIN.index("learned")
    return rows["values"][:, :, j], rows["counts"][:, :, j]


def check(key, rows, counts):
    meta = identity(key)
    if set(rows) != set(meta) | {"counts", "values"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Different private schedule, checkpoint or experiment")
    used, v = rows["counts"], rows["values"]
    shape = len(archive.BODIES), len(archive.DELAYS), TAPES
    if (
        used.shape != (*shape, 2 * between.CYCLES, len(opportunity.STARTS))
        or used.dtype != np.uint8
        or v.shape != (*shape, len(opportunity.STARTS), len(spare.FIELDS))
        or not np.isfinite(v).all()
        or np.any(abs(v[..., :2]) > 1.00001)
        or np.any(v[..., 2] < 0)
        or np.any(v[..., 2] % 1)
        or np.any(v[..., 4] < 0)
        or np.any(v[..., 4] > 1.00001)
        or not np.array_equal(2 + used.sum(-2) / between.CYCLES, v[..., 3])
    ):
        raise ValueError("Invalid private depths or measurements")
    for b, body in enumerate(archive.BODIES):
        for d, delay in enumerate(archive.DELAYS):
            if not np.array_equal(used[b, d], schedules(body, delay, counts[b, d])):
                raise ValueError("The recorded assignments do not reproduce the conditional exchanges")


def read(key):
    with np.load(path(key), allow_pickle=False) as data:
        rows = dict(data)
    base, counts = original(key)
    check(key, rows, counts)
    return rows, base, counts


def _run(args):
    key, body, delay, base, counts = args
    net = opportunity.model(key)

    def replay(plan):
        scores, used = spare.visit(net, body, opportunity.STARTS, delay, cycles=between.CYCLES, override=plan)
        np.testing.assert_array_equal(used, plan)
        return scores

    # Replacing live requests with a recorded schedule must itself leave
    # every measurement unchanged. Check before interpreting any exchange.
    np.testing.assert_array_equal(replay(counts), base)
    plans = schedules(body, delay, counts)
    return np.stack([replay(plan) for plan in plans]), plans


def collect(pool, key, *, resume, replay):
    dest = path(key)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(key)
        return
    if replay:
        saved, base, counts = read(key)
    else:
        base, counts = original(key)
    jobs = (
        (key, body, delay, base[b, d], counts[b, d])
        for b, body in enumerate(archive.BODIES)
        for d, delay in enumerate(archive.DELAYS)
    )
    rows = identity(key)
    for field, column in zip(("values", "counts"), zip(*pool.map(_run, jobs), strict=True), strict=True):
        stack = np.stack(column)
        rows[field] = stack.reshape(len(archive.BODIES), len(archive.DELAYS), *stack.shape[1:])
    if replay:
        for field in ("values", "counts"):
            np.testing.assert_array_equal(saved[field], rows[field])
    else:
        check(key, rows, counts)
        archive.output(dest, **rows)
    print("Replayed" if replay else "Measured", key, flush=True)


def validate():
    files = {path(k) for k in opportunity.SPARE}
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Unexpected private exchange archive")
    for k in opportunity.SPARE:
        read(k)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def contrasts(base, counts, values, plans, bodies):
    """Average diagnostic replicates within each visit before aggregating gains."""
    changed = plans != counts[:, :, None]
    diff = base - values.mean(2)
    gains = diff[..., 0]
    starts = gains.mean((0, 1))
    return {
        "learned": float(base[..., 0].mean()),
        "exchanged": float(values[..., 0].mean()),
        "gain": float(gains.mean()),
        "late_gain": float(diff[..., 1].mean()),
        "calls": float(counts.mean()),
        "changed": float(changed.mean()),
        "changed_cells": int(changed.sum()),
        "cells": int(changed.size),
        "delay_gain": gains.mean((0, 2)).tolist(),
        "wins": int((starts > 0).sum()),
        "starts": starts.tolist(),
        "tapes": {
            "gain": (base[:, :, None, :, 0] - values[..., 0]).mean((0, 1, 3)).tolist(),
            "changed": changed.mean((0, 1, 3, 4)).tolist(),
        },
        "bodies": dict(zip(bodies, gains.mean((1, 2)).tolist(), strict=True)),
    }


def summary():
    scores = {}
    n = len(streaming.MAIN)
    if tuple(archive.BODIES[:n]) != tuple(streaming.MAIN) or n == len(archive.BODIES):
        raise ValueError("Unexpected division of main and transfer bodies")
    for key in opportunity.SPARE:
        rows, base, counts = read(key)
        scores[key] = {
            group: contrasts(base[s], counts[s], rows["values"][s], rows["counts"][s], archive.BODIES[s])
            for group, s in (("main", slice(n)), ("transfer", slice(n, None)))
        }
    return scores


def results(study):
    from .tables import label, number, table

    parts = [
        "# Private computation with the same spending by age and life",
        "[Exchange design](spare-exchange-design.md) · [Other timing controls](spare.md)",
        (
            "Each controller receives the same real readings on the same clock until its actions diverge. "
            "Replaying its original counts reproduced its measured outcomes exactly. "
            "We then exchanged which life got each number of private calls, preserving the frequency of "
            "zero, one and two calls both within each life and at each packet across lives."
        ),
        (
            "Gain is requested minus exchanged reward. The three exchanges are averaged within a visit. "
            "Wins count starts with positive mean gain across bodies and delays. Changed counts individual "
            "life and packet assignments across the three exchanges. All eight pilots used one parent."
        ),
    ]
    for group, title in (("main", "Seven main bodies"), ("transfer", "Four additional bodies")):
        parts.extend(
            [
                f"## {title}",
                table(
                    "Training|Requested|Exchanged|Gain|0 ms gain|40 ms gain|Last 10 s gain|Wins|Calls per packet|Changed|Fraction",
                    (
                        (
                            label(k),
                            *(
                                number(x, 5)
                                for x in (r["learned"], r["exchanged"], r["gain"], *r["delay_gain"], r["late_gain"])
                            ),
                            f"{r['wins']}/{len(r['starts'])}",
                            number(r["calls"]),
                            f"{r['changed_cells']}/{r['cells']}",
                            number(r["changed"], 5),
                        )
                        for k, v in study.items()
                        for r in [v[group]]
                    ),
                ),
                table(
                    "Training|Exchange 1 gain|Exchange 2 gain|Exchange 3 gain|"
                    + "|".join(label(b) for b in next(iter(study.values()))[group]["bodies"]),
                    (
                        (label(k), *(number(x, 5) for x in (*v[group]["tapes"]["gain"], *v[group]["bodies"].values())))
                        for k, v in study.items()
                    ),
                ),
            ]
        )
    parts.append(
        "The exchange changes temporal order and removes some state dependence. A gain can reflect either effect. "
        "These controls reuse complete visits and cannot be deployed online. One parent, sixteen starts and three "
        "randomizations cannot establish that the schedule generalizes to new training runs or that it implements planning."
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--cases", nargs="+", choices=tuple(opportunity.SPARE), default=list(opportunity.SPARE))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if len(args.cases) != len(set(args.cases)) or args.jobs < 1 or (args.replay and args.resume):
        p.error("Expected unique cases, positive worker count and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for key in args.cases:
            collect(pool, key, resume=args.resume, replay=args.replay)
