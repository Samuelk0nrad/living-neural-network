"""Paired, equal-fit comparisons. The unit is a training run, never a physics tick."""

import numpy as np

from .. import latency_results, transfer_check
from ..adaptation import results
from . import archive, cohort, guards, post, pretraining, streaming

DRAWS = results.resample(cohort.FITS, 12009)
PRIMARY = ("single", "stream", "full")
TIMING = ("shuffled", "even")
FAILURES = transfer_check.FAILURES
MAIN = slice(0, len(streaming.MAIN))
EXTRA = slice(len(streaming.MAIN), None)


def effect(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.shape[0] != len(cohort.FITS) or not np.isfinite(a - b).all():
        raise ValueError("Expected matched finite observations from all paired training blocks")
    changes = (a - b).reshape(len(cohort.FITS), -1).mean(1)
    lo, hi = np.quantile(changes[DRAWS].mean(1), [0.025, 0.975])
    plus, minus = int((changes > 0).sum()), int((changes < 0).sum())
    return {
        "gain": float(changes.mean()),
        "low": float(lo),
        "high": float(hi),
        "positive": plus,
        "negative": minus,
        "p": results.sign_test(plus, minus),
        "blocks": changes.tolist(),
    }


def family(tests):
    adjusted = results.holm({k: r["p"] for k, r in tests.items()})
    return {
        k: {
            **r,
            "adjusted": adjusted[k],
            "passed": bool(r["gain"] > 0 and r["low"] > 0 and r["positive"] >= 10 and adjusted[k] < 0.05),
        }
        for k, r in tests.items()
    }


def endpoint(row):
    return row[:, MAIN, ..., 0].mean((1, 2, 3))


def counts(row, delay):
    return {b: int(row[:, archive.BODIES.index(b), delay, :, 3].sum()) for b in FAILURES}


def summary(row):
    result = {name: float(row[:, MAIN, ..., j].mean()) for j, name in enumerate(streaming.FIELDS[: row.shape[-1]])}
    result.update(
        bodies=dict(zip(archive.BODIES, row[..., 0].mean((0, 2, 3)).tolist(), strict=True)),
        ordinary=counts(row, 0),
        delayed_failures=counts(row, 1),
        transfer=float(row[:, EXTRA, ..., 0].mean()),
        margins=row[:, MAIN, ..., 0].mean((0, 1, 3)).tolist(),
        blocks=endpoint(row).tolist(),
    )
    return result


def compare(rows, tests):
    return family({key: effect(endpoint(rows[left]), endpoint(rows[right])) for key, (left, right) in tests.items()})


def safety(rows, measurements, keys):
    original = rows["rank"]
    out = {}
    for k in keys:
        changes = {field: effect(v, measurements["rank"][field]) for field, v in measurements[k].items()}
        for i, name in enumerate(("main", "delayed")):
            changes[name] = effect(rows[k][:, MAIN, i, :, 0], original[:, MAIN, i, :, 0])
        decision = latency_results.adoption(
            {"original": changes}, {"original": counts(original, 0), k: counts(rows[k], 0)}, k, results.PROTECTED
        )
        # This is the comparison to Rank only. The installed files are a
        # separate requirement and cannot pass through an aggregate result.
        decision["against_rank"] = decision.pop("promote")
        out[k] = {
            "decision": decision,
            "changes": changes,
            "means": {f: float(v.mean()) for f, v in measurements[k].items()},
        }
    return out


def describe(rows):
    rank = rows["rank"]

    def relative(row):
        return {
            "all": effect(endpoint(row), endpoint(rank)),
            "transfer_effect": effect(row[:, EXTRA, ..., 0], rank[:, EXTRA, ..., 0]),
            "body_effects": {b: effect(row[:, i, ..., 0], rank[:, i, ..., 0]) for i, b in enumerate(archive.BODIES)},
            "leave_out": {
                b: effect(np.delete(row[:, MAIN, ..., 0], i, 1), np.delete(rank[:, MAIN, ..., 0], i, 1))
                for i, b in enumerate(streaming.MAIN)
            },
        }

    return {k: {**summary(row), **relative(row)} for k, row in rows.items()}


def primary():
    rows = dict(zip(archive.REFERENCE, archive.read("controls"), strict=True))
    rows["single"] = archive.read("single")[0]
    for k, x in zip(streaming.METHODS, archive.read("stream"), strict=True):
        rows[{"learned": "stream", "twice": "full"}.get(k, k)] = x
    tests = compare(rows, {k: (k, "rank") for k in PRIMARY})
    timing = compare(rows, {k: ("stream", k) for k in TIMING})
    checks = safety(rows, guards.metrics("cohort", rows), PRIMARY)
    return {"records": describe(rows), "tests": tests, "timing": timing, "guards": checks}


def stages():
    rows = dict(zip(pretraining.CASES, pretraining.results(), strict=True))
    return {
        "records": {k: summary(v) for k, v in rows.items()},
        "tests": compare(rows, {k: (k, "direct") for k in ("matched", "longer")}),
    }


def online():
    cube, rank = post.results()
    rows = {"rank": rank}
    for case, block in zip(post.CASES, cube, strict=True):
        for method, row in zip(post.METHODS, block, strict=True):
            name = (
                case
                if method == "twice"
                else "adaptive"
                if case == "physics" and method == "learned"
                else case + "-" + method
            )
            rows[name] = row
    planned = guards.CASES["post"][1:]
    pairs = {k: (k, "rank") for k in planned}
    pairs["physics-direct"] = ("physics", "direct")
    checks = safety(rows, guards.metrics("post", rows), planned)
    timing = compare(rows, {k: ("adaptive", "physics-" + k) for k in TIMING})
    return {"records": describe(rows), "tests": compare(rows, pairs), "timing": timing, "guards": checks}
