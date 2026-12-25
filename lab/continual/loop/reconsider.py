"""What can another update contribute when no intermediate measurement arrives?

Factor the effects of the same extra call into its emitted command and its
state at the next actual observation. All interventions are evaluation only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from . import archive, exchange, exercises, opportunities, policy, streaming
from .config import Recipe

CASES = {
    # training clock, probability of measurement, training cost
    "w": ("online", 0.8, 0.02),
    "bt": ("online", 0.0, 0.02),
    "bl": ("local_value", 1.0, 0.02),
    "aq": ("local_value", 0.8, 0.02),
    "br": ("local_value", 0.2, 0.02),
    "bq": ("local_value", 0.0, 0.02),
    "bs": ("local_value", 0.0, 0.0),
}
MODELS = tuple(k + "3072" for k in CASES)
SEEDS = tuple(range(326000, 326016))
PRICE = 0.25
COST = PRICE * 0.02
METHODS = ("requested", "shuffled", "even", "exchange", "none", "all", "state", "command", "neither", "fresh", "stale")
WINDOWS = 250
CHECKS = opportunities.CHECKS
HORIZON = opportunities.HORIZON
PROBE_FIELDS = (*opportunities.FIELDS, "logit")
GAIN_UNIT = 0.025
SHARP = "bq3072"
SCALE = 5


def plans(budget, seeds, name, delay):
    copies = exchange.schedules(seeds[0], name, delay, budget)
    return {
        "shuffled": (streaming.shuffled(budget, seeds),),
        "even": (streaming.even(budget),),
        "exchange": copies,
        "none": (np.ones_like(budget),),
        "all": (np.full_like(budget, 2),),
        **{k: (budget,) for k in ("state", "command", "neither", "fresh", "stale")},
    }


def compare(net, name, seeds, delay, *, length=WINDOWS):
    def run(**options):
        return streaming.rollout(net, name, seeds, delay, price=PRICE, length=length, **options)

    first, budget = run(evidence="repeat")
    rows = [first]
    for key, schedules in plans(budget, seeds, name, delay).items():
        keep = key if key in ("state", "command", "neither") else "both"
        evidence = key if key in ("fresh", "stale") else "repeat"
        values = []
        for schedule in schedules:
            result, actual = run(schedule=schedule, evidence=evidence, keep=keep)
            if not np.array_equal(actual, schedule):
                raise ValueError("Incorrect private update schedule")
            values.append(result)
        rows.append(np.mean(values, axis=0))
    return np.stack(rows), budget


def sharpen(net):
    """Scale only the request logit in an in-memory copy for the sampling diagnostic."""
    read, bias = net.read.copy(), net.read_bias.copy()
    read[4] *= SCALE
    bias[4] *= SCALE
    return replace(net, read=read, read_bias=bias)


def held_history(net, name, seeds, delay, budget, *, checks=CHECKS):
    """Grant and deny one private call. Recover the exact logit on the same histories."""
    options = {"checks": checks, "horizon": HORIZON, "evidence": "repeat"}
    pairs = opportunities.probe(net, name, seeds, delay, PRICE, **options)
    # Reuse the fixed-history replay to read logits before sigmoid rounding.
    fixed = opportunities.probe(net, name, seeds, delay, PRICE, reprice=True, **options)
    actual = fixed[..., opportunities.PRICES.index(PRICE), :]
    if not np.array_equal(pairs[..., 0], actual[..., 0]) or actual[..., 2].any():
        raise ValueError("Fixed-history replay changed the request probability or first command")
    rows = np.concatenate((pairs, actual[..., 1:2]), axis=-1)
    validate_probes(rows, budget, delay, checks=checks)
    return rows


def validate_probes(rows, budget, delay, *, checks=CHECKS):
    """Leading axes may collect several bodies or policies with the same motor lag."""
    taken = np.take(budget, checks, axis=-2).swapaxes(-2, -1) - 1
    if rows.shape != (*taken.shape, len(PROBE_FIELDS)) or not np.isfinite(rows).all():
        raise ValueError("Invalid private opportunity measurements")
    probability, used, gross, extra, net, now, logit = np.moveaxis(rows, -1, 0)
    if not np.array_equal(taken, used):
        raise ValueError("Held-history probe changed the actual request schedule")
    if not np.allclose(policy.sigmoid(logit.astype(np.float32)), probability, atol=1.2e-7, rtol=0):
        raise ValueError("Inconsistent request logit")
    if delay == 40 and now.any():
        raise ValueError("A delayed revision changed reward in its current cycle")
    if (
        np.any(abs(now) > 1.00001)
        or np.any(abs(gross - now) > 2 * (HORIZON - 1) + 1e-5)
        or not np.isin(extra, np.arange(2 - HORIZON, HORIZON + 1)).all()
        or not np.array_equal(net, gross - COST * extra)
    ):
        raise ValueError("Invalid grant-minus-deny outcomes or fees")


def design():
    return {
        "models": MODELS,
        "seeds": SEEDS,
        "bodies": streaming.MAIN,
        "delays": archive.DELAYS,
        "price": PRICE,
        "cost": COST,
        "fields": streaming.FIELDS,
        "methods": METHODS,
        "rounds": exchange.ROUNDS,
        "tapes": exchange.TAPES,
        "checks": CHECKS,
        "horizon": HORIZON,
        "probe_fields": PROBE_FIELDS,
        "gain_unit": GAIN_UNIT,
        "sharp_model": SHARP,
        "scale": SCALE,
    }


def metadata(root):
    ref = Recipe(**exercises.model("aq3072", root)[1]["recipe"])
    parent = archive.digest(exercises.checkpoint("t8192", root))
    if ref.fork != HORIZON or PRICE * opportunities.COST != COST or CHECKS[-1] + HORIZON > WINDOWS:
        raise ValueError("Private update probe differs from the intended horizon or fee")
    for k, (clock, availability, cost) in CASES.items():
        _, info = exercises.model(k + "3072", root)
        target = replace(ref, clock=clock, availability=availability, cost=cost)
        if Recipe(**info["recipe"]) != target or info["source"]["sha256"] != parent:
            raise ValueError("Private update training schedules are not matched")
    return {"sources": [archive.digest(exercises.checkpoint(k, root)) for k in MODELS], **design()}


def validate(values, budget, *, windows=WINDOWS):
    if (
        values.shape[-3:] != (len(METHODS), budget.shape[-1], len(streaming.FIELDS))
        or budget.shape[:-2] != values.shape[:-3]
        or budget.shape[-2] != windows
        or budget.dtype.kind not in "iu"
        or not np.isin(budget, (1, 2)).all()
        or not np.isfinite(values).all()
        or np.any(abs(values[..., :3]) > 1.00001)
        or np.any((values[..., 6] < 0) | (values[..., 6] > 1))
    ):
        raise ValueError("Invalid schedule or score for a private update")
    for j, k in enumerate(METHODS):
        target = 1 if k == "none" else 2 if k == "all" else budget.mean(-2)
        if not np.allclose(values[..., j, :, 5], target, atol=1e-12, rtol=0.0):
            raise ValueError(f"{k} changed the amount of computation")
    by = {k: values[..., i, :, :] for i, k in enumerate(METHODS)}
    if not np.array_equal(np.delete(by["none"], 5, -1), np.delete(by["neither"], 5, -1)):
        raise ValueError("Removing both consequences of an update changed a trajectory")
    if np.any(by["state"][..., 7]):
        raise ValueError("Command changed despite the intervention")


def trial(job):
    key, root, body, delay = job
    net = exercises.model(key, root)[0]
    values, budget = compare(net, body, SEEDS, delay)
    probes = held_history(net, body, SEEDS, delay, budget)
    sharp = compare(sharpen(net), body, SEEDS, delay) if key == SHARP else None
    return values, budget, probes, sharp


def collect(root, dest, jobs):
    meta = metadata(root)
    tasks = product(MODELS, [root], streaming.MAIN, archive.DELAYS)
    with ProcessPoolExecutor(jobs) as pool:
        x, b, p, sharp = zip(*pool.map(trial, tasks), strict=True)
    sx, sb = zip(*(r for r in sharp if r is not None), strict=True)
    body_lag = len(streaming.MAIN), len(archive.DELAYS)
    lead = (len(MODELS), *body_lag)

    def cube(rows, shape=lead):
        return np.stack(rows).reshape(*shape, *rows[0].shape)

    data = dict(
        values=cube(x),
        budget=cube(b).astype(np.uint8),
        probes=cube(p),
        sharp_values=cube(sx, body_lag),
        sharp_budget=cube(sb, body_lag).astype(np.uint8),
        **meta,
    )
    diagnostics(data)
    archive.output(dest, **data)


def scores(rows):
    averaged = rows.mean((0, 3))
    results = {}
    for j, name in enumerate(METHODS):
        v = averaged[:, j]
        overall = dict(zip(streaming.FIELDS, v.mean(0).tolist(), strict=True))
        net = v[:, 0] - COST * (v[:, 5] - 1)
        results[name] = {**overall, "net": float(net.mean()), "lags": v[:, 0].tolist(), "net_lags": net.tolist()}
    return results


def validate_primary(data, expected):
    x, b = data["values"], data["budget"]
    if any(not np.array_equal(data.get(k), v) for k, v in expected.items()) or b.shape != (
        len(MODELS),
        len(streaming.MAIN),
        len(archive.DELAYS),
        WINDOWS,
        len(SEEDS),
    ):
        raise ValueError("Different private update experiment")
    validate(x, b)
    return x, b


def summarize(data, root):
    x, _ = validate_primary(data, metadata(root))
    return {k: scores(rows) for k, rows in zip(CASES, x, strict=True)}


def opportunity_summary(key, rows):
    """Rank across starts at the same body, lag and exact cycle. Split median ties fractionally."""
    # by_request flattens the two axes before fields. Keep time outside them.
    strata = rows.swapaxes(-3, -2)
    low, high = opportunities.by_request(strata[..., None, :])
    i, j = np.triu_indices(strata.shape[-2], 1)
    gap = strata[..., i, 4] - strata[..., j, 4]
    direction = np.sign(strata[..., i, 0] - strata[..., j, 0])
    unequal = gap != 0
    correct = (0.5 + 0.5 * direction * np.sign(gap))[unequal]
    probability, used, gross, extra, net, now, logit = np.moveaxis(rows, -1, 0)
    clock, _, fee = CASES[key]
    predicted = target = bias = mae = None
    if clock == "local_value":
        estimate = GAIN_UNIT * logit
        measured = gross - PRICE * fee * extra
        predicted, target = float(estimate.mean()), float(measured.mean())
        bias, mae = float((estimate - measured).mean()), float(abs(estimate - measured).mean())
    return {
        "n": net.size,
        "probability": float(probability.mean()),
        "used": float(used.mean()),
        "gross": float(gross.mean()),
        "added_calls": float(extra.mean()),
        "net": float(net.mean()),
        "first_cycle": float(now.mean()),
        "low": float(low),
        "high": float(high),
        "pairs": int(correct.size),
        "accuracy": float(correct.mean()) if correct.size else None,
        "weighted": float(np.average(correct, weights=abs(gap[unequal]))) if correct.size else None,
        "predicted": predicted,
        "target": target,
        "bias": bias,
        "mae": mae,
    }


def diagnostics(data):
    """Keep local opportunities and the BQ sampling intervention separate from pilot scores."""
    x, b = validate_primary(data, design())
    probes, sharp, budget = data["probes"], data["sharp_values"], data["sharp_budget"]
    if budget.shape != b.shape[1:] or probes.shape != (*b.shape[:-2], len(SEEDS), len(CHECKS), len(PROBE_FIELDS)):
        raise ValueError("Different private diagnostic dimensions")
    for j, delay in enumerate(archive.DELAYS):
        validate_probes(probes[:, :, j], b[:, :, j], delay)
    validate(sharp, budget)
    # With externally fixed calls, a sampling intervention can only change request probabilities.
    for method in ("none", "all"):
        i = METHODS.index(method)
        original = x[MODELS.index(SHARP), :, :, i]
        if not np.array_equal(np.delete(original, 6, -1), np.delete(sharp[:, :, i], 6, -1)):
            raise ValueError("Sharpening changed physical outcomes under a fixed schedule")
    return {
        "probes": {
            k: {
                "overall": opportunity_summary(k, rows),
                "lags": [opportunity_summary(k, rows[:, j]) for j in range(len(archive.DELAYS))],
            }
            for k, rows in zip(CASES, probes, strict=True)
        },
        "sharp": scores(sharp),
        "scale": SCALE,
        "horizon": HORIZON,
        "checks": len(CHECKS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    collect(a.root, a.out, a.jobs)
