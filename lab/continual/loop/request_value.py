"""What does an individual request know beyond body, motor lag and elapsed time?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import (
    allocation,
    archive,
    cohort,
    opportunities,
    policy,
    post,
    statistics,
    streaming,
)

FILE = cohort.FOLDER / "requests.npz"
METHODS = ("benefit", "trajectory")
FIELDS = (*opportunities.FIELDS, "logit", "private_gross", "private_calls", "private_net", "private_first")
PRICE = 0.25
FEE = PRICE * opportunities.COST


def identity():
    return {
        "methods": METHODS,
        "fits": cohort.FITS,
        "bodies": streaming.MAIN,
        "delays": archive.DELAYS,
        "seeds": [allocation.seeds(i) for i in cohort.FITS],
        "sources": [allocation.sources(i) for i in cohort.FITS],
        "original": archive.digest(allocation.DATA),
        "price": PRICE,
        "fee": FEE,
        "horizon": opportunities.HORIZON,
        "checks": opportunities.CHECKS,
        "fields": FIELDS,
    }


def measure(job):
    name, i, body, delay = job
    if name == "benefit":
        net = allocation.check(allocation.path(i), i)
    elif name == "trajectory":
        net = post.check(post.path("physics", i), "physics", i)
    else:
        raise ValueError(name)
    return opportunities.probe(net, body, allocation.seeds(i), delay, PRICE, compare_private=True)


def check(values, requests):
    if (
        values.shape != (*requests.shape, len(FIELDS))
        or not np.isfinite(values).all()
        or not np.isin(requests, [0, 1]).all()
        or not np.array_equal(requests, values[..., 1])
        or not np.array_equal(policy.sigmoid(values[..., 6].astype(np.float32)), values[..., 0])
    ):
        raise ValueError("Request identities or probabilities changed")
    for j in (2, 7):
        total, added, net, early = np.moveaxis(values[..., j : j + 4], -1, 0)
        if (
            np.max(np.abs(total)) > 2 * opportunities.HORIZON + 1e-6
            or np.max(np.abs(early)) > 2.000001
            or not np.isin(added, np.arange(2 - opportunities.HORIZON, 1 + opportunities.HORIZON)).all()
            or not np.allclose(net, total - FEE * added, atol=1e-12, rtol=0)
        ):
            raise ValueError("Invalid immediate, gross or net gain")


def original():
    with np.load(allocation.DATA, allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in allocation.metadata().items()):
            raise ValueError("Wrong set of timing trials")
        calls = data["calls"][:, :, statistics.MAIN]
    if calls.shape != (
        len(METHODS),
        len(cohort.FITS),
        len(streaming.MAIN),
        len(archive.DELAYS),
        allocation.WINDOWS,
        allocation.LIVES,
    ):
        raise ValueError("Wrong schedule dimensions")
    return calls.swapaxes(-1, -2)[..., opportunities.CHECKS].astype(int) - 1


def read():
    with np.load(FILE, allow_pickle=False) as data:
        labels = identity()
        if set(data.files) != {*labels, "values"} or any(not np.array_equal(data[k], v) for k, v in labels.items()):
            raise ValueError("Wrong sources or design for the request test")
        values = data["values"]
    check(values, original())
    return values


def run(jobs, *, replay):
    if not replay and FILE.exists():
        raise FileExistsError("Use --replay to compare with the saved request interventions")
    recorded = read() if replay else None
    requests = original()
    tasks = product(METHODS, cohort.FITS, streaming.MAIN, archive.DELAYS)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = []
        for j, v in enumerate(pool.map(measure, tasks), 1):
            results.append(v)
            if j % (len(streaming.MAIN) * len(archive.DELAYS)) == 0:
                print("Measured", j, "trials", flush=True)
    values = np.stack(results).reshape(*requests.shape, len(FIELDS))
    check(values, requests)
    if replay:
        np.testing.assert_allclose(values, recorded, atol=1e-8, rtol=0)
        print("Replayed all request interventions")
    else:
        archive.output(FILE, **identity(), values=values)


def distinguish(probability, gain):
    """Last two axes are lives and probe times. Keep all other strata intact."""
    if (
        probability.shape != gain.shape
        or probability.ndim < 2
        or probability.shape[-2] < 2
        or not np.isfinite(gain).all()
        or not np.isfinite(probability).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Expected matched finite probabilities and net gains across lives")
    # Center only inside a single fit, body, motor lag and instant.
    p = probability - probability.mean(-2, keepdims=True)
    residual = p - p.mean(-1, keepdims=True)
    i, j = np.triu_indices(p.shape[-2], 1)
    margin = gain[..., i, :] - gain[..., j, :]
    picked = np.sign(probability[..., i, :] - probability[..., j, :])
    weight = float(np.abs(margin).sum())
    return {
        "over_none": (probability * gain).mean((-1, -2)),
        "over_all": ((probability - 1) * gain).mean((-1, -2)),
        "time_matched": (p * gain).mean((-1, -2)),
        "within_life": (residual * gain).mean((-1, -2)),
        "order": 0.5 + 0.5 * float((picked * margin).sum()) / weight if weight else None,
    }


def estimate(net, prediction):
    return {
        "mean": float(net.mean()),
        "bias": float((prediction - net).mean()),
        "mae": float(abs(prediction - net).mean()),
        "zero": float(abs(net).mean()),
        "fee": float(abs(net + FEE).mean()),
        "mse": float(((prediction - net) ** 2).mean()),
        "mse_zero": float((net**2).mean()),
        "mse_fee": float(((net + FEE) ** 2).mean()),
    }


def summary():
    reports = {}
    for name, v in zip(METHODS, read(), strict=True):
        probability = v[..., 0]
        record = {"request": float(probability.mean())}
        for key, j in (("fresh", 2), ("private", 7)):
            net = v[..., j + 2]
            d = distinguish(probability, net)

            def effect(values):
                return statistics.effect(values, np.zeros_like(values))

            record[key] = {
                "order": d["order"],
                "over_none": effect(d["over_none"]),
                "over_all": effect(d["over_all"]),
                "time_matched": effect(d["time_matched"]),
                "within_life": effect(d["within_life"]),
                "delays": {str(t): effect(d["time_matched"][:, :, k]) for k, t in enumerate(archive.DELAYS)},
                "gross": float(v[..., j].mean()),
                "calls": float(v[..., j + 1].mean()),
                "net": float(net.mean()),
                "better": float((net > 0).mean()),
            }
        if name == "benefit":
            prediction = 0.025 * v[..., 6]
            record["estimate"] = {
                "predicted": float(prediction.mean()),
                "fresh": estimate(v[..., 4], prediction),
                "private": estimate(v[..., 9], prediction),
                "mixture": estimate(0.8 * v[..., 4] + 0.2 * v[..., 9], prediction),
            }
        reports[name] = record
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--collect", action="store_true")
    action.add_argument("--replay", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    run(args.jobs, replay=args.replay)
