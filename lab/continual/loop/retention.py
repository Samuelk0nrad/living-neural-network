"""Paired predictive, memory and interruption tests on an unseen spring cable."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from ..worlds import HOLDOUT, Batch
from . import archive, cohort, interrupt, memory, policy, post, pretraining
from .config import ONLINE

CASES = ("base", "single", "stream", "physics", "post-direct", "post-physics")
PREDICTORS = (2048, 6144, 8192)
GAPS = (4, 8, 16)
N = 128
PRED_FIELDS = ("motion", "stationary", "velocity", "miss", "previous", "absolute", "reward", "forecast")
CACHE = cohort.CACHE / "visits" / "retention"


def seed(i):
    return 430000 + 1000 * cohort.FITS.index(i)


def path(case, i):
    if case == "physics":
        return pretraining.files(i, 8192)
    if case.startswith("post-"):
        return post.path(case[5:], i)
    return archive.location(case, i)


def prediction(net, seed, *, count=N, duration=48):
    """Same random commands, bodies and readings at every training stage."""
    rng = np.random.default_rng([seed, 120991])
    body = Batch(rng, count, family=HOLDOUT, sensors=4, motors=2, ticks=4)
    previous = body.observation
    actor = policy.Stream(net, 4, 2, range(seed, seed + count))
    feedback = np.zeros(count)
    measurements = []
    for _ in range(duration):
        x = body.observation
        actor.receive(x, feedback)
        command = rng.uniform(-1, 1, actor.u.shape).astype(np.float32)
        motion, estimate, sigma = actor.forecast(command)
        actual = body.step(actor.issue(command))
        dx = body.observation - x
        measurements.append(
            np.stack(
                (
                    abs(motion - dx).mean(1),
                    abs(dx).mean(1),
                    abs(dx - (x - previous)).mean(1),
                    abs(estimate - actual),
                    abs(actual - feedback),
                    sigma,
                    actual,
                    estimate,
                ),
                -1,
            )
        )
        previous, feedback = x, actual
    raw = np.stack(measurements)
    return np.stack((raw[0], raw[1:8].mean(0), raw[8:].mean(0)))


def location(case, i):
    return CACHE / f"{case}-{i}.npz"


def identity(case, i):
    sources = [path(case, i)]
    if case == "physics":
        sources = [pretraining.files(i, t) for t in PREDICTORS]
    return [archive.digest(p) for p in sources]


def block(case, i):
    with np.load(location(case, i), allow_pickle=False) as data:
        if data["seed"] != seed(i) or not np.array_equal(data["source"], identity(case, i)):
            raise ValueError("Different checkpoint or cable worlds")
        return data["memory"], data["interrupt"], data["forecast"]


def measure(job):
    case, i, resume = job
    dst = location(case, i)
    if resume and dst.is_file():
        block(case, i)
        return
    net, meta = policy.load(path(case, i))
    online = meta["recipe"]["clock"] in ONLINE
    clamped, free = [], []
    for gap in GAPS:
        # Force one common call per 80 ms while testing isolated recall.
        clamped.append(memory.cue(net, seed(i), count=N, gap=gap, price=0.25 if online else 0.0))
        x = interrupt.probe(net, seed(i), count=N, gap=gap, online=online)
        # Keep each physical world paired through the gap and recovery.
        free.append(np.stack((x[:, :, 1 : gap + 1].mean(2), x[:, :, gap + 1 :].mean(2)), 2))
    predictions = np.empty(0)
    if case == "physics":
        predictions = np.stack([prediction(pretraining.read(i, t), seed(i)) for t in PREDICTORS])
        if not np.all(predictions[..., 6] == predictions[:1, ..., 6]):
            raise ValueError("The forecast challenge changed between training stages")
    archive.output(
        dst,
        memory=np.stack(clamped),
        interrupt=np.stack(free),
        forecast=predictions,
        seed=seed(i),
        source=identity(case, i),
    )


def meta():
    return {
        "cases": CASES,
        "gaps": GAPS,
        "count": N,
        "stages": PREDICTORS,
        "fits": cohort.FITS,
        "seeds": [seed(i) for i in cohort.FITS],
        "cue": memory.FIELDS,
        "arms": interrupt.ARMS,
        "fields": interrupt.FIELDS,
        "predicted": PRED_FIELDS,
        "sources": [[d for c in CASES for d in identity(c, i)] for i in cohort.FITS],
    }


def assemble():
    rows = [block(c, i) for c, i in product(CASES, cohort.FITS)]
    cue, free, _ = zip(*rows, strict=True)
    shape = len(CASES), len(cohort.FITS), len(GAPS)
    paired = np.stack(cue).reshape(*shape, N, len(memory.FIELDS))
    active = np.stack(free).reshape(*shape, len(interrupt.ARMS), N, 2, len(interrupt.FIELDS))
    forecasts = np.stack([row[2] for row in rows if row[2].size])
    archive.output(cohort.DATA / "retention.npz", memory=paired, interrupt=active, forecast=forecasts, **meta())


def read():
    with np.load(cohort.DATA / "retention.npz", allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in meta().items()):
            raise ValueError("Invalid cable allocation")
        a, b, c = data["memory"], data["interrupt"], data["forecast"]
    shape = len(CASES), len(cohort.FITS), len(GAPS)
    if (
        a.shape != (*shape, N, len(memory.FIELDS))
        or b.shape != (*shape, len(interrupt.ARMS), N, 2, len(interrupt.FIELDS))
        or c.shape != (len(cohort.FITS), len(PREDICTORS), 3, N, len(PRED_FIELDS))
        or not all(np.isfinite(v).all() for v in (a, b, c))
        or not np.allclose(a[..., 0] - a[..., 1], a[..., 3], rtol=0, atol=1e-14)
        or not np.all(c[..., 6] == c[:, :1, ..., 6])
        or not np.all(b[:, :, :, 3, :, 0, 2] == 0)
    ):
        raise ValueError("Invalid cable record")
    return a, b, c


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--names", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--fits", nargs="+", choices=cohort.FITS, type=int, default=list(cohort.FITS))
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    if args.collect:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(measure, product(args.names, args.fits, (args.resume,))))
    if args.assemble:
        assemble()
    if not args.collect or args.assemble:
        a, b, c = read()
        print("matched retention", a[..., 3].mean((1, 3)))
        print("moving with kick", b[..., 0, 0].mean((1, 4)))
        print("forecasts after 8", c[:, :, 2].mean((0, 2)))
