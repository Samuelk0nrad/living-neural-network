"""Follow the same Practice worlds past their ordinary training boundary."""

import argparse
import hashlib
from dataclasses import replace
from itertools import pairwise, product

import numpy as np

from . import archive, cadence, cohort, exposure, refit

ROOT = cohort.FOLDER / "practice-length"
FITS = refit.FITS
SOURCES = {k: refit.study for k in refit.CASES} | {k: exposure.study for k in exposure.TRAIN}
CASES = tuple(SOURCES)
LABELS = dict(zip(refit.CASES, refit.LABELS, strict=True)) | dict(zip(exposure.CASES, exposure.LABELS, strict=True))
EDGES = (0, 64, 128, 192, 250, 320, 384, 448, 500)
PERIODS = {"prefix": (0, 64), "full": (0, 500), "late": (250, 500)}
GROUPS = ("all", "stationary", "stabilize")
FIELDS = ("reward", "requests")
BATCH = 80
LAYOUTS = 6


def path(case, i):
    if i not in FITS or case not in CASES:
        raise ValueError("Unregistered length diagnostic")
    return ROOT / f"{case}-{i}.npz"


def identity(case, i):
    return {
        "fit": i,
        "case": case,
        "source": archive.digest(SOURCES[case].path(case, i)),
        "initial_seed": 87370000 + i,
        "tail_seed": 87380000 + i,
        "edges": EDGES,
        "price": cadence.PRICE,
        "availability": 1.0,
    }


def bins(rows, step):
    """Average each life separately. Every bin consists of complete 80 ms intervals."""
    if step not in (1, 2) or rows.shape != (EDGES[-1] // step, BATCH, 1):
        raise ValueError("Expected complete two-tick intervals")
    return np.stack(
        [rows[a // step : b // step, :, 0].mean(0, dtype=np.float64) for a, b in pairwise(EDGES)],
        axis=-1,
    )


def extend(env, draws, tail):
    """Continue the underlying dynamics without rescheduling events in the prefix."""
    import torch

    if env.variety != 4 or env.utility is not None or not env.fast or not (env.periods == 0.5).all():
        raise ValueError("Expected ordinary online 40 ms worlds")
    more = EDGES[-1] - EDGES[1]
    for name in ("noise", "commands"):
        original = getattr(env, name)
        extra = 2 * torch.rand((more, *original.shape[1:]), generator=tail) - 1
        setattr(env, name, torch.cat([original, extra]))
    env.set_periods(torch.full((EDGES[-1], env.batch, 1), 0.5))
    return torch.cat([draws, torch.rand((more // 2, env.batch, 2), generator=tail)])


def fingerprint(h, entries):
    for name, value in sorted(entries.items()):
        if hasattr(value, "numpy"):
            v = value.numpy()
            h.update(str((name, v.shape, v.dtype.str)).encode())
            h.update(v.tobytes())


def worlds(cfg, info, *, extended):
    import torch

    from . import practice

    # Keep every draw through the original 64 ticks. A second generator
    # supplies the tail so the next layout still starts with the same noise.
    torch.random.default_generator.manual_seed(info["initial_seed"])
    tail = torch.Generator().manual_seed(info["tail_seed"])
    h = hashlib.sha256()
    for sensors, motors, variety in cfg.batches():
        env = practice.Practice(BATCH, EDGES[1], sensors, motors, "cpu", variety=variety, fast=cfg.fast)
        price = torch.rand_like(env.elapsed).fill_(info["price"])
        draws = torch.rand((EDGES[1] // 2, BATCH, 2))
        if extended:
            draws = extend(env, draws, tail)
        recipe = replace(
            cfg,
            sensors=sensors,
            motors=motors,
            variety=variety,
            availability=info["availability"],
            steps=EDGES[-1] if extended else EDGES[1],
            auxiliary=0.0 if extended else cfg.auxiliary,
        )
        fingerprint(h, vars(env))
        fingerprint(h, {"draws": draws, "quote": price})
        yield env, recipe, price, draws, h.hexdigest()


def simulate(net, cfg, info, *, extended, after=None):
    from . import online

    if after is not None and (not extended or after not in ("always", "once") or cfg.clock != "online"):
        raise ValueError("The reading intervention requires a continued ordinary training world")
    for env, recipe, price, draws, digest in worlds(cfg, info, extended=extended):
        if after is not None:
            # Modify only the evaluation comparison draw after 64 ticks. A
            # uniform < probability test now succeeds even at p=0, or fails
            # even at p=1. The original delivery column and price stay intact.
            draws = draws.clone()
            draws[EDGES[1] // 2 :, :, 0] = -1 if after == "always" else 1
        _, stats, reward, requests = online.trajectory(net, env, recipe, price=price, draws=draws)
        if reward.mean() != stats[0] or requests.mean() != stats[-1]:
            raise ValueError("Trace disagrees with training metrics")
        yield (reward.numpy(), requests.numpy(), env.near[:, 0].numpy(), env.drift.any(dim=1).numpy(), digest)


def measure(case, i, *, after=None):
    import torch

    from .cell import Loop

    source = SOURCES[case]
    source.model(case, i)
    # Validate the actual training recipe above. Replay all controllers on
    # the original short worlds, even when they trained on longer ones.
    cfg = replace(source.schedule(case, i), batch=BATCH, steps=EDGES[1], clock="online")
    info = identity(case, i)
    if (cfg.batch, cfg.steps, len(cfg.batches()), cfg.clock) != (BATCH, EDGES[1], LAYOUTS, "online"):
        raise ValueError("Unrecognized Practice layout")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        net = Loop(cfg.width, attention=bool(cfg.attention), change=cfg.change).eval()
        with np.load(source.path(case, i), allow_pickle=False) as data:
            net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
        reference = list(simulate(net, cfg, info, extended=False))
        long = list(simulate(net, cfg, info, extended=True, after=after))
    for short, extended in zip(reference, long, strict=True):
        for original, seq in zip(short[:4], extended[:4], strict=True):
            np.testing.assert_array_equal(original, seq[: len(original)])
    return {
        "reward": np.stack([bins(row[0], 1) for row in long]),
        "requests": np.stack([bins(row[1], 2) for row in long]),
        "stabilize": np.stack([row[2] for row in long]),
        "drifting": np.stack([row[3] for row in long]),
        "tape": long[-1][-1],
    }


def check(data):
    shape = (LAYOUTS, BATCH)
    for k in FIELDS:
        v = data[k]
        if v.shape != (*shape, len(EDGES) - 1) or not np.isfinite(v).all() or (np.abs(v) > 1).any():
            raise ValueError("Missing or invalid Practice measurements")
    n = data["requests"] * (np.diff(EDGES) // 2)
    if (n < 0).any() or not np.allclose(n, np.rint(n), atol=1e-10, rtol=0):
        raise ValueError("A life must contain whole requests")
    for k in ("stabilize", "drifting"):
        v = data[k]
        if v.shape != shape or v.dtype != bool:
            raise ValueError("Invalid type of physical world")
    if (data["stabilize"] & data["drifting"]).any() or not data["stabilize"].any():
        raise ValueError("Stabilization goals must stay at the origin")
    tape = str(data["tape"])
    if len(tape) != 64 or set(tape) - set("0123456789abcdef"):
        raise ValueError("Invalid Practice tape identity")


def read(case, i):
    info = identity(case, i)
    fields = (*FIELDS, "stabilize", "drifting", "tape")
    with np.load(path(case, i), allow_pickle=False) as saved:
        if set(saved) != {*fields, *info} or any(not np.array_equal(saved[k], v) for k, v in info.items()):
            raise ValueError("Changed model or measurement conditions")
        data = {k: saved[k] for k in fields}
    check(data)
    return data


def collect(case, i, *, resume, replay):
    dest = path(case, i)
    if replay:
        expected = read(case, i)
    elif dest.exists():
        if not resume:
            raise FileExistsError(dest)
        read(case, i)
        return
    data = measure(case, i)
    check(data)
    if replay:
        for k, v in data.items():
            np.testing.assert_array_equal(v, expected[k])
    else:
        archive.output(dest, **identity(case, i), **data)
        read(case, i)
    print("Replayed" if replay else "Measured", dest.name, flush=True)


def validate():
    files = {path(k, i) for k, i in product(CASES, FITS)}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Missing or unexpected Practice measurements")
    for i in FITS:
        reference = read(CASES[0], i)
        for k in CASES:
            SOURCES[k].model(k, i)
            trial = read(k, i)
            if any(not np.array_equal(trial[f], reference[f]) for f in ("tape", "stabilize", "drifting")):
                raise ValueError("Mismatched Practice worlds, price or draws")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def average(row, period):
    """Use physical duration for unequal bins and leave individual lives intact."""
    start, stop = PERIODS[period]
    selection = slice(EDGES.index(start), EDGES.index(stop))
    return np.average(row[..., selection], weights=np.diff(EDGES)[selection], axis=-1)


def describe(items, *, fields=FIELDS):
    output = {}
    for group in GROUPS:

        def mask(row, group=group):
            if group == "all":
                return np.ones_like(row["stabilize"])
            if group == "stationary":
                return ~row["drifting"]
            return row["stabilize"]

        masks = [mask(row) for row in items]
        group_result = {"worlds": sum(int(x.sum()) for x in masks)}
        for field in fields:
            # One fit supplies exactly one vote even for unequal subgroup sizes.
            curves = np.stack([row[field][included].mean(0) for row, included in zip(items, masks, strict=True)])
            if not np.isfinite(curves).all():
                raise ValueError("Missing world group")
            periods = {period: average(curves, period) for period in PERIODS}
            group_result[field] = {
                "curve": curves.mean(0).tolist(),
                "blocks": {period: v.tolist() for period, v in periods.items()},
                **{period: float(v.mean()) for period, v in periods.items()},
            }
        output[group] = group_result
    return output


def summary():
    return {k: describe([read(k, i) for i in FITS]) for k in CASES}


def results(study):
    from .tables import number, table

    labels = {"all": "All worlds", "stationary": "No continuous target drift", "stabilize": "Stabilization"}

    def wins(k, g, p):
        def scores(case):
            return np.array(study[case][g]["reward"]["blocks"][p])

        return int((scores(k) > scores("longer")).sum())

    def row(k, g):
        metrics = study[k][g]
        return [LABELS[k], *(number(metrics[field][p], 5) for field in FIELDS for p in PERIODS)]

    text = [
        "# What happens when the same training worlds run for longer?",
        "[Diagnostic design](practice-length-design.md) · [Reading schedules](cadence.md) · [Rate and delivery](refit.md)",
        "The first 2.56 seconds exactly reproduce a separate short rollout in each generated world. Then the original bodies keep moving until 20 seconds. All readings requested here arrive. Requests are the fraction of optional midpoint calls taken.",
        table(
            "Training|First 2.56 s|Full 20 s|Last 10 s|Requests first|Requests full|Requests late",
            [row(k, "all") for k in CASES],
        ),
        "## Did the larger model still lead?",
        "Each entry compares the wider controller against Longer, paired by training seed. The two subsets overlap. A non-drifting target can still jump once. The stabilization subset always has a fixed target.",
        table(
            "Worlds|Lives per policy|Training|First 2.56 s gain|Wins / 8|Full gain|Wins / 8|Late gain|Wins / 8",
            [
                [
                    labels[g],
                    str(study[k][g]["worlds"]),
                    LABELS[k],
                    *[
                        item
                        for p in PERIODS
                        for item in (
                            number(study[k][g]["reward"][p] - study["longer"][g]["reward"][p], 5),
                            str(wins(k, g, p)),
                        )
                    ],
                ]
                for g in GROUPS
                for k in CASES[1:]
            ],
        ),
        "## The same lives through time",
        "Every row averages the same layouts and starts. Values in parentheses are request fractions. The bin boundary at 10 seconds allows an exact late average.",
        table(
            "Seconds|" + "|".join(LABELS.values()),
            [
                [
                    f"{start * 0.04:.2f}–{end * 0.04:.2f}",
                    *(
                        f"{number(study[k]['all']['reward']['curve'][j], 5)} ({study[k]['all']['requests']['curve'][j]:.3f})"
                        for k in CASES
                    ),
                ]
                for j, (start, end) in enumerate(pairwise(EDGES))
            ],
        ),
        "Six paired fits suggested the comparison. Two more complete the original width study. Three settings share the same goal-trained wide parents. Three more continue the original online weights for another 1,536 updates. Treat all these differences as exploratory. The extension adds no new scheduled switches. Later states, time since a disturbance and accumulated experience all change together. Lower requests could be a cause, a response or both. These data cannot identify a fault in memory or replace testing on other bodies.",
    ]
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    for i, k in product(args.fits, args.cases):
        collect(k, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
