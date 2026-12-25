"""Vary only the random input to the shared motor columns at a fixed physical clock."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import motion_check
from . import archive, cohort, compute, external, policy, statistics, streaming, utility

ROOT = cohort.FOLDER / "motor-noise"
CASES = ("direct", "physics", "mixed")
METHODS = ("usual", "fast", "slow", "fixed", "zero", "shared")
LABELS = ("80 ms", "40 ms", "160 ms", "Fixed by wire", "Zero", "Shared at 80 ms")
FIELDS = (*streaming.FIELDS, "spread", "peak_spread")
PRICE = 0.25
CYCLES = 250


def starts(i):
    offset = 730000 + cohort.LIVES * cohort.FITS.index(i)
    return tuple(range(offset, offset + cohort.LIVES))


def path(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unregistered motor noise comparison")
    return ROOT / "trials" / f"{case}-{i}.npz"


def source(case, i):
    path(case, i)
    return external.source(case, i)


def schedule(stream, method, cycles):
    """Reserve the same number of draws from every wire, even if some are unused."""
    if method not in METHODS or type(cycles) is not int or cycles < 1:
        raise ValueError("Expected a schedule and a positive number of cycles")
    # Reserve the original RNG prefix for the ordinary 80 ms boundaries.
    # Extra midpoint draws must never change a later boundary draw.
    tape = np.stack([g.uniform(-1, 1, (2 * cycles, stream.u.shape[1])) for g in stream.rng], 1).astype(np.float32)
    first = tape[:cycles]
    if method == "slow":
        first = first[np.arange(cycles) // 2 * 2]
    elif method == "fixed":
        first = np.broadcast_to(first[0], first.shape)
    elif method == "zero":
        first = np.zeros_like(first)
    elif method == "shared":
        first = np.broadcast_to(first[..., :1], first.shape)
    return np.stack((first, tape[cycles:] if method == "fast" else first), 1)


def visit(net, body, seeds, delay, method, *, cycles=CYCLES, replay=False):
    """Use a real packet every 40 ms. Keep both samples and commands per 80 ms cycle."""
    if delay not in archive.DELAYS or not len(seeds):
        raise ValueError("Expected known lag and at least one start")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = policy.Stream(net, len(worlds[0].observation), worlds[0].motors, seeds)
    tape = schedule(driver, method, cycles)
    commands = np.empty_like(tape)
    rewards = np.empty(tape.shape[:-1])
    requests = np.empty((cycles, len(seeds)), np.float32)
    counts = np.zeros(requests.shape, np.uint8)
    pending = np.zeros_like(driver.u)
    feedback = np.zeros(len(seeds))
    for t, pair in enumerate(tape):
        for half, noise in enumerate(pair):
            x = np.stack([world.observation for world in worlds])
            driver.receive(x, feedback, noise=noise, elapsed=0.5 if t or half else 1.0, price=PRICE)
            if half == 0:
                requests[t] = driver.request()
            counts[t] += driver.calls.astype(np.uint8)
            action = driver.issue()
            commands[t, half] = action
            feedback = compute.move(worlds, pending if delay else action, 2)
            pending = action
            rewards[t, half] = feedback

    first, second = commands[:, 0], commands[:, 1]
    reward = np.repeat(rewards.mean(1), 4, axis=0)
    spread = np.ptp(commands, axis=-1)
    values = np.stack(
        (
            reward.mean(0),
            reward[:250].mean(0),
            reward[len(reward) // 2 :].mean(0),
            [world.crashes for world in worlds],
            (0.5 * (first**2 + second**2).mean(-1)).mean(0, dtype=float),
            counts.mean(0),
            requests.mean(0, dtype=float),
            np.abs(second - first).mean(-1).mean(0, dtype=float),
            spread.mean((0, 1), dtype=float),
            spread.max((0, 1)),
        ),
        axis=-1,
    )
    if replay and method == "usual":
        other, calls = streaming.rollout(
            net, body, seeds, delay, price=PRICE, schedule=np.full(counts.shape, 2), length=cycles
        )
        np.testing.assert_array_equal(counts, calls)
        np.testing.assert_array_equal(values[:, : len(streaming.FIELDS)], other)
    return values, external.fingerprint(commands, rewards)


def _run(args):
    case, i, method, body, delay, replay = args
    return visit(source(case, i)[0], body, starts(i), delay, method, cycles=CYCLES, replay=replay)


def identity(case, i):
    return {
        "case": case,
        "fit": i,
        "init": utility.FITS[cohort.FITS.index(i)] if case == "mixed" else i,
        "source": source(case, i)[1],
        "starts": starts(i),
        "bodies": archive.BODIES,
        "motors": tuple(motion_check.body(name, 0).motors for name in archive.BODIES),
        "delays": archive.DELAYS,
        "methods": METHODS,
        "fields": FIELDS,
        "cycles": CYCLES,
        "price": PRICE,
        "clock_ms": 40,
        "draws": "80 ms boundary prefix, then independent midpoint draws",
    }


def check(case, i, rows):
    meta = identity(case, i)
    if set(rows) != set(meta) | {"values", "traces"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Different checkpoint, motor noise schedule or starts")
    v, traces = rows["values"], rows["traces"]
    shape = (len(METHODS), len(archive.BODIES), len(archive.DELAYS))
    if (
        v.shape != (*shape, len(meta["starts"]), len(FIELDS))
        or not np.isfinite(v).all()
        or np.any(abs(v[..., :3]) > 1.00001)
        or np.any(v[..., 3:] < 0)
        or np.any(v[..., 3] % 1)
        or np.any(v[..., 4] > 1.00001)
        or np.any(v[..., 5] != 2)
        or np.any(v[..., 6] > 1)
        or np.any(v[..., 7:] > 2.00001)
        or np.any(v[..., -2] > v[..., -1])
        or traces.shape != shape
        or traces.dtype.kind != "U"
        or np.any(np.char.str_len(traces) != 64)
    ):
        raise ValueError("Invalid motor noise measurements")
    single = np.asarray(meta["motors"]) == 1
    if np.any(v[:, single, ..., -2:]) or any(
        not np.array_equal(a[0, single], a[METHODS.index("shared"), single]) for a in (traces, v)
    ):
        raise ValueError("Sharing one wire's draw changed a single-motor visit")


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(case, i, rows)
    return rows


def collect(pool, case, i, *, resume, replay):
    dest = path(case, i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(case, i)
        return
    saved = read(case, i) if replay else None
    rows = identity(case, i)
    jobs = product([case], [i], METHODS, archive.BODIES, archive.DELAYS, [replay])
    shape = (len(METHODS), len(archive.BODIES), len(archive.DELAYS))
    for k, values in zip(("values", "traces"), zip(*pool.map(_run, jobs), strict=True), strict=True):
        a = np.stack(values)
        rows[k] = a.reshape(*shape, *a.shape[1:])
    check(case, i, rows)
    if replay:
        for k in ("values", "traces"):
            np.testing.assert_array_equal(rows[k], saved[k])
    else:
        archive.output(dest, **rows)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    files = set()
    for case, i in product(CASES, cohort.FITS):
        read(case, i)
        files.add(path(case, i))
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected motor noise inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(v, motors):
    """Keep both lags, all selected bodies and starts together within a paired block."""
    motors = np.asarray(motors)
    if motors.shape != (len(archive.BODIES),) or v.shape != (
        len(cohort.FITS),
        len(METHODS),
        len(archive.BODIES),
        len(archive.DELAYS),
        cohort.LIVES,
        len(FIELDS),
    ):
        raise ValueError("Incomplete paired motor noise study")
    main = np.isin(archive.BODIES, streaming.MAIN)
    groups = {"main": main, "transfer": ~main, "single": motors == 1, "multiple": motors > 1}
    out = {}
    for j, k in enumerate(METHODS):
        row = v[:, j]
        out[k] = {}
        for group, mask in groups.items():
            subset = row[:, mask]
            avg = subset.mean(axis=(0, 1, 2, 3))
            out[k][group] = {
                **{field: float(avg[i]) for i, field in enumerate(FIELDS) if field not in ("request", "peak_spread")},
                "peak_spread": float(subset[..., -1].max()),
                "delays": subset[..., 0].mean((0, 1, 3)).tolist(),
                "change": statistics.effect(subset[..., 0], v[:, 0][:, mask][..., 0]),
            }
        out[k]["bodies"] = dict(zip(archive.BODIES, row[..., 0].mean((0, 2, 3)).tolist(), strict=True))
    return out


def summary():
    out = {}
    for case in CASES:
        rows = [read(case, i) for i in cohort.FITS]
        out[case] = summarize(np.stack([r["values"] for r in rows]), rows[0]["motors"])
    return out


def results(study):
    from .tables import estimate, label, number, table

    text = [
        "# Does the network need fresh random inputs to control different motors?",
        "[Protocol](motor-noise-design.md) · [One shared controller](architecture.md) · [Overview](README.md)",
        (
            "Each wire normally receives a fresh independent random value every 80 ms. The same network gets a real "
            "reading and acts every 40 ms in every condition. Each row changes only the random input, with fixed "
            "weights throughout. The values describe whole 20-second visits at 0 and 40 ms motor lag."
        ),
        (
            "Changes compare the same trained file with its usual 80 ms draws. Intervals resample the twelve paired "
            "training blocks. Wins count blocks with higher mean reward on the seven main bodies. The four additional "
            "bodies have a separate score. These comparisons are exploratory."
        ),
    ]
    for case, rows in study.items():
        items = [(title, rows[k]) for k, title in zip(METHODS, LABELS, strict=True)]
        text.extend(
            [
                "## " + label(case),
                table(
                    "Input|Main|0 ms|40 ms|Main change [95% interval]|Wins|Other four|Other change [95% interval]",
                    (
                        (
                            title,
                            number(a["mean"]),
                            *(number(x) for x in a["delays"]),
                            estimate(a["change"]),
                            a["change"]["positive"],
                            number(b["mean"]),
                            estimate(b["change"]),
                        )
                        for title, row in items
                        for a, b in [(row["main"], row["transfer"])]
                    ),
                ),
                "### Does it still drive the motors differently?",
                (
                    "Here all eleven bodies are grouped by motor count. Spread measures the largest minus the smallest "
                    "output at the same instant, averaged across time and visits on multi-motor bodies. Peak is the largest "
                    "such gap observed anywhere on them. Shared must reproduce the usual schedule on single-motor bodies."
                ),
                table(
                    "Input|One motor|Change [95% interval]|Multiple motors|Change [95% interval]|Spread|Peak",
                    (
                        (
                            title,
                            number(a["mean"]),
                            estimate(a["change"]),
                            number(b["mean"]),
                            estimate(b["change"]),
                            number(b["spread"], 6),
                            number(b["peak_spread"], 6),
                        )
                        for title, row in items
                        for a, b in [(row["single"], row["multiple"])]
                    ),
                ),
                "### Activity on the seven main bodies",
                (
                    "Early estimates the first five seconds from 80 ms averages. Late covers the last ten. Failures are events per visit. Power "
                    "is the mean squared motor command. Revision measures the average absolute change from the first command "
                    "to the second within an 80 ms cycle."
                ),
                table(
                    "Input|Early|Late|Failures|Power|Revision",
                    (
                        (
                            title,
                            *(number(row["main"][key]) for key in ("early", "late", "crashes", "power", "revision")),
                        )
                        for title, row in items
                    ),
                ),
                table(
                    "Body|" + "|".join(LABELS),
                    ((label(body), *(number(row["bodies"][body]) for _, row in items)) for body in archive.BODIES),
                ),
            ]
        )
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(set(keys)) != len(keys) for keys in (args.cases, args.fits)):
        parser.error("Use positive job count and distinct cases and fits")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, case in product(args.fits, args.cases):
            collect(pool, case, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
