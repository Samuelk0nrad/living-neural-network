"""Eight consecutive rounds with the actual fixed viewer policies on paired starts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from ...watch.experiment import Pilot
from . import archive, cohort, duration_fixed, installed, statistics, streaming

ROOT = cohort.FOLDER / "endurance"
STARTS = np.arange(1260000, 1260096).reshape(12, 8)
PRESETS = {
    **{k: installed.PRESETS[k] for k in (*installed.CONTROLS, "physics", "mixed")},
    "long": "r12-long",
    "long_mixed": "r12-long-mixed",
    "long_changing": "r12-long-changing",
}
LABELS = dict(zip(PRESETS, ("Fit 460", "Rank", "Joint", "Mixed", "Long", "Long Mixed", "Long Changing"), strict=True))
BODIES = streaming.MAIN
BLOCKS = tuple(range(len(STARTS)))
ROUNDS = 8
FRAMES = 250
SECONDS = 0.08
OUTCOMES = ("values", "events", "fingerprints")
DIMENSIONS = (len(PRESETS), STARTS.shape[1], len(BODIES), len(archive.DELAYS))


def identities():
    def direct(case, agent):
        if case == "physics":
            return installed.direct_file(case, agent)
        return duration_fixed.direct_file(case, agent)

    files = installed.Comparison(ROOT, STARTS, PRESETS, direct)
    return json.dumps(installed.identities(files), sort_keys=True)


def path(block):
    if block not in BLOCKS:
        raise ValueError("Unknown group of starts")
    return ROOT / f"visits-{block:02d}.npz"


def metadata(block, files):
    return {
        "files": files,
        "cases": tuple(PRESETS),
        "starts": STARTS[block],
        "bodies": BODIES,
        "delays": archive.DELAYS,
        "rounds": ROUNDS,
        "frames": FRAMES,
        "seconds": SECONDS,
        "fields": archive.RESULTS,
        "counted": statistics.FAILURES,
    }


def visit(job):
    """Match Experiment.step on one body. Only score keeping begins anew at each window."""
    case, seed, body, delay = job
    if delay not in archive.DELAYS or body not in BODIES:
        raise ValueError("Unexpected visit")
    pilot = Pilot([body], PRESETS[case], "frozen", seed, False, delay=delay // 20)
    totals, inputs, rows = [0], [], []
    digest = hashlib.sha256()

    def trace(row):
        totals.append(row["totalCrashes"])
        inputs.append((*row["readings"], row["reward"]))

    for visit_id in range(ROUNDS):
        values, actions, menus = installed.window(pilot, case, seed, visit_id, trace=trace)
        rows.append(values)
        digest.update(bytes.fromhex(actions))
        digest.update(bytes.fromhex(menus))
    digest.update(np.asarray(inputs, dtype="<f8").tobytes())
    events = np.diff(totals).reshape(ROUNDS, FRAMES)
    if not np.isin(events, (0, 1)).all():
        raise ValueError("Unexpected number of failures in a frame")
    return np.asarray(rows, dtype=np.float64), events.astype(np.uint8), np.frombuffer(digest.digest(), np.uint8)


def check(values, events, fingerprints):
    shape = (*DIMENSIONS, ROUNDS)
    if (
        values.shape != (*shape, len(archive.RESULTS))
        or values.dtype != np.float64
        or not np.isfinite(values).all()
        or (np.abs(values[..., :3]) > 1.00001).any()
        or (values[..., 4] < 0).any()
        or (values[..., 4] > 1.00001).any()
        or events.shape != (*shape, FRAMES)
        or events.dtype != np.uint8
        or (events > 1).any()
        or fingerprints.shape != (*DIMENSIONS, 32)
        or fingerprints.dtype != np.uint8
        or not fingerprints.any(-1).all()
    ):
        raise ValueError("Unexpected live endurance measurements")
    if not np.array_equal(events.sum(-1), values[..., 3]):
        raise ValueError("Frame counts disagree with the viewer's per-round counts")
    for j, b in enumerate(BODIES):
        if b not in statistics.FAILURES and events[:, :, j].any():
            raise ValueError("Unregistered failure mechanism")


def read(block, files):
    meta = metadata(block, files)
    with np.load(path(block), allow_pickle=False) as data:
        if set(data) != {*meta, *OUTCOMES} or any(not np.array_equal(data[k], v) for k, v in meta.items()):
            raise ValueError("Changed viewer files, timing or starts")
        arrays = tuple(data[k] for k in OUTCOMES)
    check(*arrays)
    return arrays


def collect(pool, block, files, *, replay, resume):
    dest = path(block)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(block, files)
        return
    original = read(block, files) if replay else None
    starts = STARTS[block].tolist()
    jobs = list(product(PRESETS, starts, BODIES, archive.DELAYS))
    # Launch expensive tasks first, then restore the registered axes before saving.
    runs = {j: pool.submit(visit, j) for j in sorted(jobs, key=lambda x: (x[2] != "quad", x[0] != "rank"))}
    columns = zip(*(runs[j].result() for j in jobs), strict=True)
    arrays = tuple(np.stack(col).reshape(*DIMENSIONS, *col[0].shape) for col in columns)
    check(*arrays)
    if replay:
        for a, b in zip(arrays, original, strict=True):
            np.testing.assert_array_equal(a, b)
    else:
        archive.output(dest, **metadata(block, files), **dict(zip(OUTCOMES, arrays, strict=True)))
        read(block, files)
    print("Replayed" if replay else "Measured", "eight viewer rounds", block, flush=True)


def validate():
    inventory = {path(i) for i in BLOCKS}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Missing or unexpected viewer rounds")
    files = identities()
    for i in BLOCKS:
        read(i, files)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def failures(events):
    # A final-frame fall and a visit without a fall both contribute 160 seconds.
    # Keep event-free fractions separately so censoring is unambiguous.
    frames = events.reshape(*events.shape[:-2], ROUNDS * FRAMES)
    first = np.where(frames.any(-1), frames.argmax(-1) + 1, frames.shape[-1])
    clean = [float((~frames[..., : k * FRAMES].any(-1)).mean()) for k in (1, 4, 8)]
    return {
        "visits": int(first.size),
        "seconds": float(first.mean() * SECONDS),
        "free": clean,
        "events": int(frames.sum()),
        "later": int(frames.sum()) - int(frames.any(-1).sum()),
    }


def describe(reward, events):
    # Axes are group, file, start, body, delay, round, then frame for events.
    if reward.shape != (len(BLOCKS), *DIMENSIONS, ROUNDS) or events.shape != (*reward.shape, FRAMES):
        raise ValueError("Unexpected endurance axes")
    scores, late = {}, {}
    for j, k in enumerate(PRESETS):
        r = reward[:, j]
        late[k] = r[..., ROUNDS // 2 :].mean(axis=(1, 2, 3, 4))
        counted = {b: failures(events[:, j, :, BODIES.index(b)]) for b in statistics.FAILURES}
        scores[k] = {
            "rounds": r.mean((0, 1, 2, 3)).tolist(),
            "mean": float(r.mean()),
            "late": float(late[k].mean()),
            "delays": r[..., ROUNDS // 2 :].mean((0, 1, 2, 4)).tolist(),
            "bodies": dict(zip(BODIES, r.mean((0, 1, 3, 4)).tolist(), strict=True)),
            "failures": counted,
        }
    comparisons = statistics.family(
        {k: statistics.effect(late["long_changing"], late[k]) for k in ("rank", "fit460", "long_mixed")}
    )
    return {"visits": int(np.prod(reward.shape[:-1])), "scores": scores, "tests": comparisons}


def summary():
    files = identities()
    rows = [read(i, files) for i in BLOCKS]
    return describe(np.stack([v[..., 0] for v, _, _ in rows]), np.stack([e for _, e, _ in rows]))


def results(study):
    from .tables import estimate, label, number, table

    rows = study["scores"]
    parts = [
        "# Do the viewer controllers keep control for eight rounds?",
        "[Study and criteria](endurance-design.md) · [Failure counts](stability.md) · [Viewer](live.md) · [Reproduction](reproduce.md)",
        f"These are {study['visits']:,} uninterrupted 160-second visits using the seven installed files in this comparison. Each visits seven bodies with 96 starts and two motor delays. Each round is 20 seconds. At the boundary the viewer clears the score display and keeps the physical state, controller history and pending commands. A simulator fall or crash can still restart the body.",
        "## Reward over the last 80 seconds",
        "The primary comparison covers seconds 80–160. Each body and delay has equal weight. Fit 460 and Rank act every 80 ms. The direct controllers act every 40 ms. A change between those families includes the difference in control frequency.",
        table(
            "Viewer file|First 20 s|80–160 s|Late at 0 ms|Late at 40 ms|Whole 160 s",
            [
                [LABELS[k], *(number(a) for a in (v["rounds"][0], v["late"], *v["delays"], v["mean"]))]
                for k, v in rows.items()
            ],
        ),
        table(
            "Long Changing minus|Late reward change [95% interval]|Blocks up|Adjusted p|Cleared criteria",
            [
                [
                    LABELS[k],
                    estimate(v),
                    f"{v['positive']}/12",
                    number(v["adjusted"], 5),
                    "yes" if v["passed"] else "no",
                ]
                for k, v in study["tests"].items()
            ],
        ),
        "Intervals resample twelve groups of eight starts for the same files. Three one-sided paired tests share a Holm correction. These comparisons describe performance on new starts. They do not measure variation from retraining or replace the original qualification tests.",
        "## Each round in time order",
        table(
            "Viewer file|" + "|".join(f"{20 * i}–{20 * (i + 1)} s" for i in range(ROUNDS)),
            [[LABELS[k], *(number(a) for a in v["rounds"])] for k, v in rows.items()],
        ),
        "## Whole-visit reward by body",
        table(
            "Viewer file|" + "|".join(map(label, BODIES)),
            [[LABELS[k], *(number(v["bodies"][b]) for b in BODIES)] for k, v in rows.items()],
        ),
        "## First failure and subsequent events",
        "Only these three bodies count failures. Each row covers 192 visits. First event gives the mean time through the 80 ms frame containing the first crash or fall, capped at 160 seconds for visits with no event. A final-frame event counts as a failure. The final column counts failures after the first within each visit. These are descriptive readings of the same visits.",
    ]
    for body in statistics.FAILURES:

        def row(k, f):
            return [
                LABELS[k],
                number(f["seconds"], 2),
                *(f"{100 * q:.1f}%" for q in f["free"]),
                f["events"],
                f["later"],
            ]

        parts += [
            "### " + label(body),
            table(
                "Viewer file|First event (s)|Clear at 20 s|Clear at 80 s|Clear at 160 s|All events|Later events",
                [row(k, v["failures"][body]) for k, v in rows.items()],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--blocks", type=int, nargs="+", choices=BLOCKS, default=BLOCKS)
    args = parser.parse_args()
    if args.replay and args.resume:
        parser.error("Replay always requires all selected measurements")
    files = identities()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i in args.blocks:
            collect(pool, i, files, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
