"""Evaluate the effect of transmitted command strength. Never imported by a controller."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from ...watch.experiment import MODELS, make_body
from . import archive, cohort, statistics
from . import endurance as live
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "motor-strength"
CASES = ("physics", "long_mixed", "long_changing")
GAINS = (1.0, 0.5, 0.25)
METHODS = ("original", "half", "quarter", "exchange", "zero")
DONORS = np.arange(live.STARTS.shape[1]) ^ 1
SHAPE = (len(CASES), len(METHODS), *live.DIMENSIONS[1:])
FIELDS = ("reward", "events", "power")
KEYS = ("values", "failures", "commands", "outcomes")


def record(block):
    return ROOT / live.path(block).name


def identity(i, files):
    return {
        **live.metadata(i, files),
        "rounds": 1,
        "cases": CASES,
        "fields": FIELDS,
        "original": archive.digest(live.path(i)),
        "methods": METHODS,
        "gains": GAINS,
        "donors": DONORS,
    }


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.asarray(a, dtype="<f8").tobytes())
    return np.frombuffer(digest.digest(), np.uint8)


def trial(body, seed, delay, *, net=None, gain=1.0, tape=None):
    """The brain remembers its issued command. Only the simulator changes the response."""
    if body not in live.BODIES or delay not in archive.DELAYS or gain not in GAINS:
        raise ValueError("Unexpected motor condition")
    world = make_body(body, seed, False)
    pending = np.zeros(world.motors)
    if net is not None:
        if tape is not None:
            raise ValueError("A live run cannot receive another controller's commands")
        driver = Rhythm(net, len(world.observation), world.motors, [seed])
        feedback = np.zeros(1)
    else:
        if gain != 1.0 or tape is None or tape.shape != (2 * live.FRAMES, world.motors):
            raise ValueError("Replay requires the complete transmitted command tape")
    sent = []
    rewards = []
    totals = [0]

    def move(u):
        nonlocal pending
        sent.append(u.copy())
        actual = pending if delay else u
        pending = sent[-1]
        return world.step(actual, ticks=2)

    for t in range(live.FRAMES):
        if net is None:
            a = move(tape[2 * t])
            b = move(tape[2 * t + 1])
        else:
            first = driver.start(world.observation[None], feedback, requests=[True])
            a = move(first[0] * gain)
            second = driver.middle(world.observation[None], [a])
            b = move(second[0] * gain)
            _, feedback = driver.complete(np.array([b]))
        rewards.append((a + b) * 0.5)
        totals.append(world.crashes)
    transmitted = np.stack(sent)
    events = np.diff(totals)
    if not np.isin(events, (0, 1)).all():
        raise ValueError("Unexpected failure count")
    row = np.array([np.mean(rewards), totals[-1], np.mean(transmitted.astype(float) ** 2)])
    stats = row, events.astype(np.uint8), fingerprint(transmitted), fingerprint(rewards, events)
    return stats, transmitted


def pair(job):
    body, seeds, delay = job
    motors = make_body(body, seeds[0], False).motors
    zero = np.zeros((2 * live.FRAMES, motors))
    idle = [trial(body, s, delay, tape=zero)[0] for s in seeds]
    records = []
    for case in CASES:
        net = MODELS[live.PRESETS[case]].load("frozen", seeds[0]).model
        live_rows = [[trial(body, s, delay, net=net, gain=g) for s in seeds] for g in GAINS]
        original = live_rows[0]
        swapped = []
        for j, s in enumerate(seeds):
            replay, _ = trial(body, s, delay, tape=original[j][1])
            for a, b in zip(replay, original[j][0], strict=True):
                np.testing.assert_array_equal(a, b)
            swapped.append(trial(body, s, delay, tape=original[1 - j][1])[0])
        for rows in live_rows:
            records.extend(row for row, _ in rows)
        records.extend(swapped)
        records.extend(idle)
    return tuple(np.stack(a).reshape(len(CASES), len(METHODS), 2, *a[0].shape) for a in zip(*records, strict=True))


def check(arrays, original):
    values, events, commands, outcomes = arrays
    if (
        values.shape != (*SHAPE, len(FIELDS))
        or values.dtype != np.float64
        or not np.isfinite(values).all()
        or (np.abs(values[..., 0]) > 1.00001).any()
        or (values[..., 2] < 0).any()
        or (values[..., 2] > 1.00001).any()
        or events.shape != (*SHAPE, live.FRAMES)
        or events.dtype != np.uint8
        or (events > 1).any()
        or not np.array_equal(events.sum(-1), values[..., 1])
        or any(a.shape != (*SHAPE, 32) or a.dtype != np.uint8 or not a.any(-1).all() for a in (commands, outcomes))
    ):
        raise ValueError("Invalid motor trial axes or values")
    for j, k in enumerate(CASES):
        v = tuple(live.PRESETS).index(k)
        if not np.array_equal(values[j, 0], original[0][v, ..., 0, :][..., [0, 3, 4]]) or not np.array_equal(
            events[j, 0], original[1][v, ..., 0, :]
        ):
            raise ValueError("Original differs from the viewer")
    for a in arrays:
        if not np.all(a[:, -1] == a[0, -1]):
            raise ValueError("Zero response must be independent of the network")
    if (
        (values[:, -1, ..., 2] != 0).any()
        or not np.array_equal(commands[:, 3], commands[:, 0][:, DONORS])
        or not np.array_equal(values[:, 3, ..., 2], values[:, 0, ..., 2][:, DONORS])
    ):
        raise ValueError("Control tapes do not match")
    for j, b in enumerate(live.BODIES):
        if b not in statistics.FAILURES and events[:, :, :, j].any():
            raise ValueError("Unexpected failures")


def read(i, files):
    meta = identity(i, files)
    with np.load(record(i), allow_pickle=False) as data:
        if set(data) != {*meta, *KEYS} or any(not np.array_equal(data[k], v) for k, v in meta.items()):
            raise ValueError("Different intervention files, wires or starts")
        arrays = tuple(data[k] for k in KEYS)
    check(arrays, live.read(i, files))
    return arrays


def collect(pool, i, files, *, replay, resume):
    dest = record(i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i, files)
        return
    old = read(i, files) if replay else None
    original = live.read(i, files)
    seeds = live.STARTS[i].tolist()
    jobs = list(product(range(0, len(seeds), 2), live.BODIES, archive.DELAYS))
    tasks = {
        (j, b, d): pool.submit(pair, (b, seeds[j : j + 2], d)) for j, b, d in sorted(jobs, key=lambda q: q[1] != "quad")
    }
    columns = zip(*(tasks[j].result() for j in jobs), strict=True)
    arrays = []
    for col in columns:
        # Stack pair, body and delay to the right of the file and treatment.
        a = np.stack(col, axis=2).reshape(*SHAPE[:2], len(seeds) // 2, *SHAPE[3:], *col[0].shape[2:])
        arrays.append(np.moveaxis(a, 5, 3).reshape(*SHAPE, *col[0].shape[3:]))
    check(arrays, original)
    if replay:
        for a, b in zip(arrays, old, strict=True):
            np.testing.assert_array_equal(a, b)
    else:
        archive.output(dest, **identity(i, files), **dict(zip(KEYS, arrays, strict=True)))
        read(i, files)
    print("Replayed" if replay else "Measured", "motor response", i, flush=True)


def validate():
    inventory = {record(i) for i in live.BLOCKS}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Missing or unexpected motor response files")
    files = live.identities()
    for i in live.BLOCKS:
        read(i, files)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def describe(values, events):
    # Axes within each method: block, start, body, delay. Never resample frames.
    if values.shape != (len(live.BLOCKS), *SHAPE, len(FIELDS)) or events.shape != (*values.shape[:-1], live.FRAMES):
        raise ValueError("Unexpected motor study axes")
    out = {}
    for j, k in enumerate(CASES):
        results = {}
        base = values[:, j, 0, ..., 0]
        for m, method in enumerate(METHODS):
            v = values[:, j, m]
            r = v[..., 0]
            counted = {}
            for b in statistics.FAILURES:
                p = live.BODIES.index(b)
                frames = events[:, j, m, :, p]
                # Score the end of the first frame reporting the event, capped at 20 s.
                first = np.where(frames.any(-1), frames.argmax(-1) + 1, live.FRAMES)
                counted[b] = {
                    "clear": int((~frames.any(-1)).sum()),
                    "seconds": float(first.mean() * live.SECONDS),
                    "events": int(frames.sum()),
                }
            results[method] = {
                "reward": float(r.mean()),
                "power": float(v[..., 2].mean()),
                "change": statistics.effect(r, base),
                "failures": counted,
                "bodies": dict(zip(live.BODIES, r.mean((0, 1, 3)).tolist(), strict=True)),
            }
        out[k] = results
    return out


def summary():
    files = live.identities()
    data = [read(i, files) for i in live.BLOCKS]
    return describe(np.stack([v for v, *_ in data]), np.stack([r[1] for r in data]))


def results(studies):
    from .tables import estimate, label, number, table

    parts = [
        "# Do weaker commands prevent crashes?",
        "[Design and limits](motor-strength-design.md) · [Eight rounds](endurance.md) · [Viewer files](live.md)",
        "We revisit the first 20 seconds of the same seven bodies, two delays and 96 starts. The original, half and quarter conditions let the controller react to new measurements. Half and quarter reduce the response to every command at the motor. Exchange transmits the full recorded commands of another visit on the same body and delay. Zero sends only zeroes. A rotor can still produce thrust at zero.",
        "Each original first round reproduced its recorded reward, squared command magnitude and failures. Replaying a visit's own commands reproduced every frame reward and event exactly. Exchange uses the same tapes in a different order. It changes their match to the initial state, wiring and disturbances together. The average squared command covers transmitted values before applying the 40 ms queue.",
        "These are exploratory comparisons on the starts that prompted the question. Intervals resample the twelve paired groups of starts. Per body there are 192 visits. First failure is the mean time through the first failing frame, capped at 20 seconds. A final-frame failure counts against the number of clear visits.",
    ]
    for k in CASES:
        rows = studies[k]
        parts += [
            "## " + live.LABELS[k],
            table(
                "Motor response|Mean reward|Change vs original [95% interval]|Mean squared command",
                [
                    [
                        label(m),
                        number(r["reward"]),
                        estimate(r["change"]) if m != "original" else "—",
                        number(r["power"]),
                    ]
                    for m, r in rows.items()
                ],
            ),
            table(
                "Response|" + "|".join(map(label, live.BODIES)),
                [[label(m), *(number(r["bodies"][b]) for b in live.BODIES)] for m, r in rows.items()],
            ),
            table(
                "Body|Response|First failure (s)|Clear visits / 192|Events",
                [
                    [label(b), label(m), number(f["seconds"], 2), f["clear"], f["events"]]
                    for b in statistics.FAILURES
                    for m in METHODS
                    for f in (rows[m]["failures"][b],)
                ],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--blocks", type=int, nargs="+", choices=live.BLOCKS, default=live.BLOCKS)
    args = parser.parse_args()
    if args.replay and args.resume:
        parser.error("Replay always requires all selected measurements")
    files = live.identities()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i in args.blocks:
            collect(pool, i, files, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
