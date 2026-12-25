"""Measure autonomous rover driving and replay only the inputs available at each parent decision."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import remainder, tau
from typing import NamedTuple

import numpy as np

from ...worlds.base import DT
from .. import motion_check
from . import archive, cohort, coverage, coverage_eval, statistics, streaming

ROOT = cohort.FOLDER / "rover-history"
FITS = coverage.FITS
CASES = ("parent", "familiar", "lag", "focus", *coverage.LONG, *coverage.RESTARTS)
FIELDS = ("reward", "saturation", "power", "turns", "forced_saturation", "forced_mae")
TRACES = ("inputs", "commands", "parent_inputs", "parent_commands", "forced_commands")
PAIRS = 250
LIMIT = 0.95
BODY = "rover"


def path(case, i):
    if case not in CASES or i not in FITS:
        raise ValueError("Unregistered rover history visit")
    return ROOT / f"{case}-{i}.npz"


def metadata(case, i):
    path(case, i)
    return {
        "seed": i,
        "case": case,
        "body": BODY,
        "starts": coverage_eval.starts(i),
        "delays": archive.DELAYS,
        "pairs": PAIRS,
        "command_ms": 40,
        "tick_ms": 20,
        "threshold": LIMIT,
        "fields": FIELDS,
        "traces": TRACES,
        "source": archive.digest(coverage.path(case, i)),
        "parent": archive.digest(coverage.path("parent", i)),
        "native": archive.digest(coverage_eval.path(i)),
    }


class _Packet(NamedTuple):
    x: np.ndarray
    dx: np.ndarray
    reward: np.ndarray
    dr: np.ndarray
    u: np.ndarray
    noise: np.ndarray
    elapsed: np.ndarray
    price: float


def _digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(f"{a.dtype.str}:{a.shape}:".encode())
        h.update(a.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


class _Tape:
    """Observe the unchanged streaming controller at its input and issued-command boundaries."""

    windows = ()

    def __init__(self, net):
        self.net = net
        self.width = net.width
        self.motor = net.motor
        self.packets = []
        self.commands = []

    def advance(self, h, *inputs):
        # The clock and some of the stream's other arrays are mutated in place.
        self.packets.append(_Packet(*(x.copy() if isinstance(x, np.ndarray) else x for x in inputs)))
        return self.net.advance(h, *inputs)

    def observe(self, step, first, second, mean, calls):
        self.commands.extend((first.copy(), second.copy()))

    @property
    def inputs(self):
        return _digest(a for packet in self.packets for a in packet)


def _drive(net, seeds, delay):
    tape = _Tape(net)
    schedule = np.full((PAIRS, len(seeds)), 2, np.uint8)
    scores, calls = streaming.rollout(tape, BODY, seeds, delay, schedule=schedule, length=PAIRS, trace=tape)
    tape.commands = np.stack(tape.commands)
    if (
        not np.array_equal(calls, schedule)
        or len(tape.packets) != 2 * PAIRS
        or tape.commands.shape != (2 * PAIRS, len(seeds), 2)
        or tape.packets[0].u.any()
        or not np.array_equal([p.u for p in tape.packets[1:]], tape.commands[:-1])
    ):
        raise ValueError("Expected both full-rate packets and the preceding issued command")
    return scores, tape


def _forced(net, parent, actual):
    """Advance the candidate's own state using exactly the parent's external input at that instant."""
    if any(not np.array_equal(a, b) for a, b in zip(parent.packets[0], actual.packets[0], strict=True)):
        raise ValueError("Different initial rover packets")
    state = np.zeros((*parent.packets[0].x.shape, 2, net.width), np.float32)
    commands = []
    for p, q in zip(parent.packets, actual.packets, strict=True):
        if not np.array_equal(p.noise, q.noise) or not np.array_equal(p.elapsed, q.elapsed) or p.price != q.price:
            raise ValueError("Different noise or timing across rover visits")
        state, out = net.advance(state, *p)
        commands.append(net.motor(out))
    commands = np.stack(commands)
    if not np.array_equal(commands[0], actual.commands[0]):
        raise ValueError("The first candidate command changed before any history could differ")
    if parent is actual and not np.array_equal(commands, parent.commands):
        raise ValueError("Parent replay changed its own commands")
    return commands


def _turns(tape, seeds, delay, reward):
    """Replay physical motion separately. The controller never sees pose, wheel speeds or accumulated turns."""
    turns = np.zeros(len(seeds))
    physical = np.empty((len(tape.commands), len(seeds)))
    for j, seed in enumerate(seeds):
        body = motion_check.body(BODY, seed)
        previous = body.view()["heading"]

        def after_tick(body=body, j=j):
            nonlocal previous
            heading = body.view()["heading"]
            turns[j] += abs(remainder(heading - previous, tau))
            previous = heading

        pending = np.zeros(2)
        for t, command in enumerate(tape.commands[:, j]):
            physical[t, j] = body.step(pending if delay else command, ticks=2, on_tick=after_tick)
            pending = command
    pairs = 0.5 * (physical[::2] + physical[1::2])
    if not np.array_equal(np.repeat(pairs, 4, axis=0).mean(0), reward):
        raise ValueError("Rover motion replay changed the autonomous reward")
    return turns / tau


def measure(net, parent, seeds, delay):
    """Only the autonomous rollout scores reward. No replay proposal is sent to a body."""
    if DT != 0.02 or delay not in archive.DELAYS or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct rover starts and the registered physical timing")
    scores, actual = _drive(net, seeds, delay)
    reference = actual if net is parent else _drive(parent, seeds, delay)[1]
    forced = _forced(net, reference, actual)
    reward = scores[:, streaming.FIELDS.index("mean")]

    def saturation(commands):
        return (np.abs(commands) > LIMIT).mean((0, 2))

    values = np.stack(
        (
            reward,
            saturation(actual.commands),
            scores[:, streaming.FIELDS.index("power")],
            _turns(actual, seeds, delay, reward),
            saturation(forced),
            np.abs(forced.astype(float) - reference.commands).mean((0, 2)),
        ),
        -1,
    )
    digests = np.stack(
        (actual.inputs, _digest(actual.commands), reference.inputs, _digest(reference.commands), _digest(forced))
    )
    return values, digests


def check(case, i, data):
    expected = metadata(case, i)
    if set(data) != {*expected, "values", "digests"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in expected.items()
    ):
        raise ValueError("Changed rover history sources, timing or axes")
    v, d = data["values"], data["digests"]
    if (
        v.shape != (len(archive.DELAYS), cohort.LIVES, len(FIELDS))
        or v.dtype != np.float64
        or not np.isfinite(v).all()
        or d.shape != (len(archive.DELAYS), len(TRACES), 32)
        or d.dtype != np.uint8
        or not d.any(-1).all()
    ):
        raise ValueError("Missing or invalid rover values or trace digests")
    reward, sat, power, turns, forced, mae = np.moveaxis(v, -1, 0)
    fractions = np.stack((sat, forced))
    counts = fractions * (4 * PAIRS)
    if (
        (np.abs(reward) > 1).any()
        or (v[..., 1:] < 0).any()
        or (fractions > 1).any()
        or not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
        or (power > 1).any()
        or (power < sat * LIMIT**2 - 1e-6).any()
        or (power > sat + (1 - sat) * LIMIT**2 + 1e-6).any()
        or (turns > 2 * PAIRS).any()
        or (mae > 2).any()
    ):
        raise ValueError("Impossible rover reward, command statistics or angular travel")
    if case == "parent" and (
        not np.array_equal(sat, forced)
        or mae.any()
        or not np.array_equal(d[:, :2], d[:, 2:4])
        or not np.array_equal(d[:, 1], d[:, 4])
    ):
        raise ValueError("The parent must exactly reproduce its own trajectory and commands")


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as raw:
        data = dict(raw)
    check(case, i, data)
    return data


def _collect(job):
    case, i, resume, replay = job
    dest = path(case, i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(case, i)
        return
    original = read(case, i) if replay else None
    data = metadata(case, i)
    parent = coverage.model("parent", i)
    net = parent if case == "parent" else coverage.model(case, i)
    measurements = [measure(net, parent, data["starts"], delay) for delay in archive.DELAYS]
    data["values"], data["digests"] = map(np.stack, zip(*measurements, strict=True))
    check(case, i, data)
    if replay:
        for k in ("values", "digests"):
            np.testing.assert_array_equal(original[k], data[k], err_msg=f"Different rover replay for {case} {i} {k}")
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", "rover history", case, i, flush=True)


def validate():
    files = {path(case, i) for case, i in product(CASES, FITS)}
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Incomplete rover history inventory")
    for i in FITS:
        native = coverage_eval.read(i)["values"][:, archive.BODIES.index(BODY)]
        parent = read("parent", i)["digests"][:, :2]
        for case in CASES:
            coverage.model(case, i)
            row = read(case, i)
            if not np.array_equal(row["digests"][:, 2:4], parent):
                raise ValueError("Mismatched rover parent trace across cases")
            if case in coverage_eval.PLAN.cases:
                ref = native[coverage_eval.PLAN.cases.index(case)]
                if not np.array_equal(row["values"][..., [0, 2]], ref[..., [0, 4]]):
                    raise ValueError("Rover reward or power differs from original coverage")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(rows):
    shape = (len(FITS), len(archive.DELAYS), cohort.LIVES, len(FIELDS))
    if set(rows) != set(CASES) or any(x.shape != shape or not np.isfinite(x).all() for x in rows.values()):
        raise ValueError("Expected all matched rover visits")
    records, contrasts = {}, {}
    for case in CASES:
        row = rows[case]
        records[case] = dict(zip(FIELDS, row.mean((0, 1, 2)).tolist(), strict=True))
        records[case]["by_delay"] = dict(zip(FIELDS, row.mean((0, 2)).T.tolist(), strict=True))

        def effect(a, b):
            paired = statistics.effect(a, b)
            del paired["p"]
            return paired

        comparisons = {field: effect(row[..., j], rows["parent"][..., j]) for j, field in enumerate(FIELDS)}
        comparisons["history"] = effect(row[..., 1], row[..., 4])
        contrasts[case] = comparisons
    return {"fits": FITS, "delays": archive.DELAYS, "records": records, "contrasts": contrasts}


def summary():
    return summarize({case: np.stack([read(case, i)["values"] for i in FITS]) for case in CASES})


def results(study):
    from .tables import estimate, label, number, table

    def name(k):
        return "Long Changing (parent)" if k == "parent" else label(k)

    rows, differences = study["records"], study["contrasts"]
    parts = [
        "# Why does the rover turn?",
        "[Protocol](rover-history-design.md) · [Overview](README.md)",
        "The earlier four schedules retain their original CPU files. The long and restart schedules use [GPU training](device-design.md). Cross-device comparisons describe the measured files.",
        (
            "Each controller drives for 20 seconds from the same 96 starts with both 0 and 40 ms motor delay. "
            "Only autonomous visits earn reward. Turns sum the absolute heading change every 20 ms, divided by 2π. "
            "A curved path and a spin in place can both add turns."
        ),
        (
            "Saturation is the fraction of issued motor components above 0.95 in absolute value. Power is the mean "
            "squared command. Both include the last pending command at 40 ms delay."
        ),
        table(
            "Controller|Reward|Saturation|Power|Turns|Saturation on parent history|Mean absolute command difference",
            ((name(k), *(number(rows[k][f], 5) for f in FIELDS)) for k in CASES),
        ),
        "## Motor delay",
        table(
            "Controller|Delay, ms|Reward|Saturation|Power|Turns|Saturation on parent history|Mean absolute command difference",
            (
                (name(k), lag, *(number(rows[k]["by_delay"][f][j], 5) for f in FIELDS))
                for k in CASES
                for j, lag in enumerate(archive.DELAYS)
            ),
        ),
        "## What changes on identical inputs?",
        (
            "For each decision we replay the parent's observations, raw feedback, previous issued command, noise and "
            "timing. The candidate builds its own recurrent state. The final column above measures its absolute difference "
            "from the parent on the same history, averaged over all commands and motors."
        ),
        (
            "Each difference below pairs starts and delays within a fit. The 95% intervals resample the 12 fits. "
            "These exploratory comparisons reuse the original coverage starts."
        ),
        table(
            "Controller − parent|Reward|Turns|Power|Saturation, autonomous|Saturation, same inputs",
            (
                (
                    name(k),
                    *(
                        estimate(differences[k][f], 5)
                        for f in ("reward", "turns", "power", "saturation", "forced_saturation")
                    ),
                )
                for k in CASES[1:]
            ),
        ),
        "## How much does the trajectory change saturation?",
        (
            "The history difference subtracts each controller's saturation on the parent history from its autonomous "
            "saturation. Together with the same-input difference above it adds to the total saturation change. "
            "This split depends on the reference path. It cannot establish that saturation causes turning or lower reward."
        ),
        table(
            "Controller|History difference [95% interval]|Fits above zero|Reward at 0 ms|Reward at 40 ms",
            (
                (
                    name(k),
                    estimate(differences[k]["history"], 5),
                    f"{differences[k]['history']['positive']}/{len(FITS)}",
                    *(number(v, 5) for v in rows[k]["by_delay"]["reward"]),
                )
                for k in CASES[1:]
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(xs) != len(set(xs)) for xs in (args.fits, args.cases)) or (args.resume and args.replay):
        parser.error("Use positive jobs, distinct fits and cases, and --resume only with --evaluate")
    jobs = [(case, i, args.resume, args.replay) for i, case in product(args.fits, args.cases)]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(_collect, jobs))


if __name__ == "__main__":
    main()
