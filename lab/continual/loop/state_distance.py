"""Replay opposite past commands and identical later inputs through one frozen recurrent cell."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import motion_check
from ..adaptation import results as paired
from . import archive, cohort, coverage, rover_history
from .rhythm import Rhythm

FITS = coverage.FITS
CASES = coverage.ALL
BODIES = ("tracker", "polar")
STARTS = tuple(range(1280000, 1280008))
PACKETS, CUT = 400, 250
BEFORE, AFTER = (225, 250), (350, 400)
ROOT = cohort.FOLDER / "state-distance"


def path(i):
    if i not in FITS:
        raise ValueError("Unexpected recorded history")
    return ROOT / f"{i}.npz"


def metadata(i):
    return {
        "fit": i,
        "cases": CASES,
        "bodies": BODIES,
        "starts": STARTS,
        "price": 0.25,
        "packets": PACKETS,
        "reversal": CUT,
        "before": BEFORE,
        "after": AFTER,
        "precision": 5,
        "weights": [archive.digest(coverage.path(k, i)) for k in CASES],
    }


def record(parent, body, seeds=STARTS):
    """Expose the input of advance() at both updates. Only the parent generates this trace."""
    worlds = [motion_check.body(body, s) for s in seeds]
    tape = rover_history._Tape(parent)
    clock = Rhythm(tape, len(worlds[0].observation), worlds[0].motors, seeds, price=0.25)
    feedback = np.zeros(len(seeds))
    commands = []
    for t in range(0, PACKETS, 2):

        def read():
            return np.stack([w.observation for w in worlds])

        def send(issued, reverse=t >= CUT):
            commands.append(issued.copy())
            applied = (-issued if reverse else issued).astype(float)
            return np.array([w.step(u, ticks=2) for w, u in zip(worlds, applied, strict=True)])

        first = clock.start(read(), feedback, requests=np.ones(len(seeds), bool))
        midpoint = send(first)
        second = clock.middle(read(), midpoint)
        _, feedback = clock.complete(send(second))
    if (
        len(tape.packets) != PACKETS
        or tape.packets[0].u.any()
        or not np.array_equal([p.u for p in tape.packets[1:]], commands[:-1])
    ):
        raise ValueError("Unexpected timing or previous commands")
    return tape.packets, np.stack(commands)


def double(p, t, *, identical=False):
    """The most recent command in packet t was issued at t-1."""
    values = []
    for value in p:
        values.append(np.concatenate([value, value]) if np.ndim(value) else value)
    pair = p._make(values)
    if not identical and 0 < t <= CUT:
        pair.u[len(p.u) :] *= -1
    return pair


def replay(net, packets, *, identical=False):
    n, sensors = packets[0].x.shape
    h = np.zeros((2 * n, sensors, packets[0].u.shape[1], net.width), np.float32)
    states, output = [], []
    for t, p in enumerate(packets):
        h, y = net.advance(h, *double(p, t, identical=identical))
        states.append(np.sqrt(np.square(h[:n] - h[n:]).mean((1, 2, 3))))
        output.append(net.motor(y))
    d, commands = np.stack(states), np.stack(output)
    if not np.isfinite(d).all() or not np.isfinite(commands).all():
        raise ValueError("Non-finite history replay")
    if identical and (d.any() or not np.array_equal(commands[:, :n], commands[:, n:])):
        raise ValueError("Matched histories diverged")
    return d, commands


def measure(job):
    i, b = job
    parent = coverage.model("parent", i)
    tape, issued = record(parent, b)
    distances, motor_gaps = [], []
    n = len(STARTS)
    for k in CASES:
        net = parent if k == "parent" else coverage.model(k, i)
        d, u = replay(net, tape)
        _, control = replay(net, tape, identical=True)
        if not np.array_equal(u[:, :n], control[:, :n]) or (k == "parent" and not np.array_equal(u[:, :n], issued)):
            raise ValueError("A different history altered the control or parent drive")
        distances.append(d)
        motor_gaps.append(np.abs(u[:, :n] - u[:, n:]).mean(-1))
    digest = rover_history._digest([a for packet in tape for a in packet] + [issued])
    return np.stack(distances), np.stack(motor_gaps), digest


def ratio(d, *, rounded):
    if d.shape[-2:] != (PACKETS, len(STARTS)):
        raise ValueError("Expected distance at every packet and start")
    curve = d.mean(-1)
    if rounded:
        curve = curve.round(5)
    curve = curve.astype(float)
    before = curve[..., slice(*BEFORE)].mean(-1)
    if (before <= 0).any() or not np.isfinite(curve).all():
        raise ValueError("Unusable baseline for the state distance")
    return curve[..., slice(*AFTER)].mean(-1) / before


def check(i, data):
    meta = metadata(i)
    if set(data) != {*meta, "state", "proposals", "digest"} or any(
        not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("State distance metadata, conditions or source files changed")
    for k in ("state", "proposals"):
        v = data[k]
        if (
            v.shape != (len(BODIES), len(CASES), PACKETS, len(STARTS))
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or (v < 0).any()
            or (v > 2.00001).any()
            or v[..., 0, :].any()
        ):
            raise ValueError("Invalid history distance or proposal difference")
    if data["digest"].shape != (len(BODIES), 32) or data["digest"].dtype != np.uint8 or not data["digest"].any(1).all():
        raise ValueError("Missing drive digest")
    ratio(data["state"], rounded=True)


def read(i):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, data)
    return data


def collect(pool, ids, *, replay, resume):
    for i in ids:
        dest = path(i)
        if dest.exists() and not replay:
            if not resume:
                raise FileExistsError(dest)
            read(i)
            continue
        data = metadata(i)
        rows = list(pool.map(measure, product((i,), BODIES)))
        for k, arrays in zip(("state", "proposals", "digest"), zip(*rows, strict=True), strict=True):
            data[k] = np.stack(arrays)
        check(i, data)
        if replay:
            old = read(i)
            for k, v in data.items():
                np.testing.assert_array_equal(old[k], v, err_msg=f"History replay changed {k}")
        else:
            archive.output(dest, **data)
        print("Replayed" if replay else "Measured", "state distances", i, flush=True)


def validate():
    inventory = {path(i) for i in FITS}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Incomplete history measurements")
    for i in FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(state, proposals):
    expected = (len(FITS), len(BODIES), len(CASES), PACKETS, len(STARTS))
    if state.shape != expected or proposals.shape != expected or not np.isfinite(proposals).all():
        raise ValueError("Expected full history and proposal arrays")
    locked, raw = ratio(state, rounded=True), ratio(state, rounded=False)
    score = locked[7:, 0, CASES.index("continuous")] - locked[7:, 0, CASES.index("clear")]
    n = int((score > 0).sum())
    groups = {"initial": slice(0, 7), "check": slice(7, None)}
    rows = {}
    for name, g in groups.items():
        rows[name] = {}
        for j, b in enumerate(BODIES):
            rows[name][b] = {}
            for h, k in enumerate(CASES):
                v = state[g, j, h].astype(float)
                rows[name][b][k] = {
                    "ratios": locked[g, j, h].tolist(),
                    "raw": raw[g, j, h].tolist(),
                    "mean": float(locked[g, j, h].mean()),
                    "before": float(v[:, slice(*BEFORE)].mean()),
                    "after": float(v[:, slice(*AFTER)].mean()),
                    "proposals": float(proposals[g, j, h, slice(*AFTER)].astype(float).mean()),
                }
    return {
        "records": rows,
        "fits": FITS,
        "check": {
            "blocks": score.tolist(),
            "positive": n,
            "p": paired.sign_test(n, int((score < 0).sum())),
            "passed": n == 5,
        },
    }


def summary():
    d = [read(i) for i in FITS]
    return summarize(*(np.stack([v[k] for v in d]) for k in ("state", "proposals")))


def results(study):
    from .tables import label, number, table

    q = study["check"]
    v = study["records"]["check"]["tracker"]
    text = "passed" if q["passed"] else "did not pass"
    parts = [
        "# What remains after the evidence agrees?",
        "[Locked prediction](state-distance-design.md) · [Autonomous reward](motor-memory.md) · [State erasure](wiring-reset.md)",
        f"**The prediction {text}.** Continuous had a higher distance ratio than Clear in {q['positive']} of five new runs on the tracker. We required all five. The one-sided sign probability was {q['p']:.5f}. We use known starts and a different parent drive for each training run.",
        "The two copies receive opposite command histories through the command issued at 9.96 seconds. They then receive the same evidence, including the same last command from packet 251. Each ratio divides the mean distance at 14–16 seconds by the distance at 9–10 seconds. A larger ratio means a bigger remaining difference relative to its own baseline. This is a measurement of state, not reward or information content.",
        table(
            "Training run|Continuous|Clear|Difference|Difference before rounding",
            [
                [
                    i,
                    number(v["continuous"]["ratios"][j], 6),
                    number(v["clear"]["ratios"][j], 6),
                    number(q["blocks"][j], 6),
                    number(v["continuous"]["raw"][j] - v["clear"]["raw"][j], 6),
                ]
                for j, i in enumerate(FITS[7:])
            ],
        ),
        "The locked calculation rounds each packet mean to five decimals first. The last column checks the same formula without rounding. The identical-history control required zero difference in state and commands on every replay.",
    ]
    for group, title in (("initial", "Seven runs used to choose the measure"), ("check", "Five subsequent runs")):
        parts.append("## " + title)
        for b in BODIES:
            parts.extend(
                [
                    "### " + label(b),
                    table(
                        "Controller|Distance before|Distance later|Mean ratio|Mean command gap later",
                        [
                            [
                                "Long Changing" if k == "parent" else label(k),
                                *(
                                    number(study["records"][group][b][k][m], 6)
                                    for m in ("before", "after", "mean", "proposals")
                                ),
                            ]
                            for k in CASES
                        ],
                    ),
                ]
            )
    parts.append(
        "Ratios are computed per training run before averaging. A small initial difference can produce a large ratio. The command gap is the mean absolute difference between proposals at 14–16 seconds. Only the parent drove. Replayed proposals cannot affect the world or supply an autonomous score."
    )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (args.replay and args.resume) or len(set(args.fits)) != len(args.fits):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        collect(pool, args.fits, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
