"""More neural updates in the same physical time. No command changes until the next real packet."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from itertools import product

import numpy as np

from .. import motion_check
from . import (
    archive,
    cohort,
    confidence,
    development,
    direction,
    effects,
    exercises,
    policy,
    streaming,
)
from .compute import move
from .config import BETWEEN
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "between"
REFERENCES = {"motor_only": "cm3072", "joint_amplify": "ce3072"}
CASES = (*REFERENCES, *BETWEEN)
STARTS = tuple(range(360000, 360016))
SCHEDULES = ("none", "one", "two", "four", "vary")
COUNTS = (0, 1, 2, 4, None)
CLOCK = 120501
CYCLES = 250
FIELDS = ("mean", "late", "crashes", "calls", "power")
PROBES = ("truth", "crossed", "skip", "motor_crossed", "motor_skip")


def path(case):
    if case in REFERENCES:
        return exercises.checkpoint(REFERENCES[case], development.ROOT)
    if case not in BETWEEN:
        raise ValueError("Unknown training condition")
    return ROOT / "models" / (case + ".npz")


def model(case, file=None):
    weights, info = policy.load(path(case) if file is None else file)
    cfg = effects.schedule(case)
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or weights.count != 101640
        or not np.isfinite(info["history"]).all()
        or info["history"][-1][0] != cfg.updates
        or info.get("source", {}).get("sha256") != archive.digest(exercises.checkpoint("w3072", development.ROOT))
    ):
        raise ValueError("Silent update training, exposure or parent changed")
    return weights


def fit(case, *, resume):
    import torch

    from . import train

    if case not in BETWEEN:
        raise ValueError("Reuse the original controls")
    if resume and path(case).is_file():
        model(case)
        return
    root = cohort.TRAIN / f"between-{case}"
    cfg = effects.schedule(case)
    src = root / f"step-{cfg.updates}.npz"
    if not resume or not src.exists():
        train.fit(cfg, root, report=512, initial=exercises.checkpoint("w3072", development.ROOT), resume=resume)
        torch.cuda.empty_cache()
    model(case, src)
    development.copy_once(src, path(case))
    print("Completed", case, flush=True)


def schedule(key, seeds, cycles):
    if key not in SCHEDULES or not seeds or cycles < 1:
        raise ValueError("Invalid clock")
    n = COUNTS[SCHEDULES.index(key)]
    if n is not None:
        return np.full((cycles, 2, len(seeds)), n, dtype=np.uint8)
    return np.stack(
        [np.random.default_rng([s, CLOCK]).integers(3, size=(cycles, 2), dtype=np.uint8) for s in seeds], axis=-1
    )


def write(agent, counts, *, report=None):
    """Touch only the lives with time left. A crossed report affects no motor or future packet."""
    for k in range(int(counts.max())):
        rows = np.flatnonzero(counts > k)
        if report is None:
            agent.remember(rows)
        else:
            state, _ = agent._trial(report[rows], rows)
            agent.h[rows] = state
            agent.calls[rows] += 1


def pair(driver, worlds, lag, pending, first, tape, *, report=None):
    early = move(worlds, pending if lag else first, 2)
    write(driver.agent, tape[0], report=report)
    second = driver.middle(np.stack([w.observation for w in worlds]), early)
    late = move(worlds, first if lag else second, 2)
    write(driver.agent, tape[1])
    _, feedback = driver.complete(late)
    return second, feedback, np.stack((early, late), -1)


def intervention(driver, worlds, lag, pending, sent, report):
    # First command already chosen. Only the next observation can lead
    # to another issued motor value. Later silent writes are truthful.
    driver, worlds = deepcopy((driver, worlds), {id(driver.agent.net): driver.agent.net})
    first = driver.agent.issue(sent)
    tape = np.full((2, len(worlds)), 2, np.uint8)
    first_tape = tape.copy()
    if report is None:
        first_tape[0] = 0
    second, feedback, before = pair(driver, worlds, lag, pending, first, first_tape, report=report)
    third = driver.start(np.stack([w.observation for w in worlds]), feedback, requests=np.ones(len(worlds), bool))
    _, _, after = pair(driver, worlds, lag, second, third, tape)
    return np.concatenate((before, after), axis=1), second


def probe(driver, worlds, lag, pending, first, seeds, tick):
    candidates = direction.commands(first, seeds, tick)
    rows = []
    for a, b in ((1, 2), (2, 1)):
        sent = candidates[:, a]
        actual, other, skip = [
            intervention(driver, worlds, lag, pending, sent, report) for report in (sent, candidates[:, b], None)
        ]
        same = 1 + int(bool(lag))
        if any(not np.array_equal(v[0][:, :same], actual[0][:, :same]) for v in (other, skip)):
            raise ValueError("A private update changed the past")
        rows.append(
            np.column_stack(
                (
                    *(v[0].mean(1) for v in (actual, other, skip)),
                    *(np.abs(v[1] - actual[1]).mean(1) for v in (other, skip)),
                )
            )
        )
    return np.stack(rows, axis=1)


def visit(net, body, seeds, lag, rate, *, cycles=CYCLES, checks=()):
    if (
        lag not in archive.DELAYS
        or checks
        and (rate != "two" or tuple(sorted(set(checks))) != tuple(checks) or checks[0] < 0 or checks[-1] + 2 > cycles)
    ):
        raise ValueError("Invalid clock or intervention times")
    tape = schedule(rate, seeds, cycles)
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds)
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(seeds))
    grants = np.ones(len(seeds), bool)
    rewards, power, measured = [], [], []
    for t, depth in enumerate(tape):
        first = driver.start(np.stack([w.observation for w in worlds]), feedback, requests=grants)
        if t in checks:
            measured.append(probe(driver, worlds, lag, pending, first, seeds, t))
        second, feedback, row = pair(driver, worlds, lag, pending, first, depth)
        pending = second
        if not np.array_equal(driver.agent.calls, 2 + depth.sum(0)):
            raise ValueError("Unexpected computation")
        rewards.append(row)
        power.append((first**2 + second**2).mean(1) * 0.5)
    scores = np.stack(rewards, 1).reshape(len(seeds), 2 * cycles)
    values = np.stack(
        (
            scores.mean(1),
            scores[:, cycles:].mean(1),
            [w.crashes for w in worlds],
            2 + tape.sum(1).mean(0),
            np.mean(power, 0, dtype=np.float64),
        ),
        axis=-1,
    )
    return values, np.stack(measured, 1) if measured else None


def trial(case):
    return ROOT / "trials" / (case + ".npz")


def labels(case):
    return {
        "case": case,
        "weights": archive.digest(path(case)),
        "starts": STARTS,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "schedule": SCHEDULES,
        "cycles": CYCLES,
        "clock": CLOCK,
        "fields": FIELDS,
        "checks": confidence.CHECKS,
        "probes": PROBES,
        "magnitude": direction.STEP,
        "random": direction.TAPE,
    }


def check(case, rows):
    meta = labels(case)
    if set(rows) != set(meta) | {"values", "interventions"} or any(
        not np.array_equal(rows[k], v) for k, v in meta.items()
    ):
        raise ValueError("Wrong schedule, starts or weights")
    values, interventions = rows["values"], rows["interventions"]
    lead = (len(archive.BODIES), len(archive.DELAYS))
    if (
        values.shape != (*lead, len(SCHEDULES), len(STARTS), len(FIELDS))
        or interventions.shape != (*lead, len(STARTS), len(confidence.CHECKS), 2, len(PROBES))
        or not np.isfinite(values).all()
        or not np.isfinite(interventions).all()
        or np.any(abs(values[..., :2]) > 1.00001)
        or np.any(abs(interventions[..., :3]) > 1.00001)
        or np.any(values[..., 2] < 0)
        or np.any(values[..., 2] % 1)
        or np.any(values[..., 4] < 0)
        or np.any(values[..., 4] > 1.00001)
        or np.any(interventions[..., 3:] < 0)
        or np.any(interventions[..., 3:] > 2.00001)
    ):
        raise ValueError("Invalid memory trial")
    for j, key in enumerate(SCHEDULES):
        budget = 2 + schedule(key, STARTS, CYCLES).sum(1).mean(0)
        if not np.all(values[:, :, j, :, 3] == budget):
            raise ValueError("Wrong number of calls")


def load(case):
    with np.load(trial(case), allow_pickle=False) as data:
        rows = dict(data)
    check(case, rows)
    return rows


def _run(args):
    case, body, d, clock = args
    return visit(model(case), body, STARTS, d, clock, checks=confidence.CHECKS if clock == "two" else ())


def evaluate(case, jobs, *, resume, replay):
    if trial(case).exists() and not replay:
        if not resume:
            raise FileExistsError(trial(case))
        load(case)
        return
    original = load(case) if replay else None
    model(case)
    tasks = product([case], archive.BODIES, archive.DELAYS, SCHEDULES)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(_run, tasks))
    shape = (len(archive.BODIES), len(archive.DELAYS))
    scores = np.stack([r[0] for r in records])
    interventions = np.stack([r[1] for r in records if r[1] is not None])
    rows = {
        **labels(case),
        "values": scores.reshape(*shape, len(SCHEDULES), *scores.shape[1:]),
        "interventions": interventions.reshape(*shape, *interventions.shape[1:]),
    }
    check(case, rows)
    if replay:
        for field in ("values", "interventions"):
            np.testing.assert_allclose(rows[field], original[field], rtol=0, atol=1e-8)
    else:
        archive.output(trial(case), **rows)
    print("Replayed" if replay else "Measured", case, flush=True)


def validate():
    inventory = set()
    for case in CASES:
        model(case)
        inventory.add(trial(case))
        if case in BETWEEN:
            inventory.add(path(case))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Check silent update archive")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(rows):
    v = rows["values"]
    record = {}
    for j, key in enumerate(SCHEDULES):
        main = v[: len(streaming.MAIN), :, j]
        scores = main[..., 0].mean((0, 1))
        record[key] = {
            "mean": float(scores.mean()),
            "starts": scores.tolist(),
            "transfer": float(v[len(streaming.MAIN) :, :, j, :, 0].mean()),
            "delays": main[..., 0].mean((0, 2)).tolist(),
            "bodies": dict(zip(archive.BODIES, v[:, :, j, :, 0].mean((1, 2)).tolist(), strict=True)),
            "calls": float(main[..., 3].mean()),
            "failures": int(main[..., 2].sum()),
            "late": float(main[..., 1].mean()),
        }
    x = rows["interventions"][: len(streaming.MAIN)]
    truth, other, skip, wrong_motor, skipped_motor = np.moveaxis(x, -1, 0)

    def by_start(a):
        s = a.mean((0, 1, 3, 4))
        return {
            "gain": float(s.mean()),
            "positive": int((s > 0).sum()),
            "starts": s.tolist(),
            "delays": a.mean((0, 2, 3, 4)).tolist(),
        }

    return {
        "rates": record,
        "truth": by_start(truth - other),
        "skip": by_start(truth - skip),
        "motor": float(wrong_motor.mean()),
        "short": float(skipped_motor.mean()),
    }


def summary():
    return {case: summarize(load(case)) for case in CASES}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    for mode in ("train", "evaluate", "replay"):
        action.add_argument("--" + mode, action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    for name in args.cases or (BETWEEN if args.train else CASES):
        if args.train:
            fit(name, resume=args.resume)
        else:
            evaluate(name, args.jobs, resume=args.resume, replay=args.replay)
