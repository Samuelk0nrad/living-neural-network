"""Preserve the historical recommendation tests even for a controller without a menu."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np

from .. import (
    latency_check,
    motion_check,
    motor_switch,
    planning_check,
    practice_check,
    proposal_sampling,
    ring,
    timed_goals,
    timing_check,
)
from ..proposals import spec
from . import archive, cohort, live_files, post
from .streaming import MAIN

CASES = {"cohort": ("rank", "single", "stream", "full"), "post": ("rank", "direct", "physics", "adaptive")}
GOALS = ("center", "ring", "cross", "reversal")
SWITCH = ("early", "late", "steady_early", "steady_late")
LAG = ("mean", "early", "late", "crashes")
SCENARIOS = ("long", "change")
CACHE = cohort.CACHE / "guards"


def seeds(study, i):
    return list(cohort.seeds(i)) if study == "cohort" else post.seeds(i)


def physical(case):
    return {"full": "stream", "adaptive": "physics"}.get(case, case)


def identity(study, case, i):
    if case == "rank":
        return archive.identities("controls", i)[0]
    return post.identity(physical(case), i) if study == "post" else archive.digest(archive.location(physical(case), i))


def load(study, case, i):
    if case == "rank":
        return spec.rank(cohort.RANKS[cohort.FITS.index(i)])[0]
    name = physical(case)
    if study == "post":
        return post.check(post.path(name, i), name, i)
    return archive.checkpoint(name, i)


def driver(case, net, seed, body):
    label = "single" if case == "single" else "stream" if case in ("stream", "adaptive") else "full"
    live = live_files.Live("r12-" + label, net, seed)
    live.connect(len(body.observation) + 1, body.motors)
    return live


def transform(menu):
    return proposal_sampling.transform(menu, "radius-square")


def visit(net, case, seed, body, *, flip=False):
    live = driver(case, net, seed, body)
    feedback = 0.0
    scores = []
    for t in range(250):
        before = np.append(body.observation, feedback)
        frame, feedback = live.advance(body, before, flip and t >= 125, None)
        scores.append(frame["reward"])
    return np.array(scores)


def delayed(net, case, seed, name, condition):
    world = motion_check.body(name, seed)
    if case == "rank":
        row = latency_check.rollout(net, world, name, seed, condition, 4, transform=transform)
        return [row[k] for k in LAG]
    body = latency_check.Onset(world) if condition == "change" else timing_check.Delay(world, 3)
    v = visit(net, case, seed, body)
    return [v.mean(), np.repeat(v, 4)[:250].mean(), v[125:].mean(), world.crashes]


def switched(net, case, seed, name):
    if case == "rank":
        row = timed_goals.switched(net, name, seed, 4, transform=transform)
        return [row[k] for k in SWITCH]
    normal, flip = [visit(net, case, seed, practice_check.body(name, seed), flip=flag) for flag in (False, True)]
    if not np.array_equal(normal[:125], flip[:125]):
        raise ValueError("Motor signs changed before the scheduled switch")
    return [flip[125:150].mean(), flip[125:].mean(), normal[125:150].mean(), normal[125:].mean()]


def generated(net, case, seed, body):
    """Match the historical endpoint feedback, including when a reading is skipped."""
    body.world.ticks = 1
    held = timed_goals._Held(body)
    live = driver(case, net, seed, body)
    r = 0.0
    for _ in range(250):
        x = body.observation[None]
        if live.online:
            d = live.driver
            first = d.start(x, [r], requests=[True] if live.full else None)
            early = held.step(first[0], ticks=2)
            command = d.middle(body.observation[None], [early])
            r = held.step(command[0], ticks=2)
        else:
            command = live.agent.step(x, [r])
            r = held.step(command[0], ticks=4)


def goals(net, case, seed, family):
    if case == "rank":
        row = timed_goals.objectives(net, family, seed, 4, transform=transform)
        return [row[k] for k in GOALS]
    center = ring.RingTrial(family, seed, "center")
    circle = ring.RingTrial(family, seed, "ring")
    reversal = timed_goals._Reversal(family, seed)
    for body in (center, circle, reversal):
        generated(net, case, seed, body)
    scored = ring.scores(np.asarray(center.readings))
    return [
        scored["center"]["late"],
        ring.scores(np.asarray(circle.readings))["ring"]["late"],
        scored["ring"]["late"],
        np.mean(reversal.body.scores[timed_goals.CUT :]),
    ]


def moving(net, case, seed):
    if case == "rank":
        row = timed_goals.moving(net, seed, 4, transform=transform)
        return [row["score"], row["cross"]]
    result = []
    for truthful in (True, False):
        body = planning_check.Moving(seed, feedback=truthful)
        body.targets = timed_goals._targets(seed)
        generated(net, case, seed, body)
        result.append(np.mean(body.actual[timed_goals.CUT :]))
    return result


def trials(net, case, seed):
    return (
        np.array([[delayed(net, case, seed, b, d) for b in MAIN] for d in SCENARIOS]),
        np.array([switched(net, case, seed, b) for b in motor_switch.BODIES]),
        np.array([goals(net, case, seed, f) for f in ring.FAMILIES]),
        np.array(moving(net, case, seed)),
    )


def location(study, case, i, s):
    return CACHE / study / case / f"{i}-{s}.npz"


def read_block(study, case, i, s):
    with np.load(location(study, case, i, s), allow_pickle=False) as data:
        if data["source"] != identity(study, case, i) or data["seed"] != s or data["case"] != case:
            raise ValueError("Unexpected safety comparison")
        return tuple(data[k] for k in ("lag", "switch", "goals", "moving"))


def run(job):
    study, case, i, s, resume = job
    dst = location(study, case, i, s)
    if resume and dst.is_file():
        read_block(study, case, i, s)
        return
    lag, switch, objs, move = trials(load(study, case, i), case, s)
    archive.output(
        dst, lag=lag, switch=switch, goals=objs, moving=move, source=identity(study, case, i), case=case, seed=s
    )


def meta(study):
    return {
        "cases": CASES[study],
        "fits": cohort.FITS,
        "seeds": [seeds(study, i) for i in cohort.FITS],
        "bodies": MAIN,
        "objectives": GOALS,
        "wire": SWITCH,
        "fields": LAG,
        "conditions": SCENARIOS,
        "changes": motor_switch.BODIES,
        "families": ring.FAMILIES,
        "sources": [[identity(study, k, i) for i in cohort.FITS] for k in CASES[study]],
    }


def collect(study, cases, fits, jobs, resume):
    tasks = [(study, k, i, s, resume) for k, i in product(cases, fits) for s in seeds(study, i)]
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for j, q in enumerate(as_completed(futures)):
            q.result()
            if (j + 1) % 16 == 0 or j + 1 == len(tasks):
                print("guards", study, j + 1, len(tasks), flush=True)


def assemble(study):
    inputs = [read_block(study, k, i, s) for k, i in product(CASES[study], cohort.FITS) for s in seeds(study, i)]

    def cube(rows):
        v = np.stack(rows)
        return v.reshape(len(CASES[study]), len(cohort.FITS), cohort.LIVES, *v.shape[1:])

    lag, switch, objs, move = map(cube, zip(*inputs, strict=True))
    archive.output(cohort.DATA / f"guards-{study}.npz", **meta(study), lag=lag, switch=switch, goals=objs, moving=move)


def read(study):
    shape = len(CASES[study]), len(cohort.FITS), cohort.LIVES
    with np.load(cohort.DATA / f"guards-{study}.npz", allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in meta(study).items()):
            raise ValueError("Wrong safety comparison axes")
        lag, switch, objs, move = [data[k] for k in ("lag", "switch", "goals", "moving")]
        for v, axes in (
            (lag, (2, len(MAIN), 4)),
            (switch, (len(motor_switch.BODIES), 4)),
            (objs, (len(ring.FAMILIES), 4)),
            (move, (2,)),
        ):
            if v.shape != (*shape, *axes) or not np.isfinite(v).all():
                raise ValueError("Invalid safety comparison values")
        if (
            (lag[..., 3] < 0).any()
            or (lag[..., 3] % 1).any()
            or any((abs(v) > 1.00001).any() for v in (lag[..., :3], switch, objs, move))
        ):
            raise ValueError("Impossible safety outcome")
    return lag, switch, objs, move


def metrics(study, rows):
    """Order native results as fit, body, delay, start, field."""
    return signals(CASES[study], rows, *read(study))


def signals(cases, rows, lag, flip, objs, target):
    """Verify matched prefixes before scoring any lag or motor intervention."""
    results = {}
    for j, key in enumerate(cases):
        native = rows[key]
        early = native[:, : len(MAIN), 0, :, 1].swapaxes(1, 2)
        before = native[:, : len(MAIN), 0, :, 0].swapaxes(1, 2)
        steady = native[:, : len(MAIN), 0, :, 2].swapaxes(1, 2)
        change = lag[j, :, :, 1]
        if not (
            np.allclose(change[..., 1], early, rtol=0, atol=2e-12)
            and np.allclose((change[..., 0] - before) * 2, change[..., 2] - steady, rtol=0, atol=2e-12)
        ):
            raise ValueError("Trajectories disagree before the lag starts")
        # A sham wire switch must reproduce the free trajectory for every
        # physical start, even across the two independent evaluation clocks.
        idx = [archive.BODIES.index(b) for b in motor_switch.BODIES]
        baseline = np.take(native[:, :, 0, :, 2], idx, axis=1).swapaxes(1, 2)
        if not np.allclose(flip[j, ..., 3], baseline, rtol=0, atol=2e-12):
            raise ValueError("Unchanged motor wires did not reproduce the original visit")
        signals = {name: objs[j, ..., q].mean((1, 2)) for q, name in enumerate(GOALS)}
        signals.update({name: flip[j, ..., q].mean((1, 2)) for q, name in enumerate(SWITCH)})
        signals.update(
            long=lag[j, :, :, 0, :, 0].mean((1, 2)),
            change=change[..., 2].mean((1, 2)),
            moving=target[j, ..., 0].mean(1),
            moving_benefit=(target[j, ..., 0] - target[j, ..., 1]).mean(1),
            feedback=signals["ring"] - signals["cross"],
            tanks_after=native[:, archive.BODIES.index("tanks"), 0, :, 2].mean(1),
        )
        signals.update({b: native[:, idx, 0, :, 0].mean(1) for idx, b in enumerate(archive.BODIES)})
        results[key] = signals
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=CASES)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--names", nargs="+")
    p.add_argument("--fits", nargs="+", choices=cohort.FITS, type=int, default=list(cohort.FITS))
    p.add_argument("--jobs", type=int, default=10)
    args = p.parse_args()
    names = args.names or CASES[args.study]
    if not set(names) <= set(CASES[args.study]):
        p.error("Unexpected model in study")
    if args.collect:
        collect(args.study, names, args.fits, args.jobs, args.resume)
    if args.assemble:
        assemble(args.study)
    if not args.collect or args.assemble:
        print([a.shape for a in read(args.study)])
