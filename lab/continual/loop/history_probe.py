"""One-time interventions on recurrent state at matched physical decision points. Evaluation only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product

import numpy as np

from .. import motion_check
from . import archive, capacity, cohort, lifetime, statistics
from . import lifetime_eval as visits
from .compute import move
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "history"
CASES = lifetime.ORIGINAL
TIMES = (32, 250, 2048, 4096)
KEEP = 32
FOLLOW = 250
ARMS = ("actual", "empty", "recent")
FIELDS = ("prefix", "mean", "late", "requests", "crashes")


def path(case, i):
    if case not in CASES or i not in lifetime.FITS:
        raise ValueError("Unregistered intervention")
    return ROOT / f"{case}-{i}.npz"


def identity(case, i):
    return {
        **visits.identity(case, i),
        "windows": TIMES,
        "history": KEEP,
        "follow": FOLLOW,
        "fields": FIELDS,
        "arms": ARMS,
        "original": archive.digest(visits.path(case, i)),
    }


def copy_stream(agent):
    return deepcopy(agent, {id(agent.net): agent.net})


class Running:
    """All mutable state of an uninterrupted visit, including the motor queue."""

    def __init__(self, net, name, seeds, delay):
        self.bodies = [motion_check.body(name, s) for s in seeds]
        self.driver = Rhythm(net, len(self.bodies[0].observation), self.bodies[0].motors, seeds, price=visits.PRICE)
        self.delay = delay
        self.pending = np.zeros_like(self.driver.agent.u)
        self.feedback = np.zeros(len(seeds))

    def crashes(self):
        return np.array([b.crashes for b in self.bodies])

    def fork(self, h):
        net = self.driver.agent.net
        branch = deepcopy(self, {id(net): net})
        # Replace just h, including in the placebo. Keep the actual driver
        # and both of its RNG states, never the reconstruction's random streams.
        branch.driver.agent.h[:] = h
        return branch

    def step(self, shadows=()):
        d = self.driver
        a = d.agent
        x = np.stack([b.observation for b in self.bodies])
        first = d.start(x, self.feedback)
        initial = move(self.bodies, self.pending if self.delay else first, 2)
        mid = np.stack([b.observation for b in self.bodies])
        for shadow in shadows:
            shadow.receive(x, self.feedback, elapsed=d.elapsed, price=d.price, noise=a.noise)
            shadow.issue(first)
            rows = np.flatnonzero(d.requested)
            if len(rows):
                shadow.update(mid[rows], initial[rows], rows, elapsed=0.5)
        second = d.middle(mid, initial)
        last = move(self.bodies, first if self.delay else second, 2)
        self.pending = second
        mean, self.feedback = d.complete(last)
        for shadow in shadows:
            shadow.issue(second)
            for k in ("x", "u", "r", "calls", "noise"):
                if not np.array_equal(getattr(shadow, k), getattr(a, k)):
                    raise ValueError("Replayed inputs diverged from actual receipt history")
        return first, second, mean, a.calls


def continuation(state, h):
    arm = state.fork(h)
    initial = arm.crashes()
    rewards = []
    requests = []
    trace = visits.Trace()
    for step in range(1, FOLLOW + 1):
        output = arm.step()
        trace.observe(step, *output)
        rewards.append(output[2])
        requests.append(output[3].copy())
    scores = np.stack(
        (
            np.mean(rewards[:KEEP], 0),
            np.mean(rewards, 0),
            np.mean(rewards[FOLLOW // 2 :], 0),
            np.mean(requests, 0) - 1,
            arm.crashes() - initial,
        ),
        -1,
    )
    return scores, np.frombuffer(trace.digest.digest(), dtype=np.uint8)


def compare(state, recent):
    h = state.driver.agent.h
    result = [continuation(state, u) for u in (h, np.zeros_like(h), recent)]
    return tuple(np.stack(a) for a in zip(*result, strict=True))


def visit(args):
    net, name, seeds, delay, packed, original = args
    state = Running(net, name, seeds, delay)
    expected = 1 + np.unpackbits(packed, axis=0, bitorder="little")
    main = visits.Trace()
    checks = {}
    outputs = []
    shadows = ()
    for t in range(visits.LENGTH):
        if t in TIMES:
            a = state.driver.agent
            if not np.array_equal(shadows[0].h, a.h) or (t == KEEP and not np.array_equal(shadows[1].h, a.h)):
                raise ValueError("Could not reconstruct the reference hidden state")
            scores, checksums = compare(state, shadows[1].h)
            checks[t] = (visits.Trace(), checksums[0])
            outputs.append((scores, checksums))
            shadows = ()
        if t + KEEP in TIMES:
            shadows = (copy_stream(state.driver.agent), copy_stream(state.driver.agent))
            shadows[1].h.fill(0.0)
        event = state.step(shadows)
        if not np.array_equal(event[-1], expected[t]):
            raise ValueError("Uninterrupted requests changed")
        main.observe(t + 1, *event)
        for start, (trace, digest) in tuple(checks.items()):
            trace.observe(t + 1 - start, *event)
            if trace.steps == FOLLOW:
                if not np.array_equal(np.frombuffer(trace.digest.digest(), dtype=np.uint8), digest):
                    raise ValueError("Unchanged fork differs from uninterrupted driving")
                del checks[start]
    if checks or not np.array_equal(np.frombuffer(main.digest.digest(), dtype=np.uint8), original):
        raise ValueError("Uninterrupted control did not match the lifetime archive")
    return tuple(np.stack(a) for a in zip(*outputs, strict=True))


def check(v, digests):
    base = (len(archive.BODIES), len(archive.DELAYS), len(TIMES), len(ARMS))
    if (
        v.shape != (*base, cohort.LIVES, len(FIELDS))
        or not np.isfinite(v).all()
        or digests.shape != (*base, 32)
        or digests.dtype != np.uint8
        or not digests.any(-1).all()
    ):
        raise ValueError("Missing or non-finite memory outcomes")
    if (
        np.max(abs(v[..., :3])) > 1.000001
        or (v[..., 3:] < 0).any()
        or (v[..., 3] > 1).any()
        or (v[..., 4] % 1).any()
        or (v[..., 4] > 4 * FOLLOW).any()
    ):
        raise ValueError("Impossible reward, reading count or crash count")
    for a in (v, digests):
        if not np.array_equal(a[:, :, 0, 0], a[:, :, 0, 2]):
            raise ValueError("Rebuilding from the beginning must be the same as continuing")


def read(case, i):
    expected = identity(case, i)
    with np.load(path(case, i), allow_pickle=False) as data:
        if set(data) != {*expected, "values", "digests"} or any(
            not np.array_equal(data[k], v) for k, v in expected.items()
        ):
            raise ValueError("Unexpected history conditions or checkpoint")
        result = data["values"], data["digests"]
    check(*result)
    return result


def collect(pool, i, *, resume, replay):
    work = {}
    order = sorted(archive.BODIES, key=lambda b: b != "quad")
    for case in CASES:
        if path(case, i).exists() and not replay:
            if not resume:
                raise FileExistsError(path(case, i))
            read(case, i)
            continue
        net = lifetime.model(case, i)
        _, packed, original = visits.read(case, i)
        work[case] = (net, packed, original)
    pending = {}
    for b, (d, delay), (case, (net, packed, original)) in product(order, enumerate(archive.DELAYS), work.items()):
        j = archive.BODIES.index(b)
        job = (net, b, visits.starts(i), delay, packed[j, d], original[j, d])
        pending[case, b, d] = pool.submit(visit, job)
    for case in work:
        jobs = [pending[case, b, d].result() for b, d in product(archive.BODIES, range(len(archive.DELAYS)))]
        results = [
            np.stack(col).reshape(len(archive.BODIES), len(archive.DELAYS), *col[0].shape)
            for col in zip(*jobs, strict=True)
        ]
        check(*results)
        if replay:
            for a, b in zip(results, read(case, i), strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            archive.output(path(case, i), values=results[0], digests=results[1], **identity(case, i))
            read(case, i)
        print("Replayed" if replay else "Measured", "state intervention", case, i, flush=True)


def validate():
    inventory = {path(k, i) for k, i in product(CASES, lifetime.FITS)}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Missing or unexpected state interventions")
    for k, i in product(CASES, lifetime.FITS):
        read(k, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def describe(v):
    expected = (
        len(lifetime.FITS),
        len(archive.BODIES),
        len(archive.DELAYS),
        len(TIMES),
        len(ARMS),
        cohort.LIVES,
        len(FIELDS),
    )
    if v.shape != expected or not np.isfinite(v).all():
        raise ValueError("Missing or non-finite matched interventions")

    def group(part):
        # Runs, decision points, interventions and measured outcomes.
        a = v[:, part].mean((1, 2, 5))
        raw = a.mean(0)
        rows = {}
        for j, k in enumerate(ARMS):
            rows[k] = {label: raw[:, j, m].tolist() for m, label in enumerate(FIELDS)}
            if j:
                differences = a[:, :, j, :] - a[:, :, 0, :]
                d = {}
                for m, label in enumerate(FIELDS):
                    result = capacity._family({str(t): differences[:, ti, m] for ti, t in enumerate(TIMES)})
                    d[label] = [
                        {f: b for f, b in r.items() if f not in ("p", "passed", "adjusted")} for r in result.values()
                    ]
                rows[k]["change"] = d
        return rows

    return {"main": group(statistics.MAIN), "extra": group(statistics.EXTRA)}


def summary():
    return {
        "age": [n * 0.08 for n in TIMES],
        "fits": lifetime.FITS,
        "records": {k: describe(np.stack([read(k, i)[0] for i in lifetime.FITS])) for k in CASES},
    }


def results(data):
    from .tables import estimate, number, table

    parts = [
        "# Does older memory help the next twenty seconds?",
        "[Intervention design](history-design.md) · [Uninterrupted visits](lifetime-design.md) · [Reproduction](reproduce.md)",
        "We take the same body at the same instant, preserve the pending command, feedback, previous packet and both random streams, then change the recurrent tensor once. Full keeps it. Recent rebuilds it with the last 2.56 seconds of actual inputs and commands. Empty clears it. We let all three act freely from there.",
        "The first Recent comparison reconstructs from birth. It must exactly reproduce Full. Older information can still enter through recent motor commands and observations. Within a model all three copies start together. The two widths can reach different physical states.",
        "Every age uses the same eight blocks. Intervals describe paired differences across those blocks. They are exploratory and do not provide independent confirmation. The outcome covers the next 20 seconds, excluding the earlier history. Crashes are new events in that period.",
    ]
    for name, title in (("main", "Seven main bodies"), ("extra", "Four additional bodies")):
        parts.append("## " + title)
        for k in CASES:
            rows = data["records"][k][name]
            parts.append("### " + lifetime.LABELS[k])

            def score(j, t, rows=rows):
                return [
                    f"{t:g} s",
                    *(number(rows[arm]["mean"][j], 5) for arm in ARMS),
                    *(estimate(rows[arm]["change"]["mean"][j], 5) for arm in ARMS[1:]),
                ]

            def effects(j, t, arm, rows=rows):
                diff = rows[arm]["change"]
                return [
                    f"{t:g} s",
                    arm.title(),
                    *(number(diff[m][j]["gain"], 5) for m in ("prefix", "late", "requests", "crashes")),
                    f"{diff['mean'][j]['positive']}/8",
                ]

            parts.append(
                table(
                    "Age at fork|Full|Empty|Recent|Empty − Full [95% interval]|Recent − Full [95% interval]",
                    [score(j, t) for j, t in enumerate(data["age"])],
                )
            )
            parts.append(
                table(
                    "Age at fork|Change|First 2.56 s Δ|Last 10 s Δ|Requests Δ|Crashes Δ|20 s wins",
                    [effects(j, t, arm) for j, t in enumerate(data["age"]) for arm in ARMS[1:]],
                )
            )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("evaluate", "replay"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=lifetime.FITS, default=lifetime.FITS)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
