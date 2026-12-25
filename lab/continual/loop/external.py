"""Transfer to unmodified DeepMind Control Suite tasks. Simulation imports are evaluation-only."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from itertools import product

import numpy as np

from .. import command_interval
from ..proposals import spec
from . import archive, capacity, cohort, consequence, guards, post, statistics, utility
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "external"
VERSIONS = {"dm-control": "1.0.54", "mujoco": "4.2.0", "mujoco-core": "4.2.0", "numpy": "2.5.5", "dm-env": "2.0"}
DOMAINS = {
    "acrobot": ("swingup", "swingup_sparse"),
    "ball_in_cup": ("catch",),
    "cartpole": ("balance", "balance_sparse", "swingup", "swingup_sparse"),
    "finger": ("spin", "turn_easy", "turn_hard"),
    "pendulum": ("swingup",),
    "point_mass": ("easy",),
    "reacher": ("easy", "hard"),
}
TASKS = tuple((d, t) for d, tasks in DOMAINS.items() for t in tasks)
WINDOWS = 100
COLUMNS = ("mean", "last", "power", "peak")
CONTROL = ("idle", "random", "rank", "rank40", "direct", "physics")
MAIN = (*CONTROL, *utility.LEARNED)
CONTRASTS = (
    ("physics", "direct"),
    ("physics", "rank"),
    ("physics", "idle"),
    ("changing", "visible"),
    ("mixed", "visible"),
    ("changing", "rank"),
    ("mixed", "rank"),
)
TAPES = (120601, 120602)


def cases():
    arms = {k: cohort.FITS for k in MAIN}
    arms.update({k: capacity.FITS for k in capacity.CASES if k != "baseline"})
    for key, s in consequence.SERIES.items():
        arms.update({key + "-" + method: cohort.FITS for method in s.trainable})
    return arms


def starts(i):
    first = 820000 + cohort.FITS.index(i) * cohort.LIVES
    return tuple(range(first, first + cohort.LIVES))


@lru_cache(maxsize=24)
def source(case, i):
    if case in ("affine", "sparse", "varied"):
        from . import response_learning

        return response_learning.source(case, i)
    if case == "equal" and i in cohort.FITS:
        path = post.path(case, i)
        return post.check(path, case, i), archive.digest(path)
    if i not in cases()[case]:
        raise ValueError("Unregistered fit")
    if case in ("idle", "random"):
        return None, case
    if case in ("rank", "rank40"):
        return spec.rank(cohort.RANKS[cohort.FITS.index(i)])
    if case in ("direct", "physics"):
        path = post.path(case, i)
        return post.check(path, case, i), archive.digest(path)
    if case in utility.LEARNED:
        other = utility.FITS[cohort.FITS.index(i)]
        return utility.model(case, other), utility.identity(case, other)
    if case in capacity.CASES:
        return capacity.model(case, i, "online"), archive.digest(capacity.path(case, i, "online"))
    series, key = case.split("-", 1)
    s = consequence.SERIES[series]
    return consequence.model(s, key, i), archive.digest(s.path(key, i))


def fingerprint(*arrays):
    content = hashlib.sha256()
    for a in arrays:
        values = np.asarray(a, dtype="<f8")
        content.update(np.asarray((values.ndim, *values.shape), dtype="<i8").tobytes())
        content.update(values.tobytes())
    return content.hexdigest()


def observation(ts):
    values = np.concatenate([np.asarray(v, dtype=float).ravel() for v in ts.observation.values()])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observation in external world")
    return values


def duration(env):
    steps = 0.04 / env.control_timestep()
    if not np.isclose(steps, round(steps), atol=1e-10, rtol=0) or steps < 1:
        return None
    return round(steps)


def environment():
    from dm_control import suite

    if any(version(k) != v for k, v in VERSIONS.items()):
        raise ValueError("Use the pinned external simulation environment")
    selected = []
    for key in suite.BENCHMARKING:
        env = suite.load(*key, task_kwargs={"random": 32})
        try:
            n = sum(int(np.prod(s.shape)) for s in env.observation_spec().values())
            if n <= 12 and env.action_spec().shape[0] <= 2 and duration(env) is not None:
                selected.append(key)
        finally:
            env.close()
    if tuple(selected) != TASKS:
        raise ValueError("Different tasks for the registered interface limits")


class Body:
    """The same flat wire adapter for every task. Only this object touches the simulator."""

    def __init__(self, env, seed, delay):
        self.env = env
        self.delay = delay
        self.repeat = duration(env)
        if self.repeat is None or delay not in archive.DELAYS:
            raise ValueError("Unsupported native clock")
        initial = env.reset()
        x = observation(initial)
        motor = env.action_spec()
        if len(motor.shape) != 1 or not np.all(motor.minimum == -1.0) or not np.all(motor.maximum == 1.0):
            raise ValueError("Unexpected motor range")
        g = np.random.default_rng([seed, TAPES[0]])
        self.sensors = g.permutation(len(x))
        self.motors = motor.shape[0]
        self.order = g.permutation(self.motors)
        self.x = x[self.sensors]
        self.pending = np.zeros(self.motors)
        self.initial = fingerprint(env.physics.get_state(), self.sensors, self.order, self.x)
        self.commands = []
        self.reward = []

    def send(self, cmd):
        cmd = np.asarray(cmd, dtype=float)
        if cmd.shape != (self.motors,) or not np.isfinite(cmd).all() or np.any(abs(cmd) > 1):
            raise ValueError("Out-of-range action")
        applied = self.pending if self.delay else cmd
        self.pending = cmd.copy()
        self.commands.append(self.pending)
        u = applied[self.order]
        score = 0.0
        for _ in range(self.repeat):
            ts = self.env.step(u)
            if ts.last() or ts.reward is None:
                raise ValueError("Expected one continuous eight-second visit")
            score += float(ts.reward)
        self.x = observation(ts)[self.sensors]
        self.reward.append(score / self.repeat)
        return self.reward[-1]


def drive(body, case, net, seed, windows=WINDOWS):
    if case in ("idle", "random"):
        rng = np.random.default_rng([seed, TAPES[1]])
        for _ in range(2 * windows):
            body.send(np.zeros(body.motors) if case == "idle" else rng.uniform(-1, 1, body.motors))
    elif case in ("rank", "rank40"):
        ticks = 4 if case == "rank" else 2
        menus = command_interval.proposals(seed, body.motors, ticks, "budget")
        agent = net.make_agent(seed)
        before = np.append(body.x, 0.0)
        agent.connect(len(before), body.motors)
        for _ in range(4 * windows // ticks):
            command = agent.choose(before, guards.transform(next(menus)), horizon=2, reward=True)
            reward = sum(body.send(command) for _ in range(ticks // 2)) / (ticks // 2)
            after = np.append(body.x, reward)
            agent.observe(command, after - before, before=before)
            before = after
    else:
        agent = Rhythm(net, len(body.x), body.motors, [seed])
        feedback = np.zeros(1)
        for _ in range(windows):
            first = agent.start(body.x[None], feedback, requests=np.ones(1, bool))
            early = body.send(first[0])
            second = agent.middle(body.x[None], np.array([early]))
            _, feedback = agent.complete(np.array([body.send(second[0])]))
    scores = np.asarray(body.reward)
    actions = np.asarray(body.commands)
    if len(scores) != 2 * windows or not np.isfinite(scores).all() or scores.min() < -1e-8 or scores.max() > 1 + 1e-8:
        raise ValueError("Invalid native reward or visit length")
    return (
        (scores.mean(), scores[windows:].mean(), np.square(actions).mean(), scores.max()),
        body.initial,
        fingerprint(actions, scores),
    )


def episode(key, seed, delay, case, net):
    from dm_control import suite

    env = suite.load(*key, task_kwargs={"random": seed})
    try:
        return drive(Body(env, seed, delay), case, net, seed)
    finally:
        env.close()


def _visit(args):
    case, i, b, d = args
    net, _ = source(case, i)
    return list(zip(*(episode(b, s, d, case, net) for s in starts(i)), strict=True))


def path(case, i):
    if i not in cases().get(case, ()):
        raise ValueError("Unknown combination of method and fit")
    return ROOT / "trials" / f"{case}-{i}.npz"


def identity(case, i, *, draws=None):
    return {
        "case": case,
        "block": i,
        "seeds": starts(i) if draws is None else tuple(draws),
        "version": tuple(VERSIONS.items()),
        "tasks": TASKS,
        "delays": archive.DELAYS,
        "windows": WINDOWS,
        "clock_ms": 40,
        "fields": COLUMNS,
        "tapes": TAPES,
        "source": source(case, i)[1],
    }


def check(case, i, rows, *, draws=None):
    meta = identity(case, i, draws=draws)
    if set(rows) != set(meta) | {"values", "initial", "actions"} or any(
        not np.array_equal(rows[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different source, tasks or simulator")
    v = rows["values"]
    shape = (len(TASKS), len(archive.DELAYS), len(meta["seeds"]))
    if (
        v.shape != (*shape, len(COLUMNS))
        or not np.isfinite(v).all()
        or np.any(v < -1e-8)
        or np.any(v > 1 + 1e-8)
        or np.any(v[..., 3] + 1e-12 < np.maximum(v[..., 0], v[..., 1]))
    ):
        raise ValueError("Invalid native reward or effort")
    for field in ("initial", "actions"):
        if (
            rows[field].shape != shape
            or rows[field].dtype.kind != "U"
            or not np.all(np.char.str_len(rows[field]) == 64)
        ):
            raise ValueError("Missing fingerprints")
    if not np.array_equal(rows["initial"][:, 0], rows["initial"][:, 1]):
        raise ValueError("Motor lag changed the initial conditions")
    if case == "idle" and (np.any(v[..., 2]) or not np.array_equal(rows["actions"][:, 0], rows["actions"][:, 1])):
        raise ValueError("Inconsistent zero action")


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(case, i, rows)
    return rows


def compare(rows, other):
    for k in ("actions", "initial", "values"):
        np.testing.assert_array_equal(rows[k], other[k], err_msg="Different replay for " + k)


def measure(pool, case, i, *, resume, replay):
    target = path(case, i)
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(case, i)
        return
    original = read(case, i) if replay else None
    data = identity(case, i)
    tasks = product([case], [i], TASKS, archive.DELAYS)
    rows = pool.map(_visit, tasks)
    for k, arrays in zip(("values", "initial", "actions"), zip(*rows, strict=True), strict=True):
        a = np.asarray(arrays)
        data[k] = a.reshape(len(TASKS), len(archive.DELAYS), *a.shape[1:])
    check(case, i, data)
    if case != "idle" and path("idle", i).is_file():
        np.testing.assert_array_equal(read("idle", i)["initial"], data["initial"])
    if replay:
        compare(original, data)
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    inventory = set()
    for i in cohort.FITS:
        reference = read("idle", i)["initial"]
        for k, fits in cases().items():
            if i in fits:
                rows = read(k, i)
                if not np.array_equal(reference, rows["initial"]):
                    raise ValueError("Initial state or anonymous wires changed")
                inventory.add(path(k, i))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected external trial inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def reduce_tasks(v):
    """Average tasks first so a domain with four variants cannot dominate the result."""
    if v.shape[1] != len(TASKS):
        raise ValueError("Missing benchmark tasks")
    return np.stack([v[:, [j for j, (b, _) in enumerate(TASKS) if b == domain]].mean(1) for domain in DOMAINS], 1)


def summarize(a):
    by_domain = reduce_tasks(a)
    return {
        "mean": float(by_domain[..., 0].mean()),
        "equal_tasks": float(a[..., 0].mean()),
        "blocks": by_domain[..., 0].mean((1, 2, 3)).tolist(),
        "margins": by_domain[..., 0].mean((0, 1, 3)).tolist(),
        "late": float(by_domain[..., 1].mean()),
        "early": float((2 * by_domain[..., 0] - by_domain[..., 1]).mean()),
        "effort": float(by_domain[..., 2].mean()),
        "domains": dict(zip(DOMAINS, by_domain[..., 0].mean((0, 2, 3)).tolist(), strict=True)),
        "tasks": a[..., 0].mean((0, 2, 3)).tolist(),
        "positive": (a[..., 3] > 0).mean((0, 2, 3)).tolist(),
    }


def summary():
    rows = {k: np.stack([read(k, i)["values"] for i in ids]) for k, ids in cases().items()}
    records = {k: summarize(a) for k, a in rows.items()}
    for k in ("idle", "rank", "physics"):
        records[k + "-eight"] = summarize(rows[k][: len(capacity.FITS)])
    tests = statistics.family(
        {a + "-" + b: statistics.effect(records[a]["blocks"], records[b]["blocks"]) for a, b in CONTRASTS}
    )
    return {"records": records, "tests": tests, "tasks": TASKS, "domains": list(DOMAINS), "versions": VERSIONS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for key in ("evaluate", "replay"):
        mode.add_argument("--" + key, action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS)
    p.add_argument("--cases", nargs="+", choices=cases())
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for case in args.cases or cases():
            for i in args.fits or cases()[case]:
                if i not in cases()[case]:
                    if args.cases:
                        raise ValueError("Unsupported training block")
                    continue
                measure(pool, case, i, resume=args.resume, replay=args.replay)
