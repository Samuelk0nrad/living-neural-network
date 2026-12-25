"""Can one 40 ms command still use a hidden target after a physical disturbance?

Cross the signs of one brief goal cue and one independently oriented velocity
pulse on matched cables. Motor history stays external and constant across the
four conditions. A separate free-control visit lets the policy move throughout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds import HOLDOUT, Batch
from . import archive, cohort, exercises, interrupt
from .imagine import PathStream
from .rhythm import Rhythm

MODELS = ("w3072", "ae3072", "af3072", "ag3072")
METHODS = ("w", "ae", "af", "ag", "ag0")
SOURCES = (
    "33ad0070f2551282cd263de9022ee3b699c09f5e04e2417201be77b728c5a9fc",
    "05bd5601600bd0e72acf319c84b31e0c9d85a02a3473935c32a598d0f144cc69",
    "b6f94cb11981614acf7ed2b1a2c481f75ca0a0d5238560e3c4fd8da2c017236e",
    "4b4d8babaabc8c9985e223ed28ed198b81bb1d4b659d5be7ac085932d48584fd",
)
GAPS = (4, 8)
SEEDS = tuple(range(315000, 315800, 100))
COUNT = 32
FIELDS = (
    "own",
    "opposite_cue",
    "opposite_kick",
    "idle",
    "cue_distance",
    "kick_distance",
    "cue_hidden",
    "kick_hidden",
    "before",
    "after",
)
PHASES = ("masked", "recovery")
CANARIES = ("zero_cue", "zero_kick")
PRICE = 0.25
CUE = 0.48
KICK = 1.6
WINDOW = 8


def projections(method):
    if method not in METHODS:
        raise ValueError("Unknown rejoin method")
    if method in ("w", "ae"):
        return None
    return {"paths": 3, "extra": 0 if method == "ag0" else 2, "continuous": method != "af"}


def start(driver, x, r):
    # W and AE get the same two real packets per cycle as AF and AG.
    if isinstance(driver, Rhythm):
        return driver.start(x, r, requests=np.ones(len(x), bool))
    return driver.start(x, r)


def matched(rows, *arrays):
    if any(not np.array_equal(a, a[rows]) for a in arrays):
        raise ValueError("A non-hidden input differs between paired histories")


def masked(body, cue_swap):
    x = body.observation.copy()
    x[:, :2] = 0.0
    matched(cue_swap, x, body._drive, body._x.swapaxes(0, 1), body._v.swapaxes(0, 1))
    return x


def release(driver, x, cue_swap):
    """Reconstruct the first autonomous command using the other cue's h only."""
    a = driver.agent
    old_x, old_r, u, h = a.x, a.r, a.u, a.h
    elapsed = driver.elapsed.copy()
    old_target = old_x.reshape(len(x), -1, 4)[..., :2]
    if np.any(u) or np.any(old_r) or np.any(elapsed != 0.5) or np.any(x[:, :2]) or np.any(old_target):
        raise ValueError("Release needs zero command, hidden target, silent feedback and 40 ms packets")
    action = start(driver, x, np.zeros(len(x)))
    dx, dr = a.x - old_x, a.r - old_r
    matched(cue_swap, old_x, old_r, x, a.x, dx, a.r, dr, u, a.noise, elapsed)
    # A previous allocation, cached prediction or clock cannot explain the
    # effect if swapping h alone exactly reproduces the other cue's decision.
    state, out = a.net.advance(h[cue_swap], a.x, dx, a.r, dr, u, a.noise, elapsed[:, None, None], driver.price)
    if not np.array_equal(state, a.h[cue_swap]) or not np.array_equal(a.net.motor(out), action[cue_swap]):
        raise ValueError("Swapping only recurrent state did not recover the opposite decision")
    return action, h


def score(body, action):
    """Exactly one changed command. All copies receive seven later zeros."""
    twin = body.fork(np.arange(body.count))
    scores = [twin.step(action)]
    idle = np.zeros_like(action)
    scores.extend(twin.step(idle) for _ in range(WINDOW - 1))
    return np.mean(scores, axis=0)


def controlled(net, method, seed, gap, *, count=COUNT, cue=CUE, kick=KICK):
    if count < 1 or gap < 1 or min(cue, kick) < 0:
        raise ValueError("Invalid cable intervention")
    n = count + len(CANARIES)
    rng = np.random.default_rng([seed, 918])
    index = np.tile(np.arange(n), 4)
    grid = np.arange(4 * n).reshape(2, 2, n)
    cue_swap, kick_swap = grid[::-1].ravel(), grid[:, ::-1].ravel()
    body = Batch(rng, n, family=HOLDOUT, sensors=4, motors=2, ticks=2).fork(index)
    seeds = (seed + index).tolist()
    options = projections(method)
    driver = (
        Rhythm(net, 4, 2, seeds, price=PRICE)
        if options is None
        else PathStream(net, 4, 2, seeds, price=PRICE, **options)
    )
    agent = driver.agent
    zero = np.zeros(4 * n)
    idle = np.zeros_like(agent.u)
    # Matching the warm-up history across checkpoints makes the physical
    # challenge identical even when the unrestrained policies disagree.
    tape = rng.uniform(-0.75, 0.75, (2 * interrupt.WARM, n, 2)).astype(np.float32)
    reward = zero
    for first, second in tape.reshape(interrupt.WARM, 2, n, 2):
        start(driver, body.observation, reward)
        early = body.step(agent.issue(first[index]))
        driver.middle(body.observation, early)
        late = body.step(agent.issue(second[index]))
        _, reward = driver.complete(late)
    matched(index, agent.h, agent.x, agent.r, agent.u, body._goal, body._x.swapaxes(0, 1), body._v.swapaxes(0, 1))

    angle, direction = rng.uniform(-np.pi, np.pi, (2, n))
    offset = cue * np.column_stack((np.cos(angle), np.sin(angle)))
    pulse = kick * np.column_stack((np.cos(direction), np.sin(direction)))
    offset[count] = 0.0
    pulse[count + 1] = 0.0
    body._goal = body._x[0] + np.concatenate((offset, offset, -offset, -offset))
    matched(kick_swap, body._goal)
    body._observation = body._read()
    usage = np.zeros((4 * n, 2))

    def align_draws(window):
        # A stopped path can advance its RNG less often. Pair the uniforms by
        # physical window instead, leaving the actual continuation choices free.
        if options and options["extra"]:
            agent.draws = [np.random.default_rng([s, 921, window]) for s in seeds]

    for t in range(gap + 1):
        if t == 1:
            body._v[0] += np.concatenate((pulse, -pulse, pulse, -pulse))
            body._observation = body._read()
        start(driver, body.observation if t == 0 else masked(body, cue_swap), zero)
        body.step(agent.issue(idle))
        align_draws(2 * t)
        driver.middle(masked(body, cue_swap), zero)
        body.step(agent.issue(idle))
        if options and options["continuous"]:
            align_draws(2 * t + 1)
        driver.complete(zero)
        if options:
            usage[:, 0] += driver.before.sum(1)
            usage[:, 1] += driver.after.sum(1)

    action, h = release(driver, masked(body, cue_swap), cue_swap)
    # The pulse intentionally changes the motion readings. Noise, the actual
    # command history and timing are paired across both cue and pulse signs.
    matched(kick_swap, agent.noise, agent.r, driver.elapsed)
    own = score(body, action)
    pairs = (cue_swap, kick_swap)
    swapped = [score(body, action[p]) for p in pairs]
    distance = [abs(action - action[p]).mean(1) for p in pairs]
    hidden = [abs(h - h[p]).mean((1, 2, 3)) for p in pairs]
    values = np.column_stack((own, *swapped, score(body, idle), *distance, *hidden, usage / (gap + 1)))
    # Each canary has one null manipulation. Check all four cells separately
    # before reducing to one paired observation per independently drawn cable.
    for j in range(len(CANARIES)):
        rows = values[grid[:, :, count + j]]
        if np.any(rows[..., 4 + j]) or np.any(rows[..., 6 + j]) or np.any(rows[..., 0] != rows[..., 1 + j]):
            raise ValueError("A zero cue or zero disturbance changed the decision")
    return values.reshape(4, n, -1).mean(0)


def free_control(net, method, seed, gap, *, count=COUNT):
    """Use native warm-up, action and scheduling, allowing physical memory."""
    trace = interrupt.probe(net, seed, count=count, gap=gap, online=True, kick=KICK, projections=projections(method))
    windows = (trace[:, :, 1 : gap + 1], trace[:, :, gap + 1 :])
    return np.stack([w[..., 0].mean(2).T for w in windows], axis=1)


def trial(job):
    root, method, gap, seed = job
    key = "ag3072" if method == "ag0" else method + "3072"
    net, _ = exercises.model(key, root)
    return controlled(net, method, seed, gap), free_control(net, method, seed, gap)


def metadata():
    return {
        "models": MODELS,
        "methods": METHODS,
        "sources": SOURCES,
        "gaps": GAPS,
        "seeds": SEEDS,
        "count": COUNT,
        "fields": FIELDS,
        "family": HOLDOUT,
        "warmup": interrupt.WARM,
        "recovery": interrupt.RETURN,
        "canary_names": CANARIES,
        "interval_ms": 40,
        "cue": CUE,
        "kick": KICK,
        "price": PRICE,
        "window": WINDOW,
        "phases": PHASES,
        "arms": interrupt.ARMS,
    }


def validate(data):
    if any(not np.array_equal(data.get(k), v) for k, v in metadata().items()):
        raise ValueError("Different checkpoint, timing or cable design")
    shape = (len(METHODS), len(GAPS), len(SEEDS))
    for key, tail in (
        ("values", (COUNT, len(FIELDS))),
        ("canaries", (2, len(FIELDS))),
        ("free", (COUNT, 2, len(interrupt.ARMS))),
    ):
        x = data.get(key)
        if x is None or x.shape != (*shape, *tail) or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} shape or values")
        if key == "free":
            if (abs(x) > 1.00001).any():
                raise ValueError("Invalid free-control rewards")
            continue
        if (
            (abs(x[..., :4]) > 1.00001).any()
            or np.any(x[..., 4:] < 0)
            or np.any(x[..., 4:8] > 2.00001)
            or np.any(x[..., 8:] > 6)
        ):
            raise ValueError("Invalid cable reward, distance or budget")
        if not (x[..., 3] == x[0, ..., 3]).all():
            raise ValueError("Idle control differs across methods")
        if np.any(x[[0, 1, 4], ..., 8:]) or np.any(x[2, ..., 9]):
            raise ValueError("Unexpected projection window")
        for g, gap in enumerate(GAPS):
            counts = x[:, g, ..., 8:] * (4 * (gap + 1))
            if not np.allclose(counts, np.rint(counts), atol=1e-10, rtol=0):
                raise ValueError("Nonintegral projection count")
            if key == "values" and (
                not counts[2, ..., 0].any() or not counts[3, ..., 0].any() or not counts[3, ..., 1].any()
            ):
                raise ValueError("Missing AF or AG projections")
        if key == "canaries":
            for j in range(2):
                a = x[..., j, :]
                if np.any(a[..., 0] != a[..., j + 1]) or np.any(a[..., 4 + j]) or np.any(a[..., 6 + j]):
                    raise ValueError("Nonzero effect in a null intervention")


def measure(root, out, jobs):
    if jobs < 1:
        raise ValueError("Need a positive worker count")
    if tuple(archive.digest(exercises.checkpoint(k, root)) for k in MODELS) != SOURCES:
        raise ValueError("Unexpected pilot inputs")
    tasks = product((root,), METHODS, GAPS, SEEDS)
    with ProcessPoolExecutor(min(jobs, 2)) as pool:
        rows, free = zip(*pool.map(trial, tasks), strict=True)

    def cube(group):
        return np.stack(group).reshape(len(METHODS), len(GAPS), len(SEEDS), *group[0].shape)

    x = cube(rows)
    data = dict(**metadata(), values=x[..., :COUNT, :], canaries=x[..., COUNT:, :], free=cube(free))
    validate(data)
    archive.output(out, **data)


def read(path):
    with np.load(path, allow_pickle=False) as data:
        validate(data)
        return data["values"], data["free"]


def summary(path):
    """Pair within each cable before averaging. Both gaps reuse the same starts."""
    values, free = read(path)
    rows = []
    for i, method in enumerate(METHODS):
        for j, gap in enumerate(GAPS):
            v = values[i, j].mean((0, 1))
            f = free[i, j].mean((0, 1))
            rows.append(
                {
                    "method": method,
                    "gap": gap,
                    "cue": v[0] - v[1],
                    "kick": v[0] - v[2],
                    "idle": v[0] - v[3],
                    "before": v[8],
                    "after": v[9],
                    "free": f[0, 0],
                    "free_cue": f[0, 0] - f[0, 1],
                    "free_replay": f[0, 0] - f[0, -1],
                    "recovery": f[1, 0],
                }
            )
    return rows


def projection_effect(path):
    """AG minus the same weights without projections. Resample paired start blocks.

    Both gaps reuse each cable. Average them within the block first. Intervals
    describe variation among these starts for this fit only.
    """
    x, f = read(path)
    effects = np.concatenate((x[..., :1] - x[..., 1:4], f[..., :, interrupt.ARMS.index("free")]), axis=-1)
    blocks = (effects[METHODS.index("ag")] - effects[METHODS.index("ag0")]).mean(axis=(0, 2))
    draws = np.random.default_rng(12877).integers(0, len(blocks), (10_000, len(blocks)))
    lower, upper = np.quantile(blocks[draws].mean(1), [0.025, 0.975], axis=0)
    return {
        name: {"mean": float(values.mean()), "wins": int((values > 0).sum()), "interval": (float(lo), float(hi))}
        for name, values, lo, hi in zip(
            ("cue", "kick", "idle", "free", "recovery"), blocks.T, lower, upper, strict=True
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=cohort.CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    measure(args.root, args.out, args.jobs)
    for row in summary(args.out):
        print({k: round(float(v), 7) if isinstance(v, np.floating) else v for k, v in row.items()})
    print("AG minus AG0", projection_effect(args.out))
