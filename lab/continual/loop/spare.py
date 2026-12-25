"""Spend self-requested memory updates between consecutive 40 ms sensor packets."""

import numpy as np

from .. import motion_check
from . import archive, between, compute
from .policy import sigmoid
from .rhythm import Rhythm

FIELDS = between.FIELDS
METHODS = ("learned", "shuffled", "even", "age", "none", "one", "two")
EXTRA = {"free": (2, 0.0), "costly": (2, 1.0), "cap1": (1, 0.25), "cap4": (4, 0.25), "cap8": (8, 0.25)}
MAX_CAP = 8
CLOCK = 120903
AGE = 120904


def draws(seeds, cycles):
    """Reserve every depth independently, including draws a controller will never use."""
    return np.stack([np.random.default_rng([s, CLOCK]).random((2 * cycles, MAX_CAP)) for s in seeds], axis=-1)


def write(agent, uniforms):
    """After issuing a command, only the memory and call counter may change."""
    rows = np.arange(len(agent.h))
    counts = np.zeros(len(rows), dtype=np.uint8)
    out = agent.out
    for level, sample in enumerate(uniforms, 1):
        probability = sigmoid(out[..., 4].mean((1, 2)))
        rows = rows[sample[rows] < probability]
        if not len(rows):
            break
        state, out = agent._trial(agent.u[rows], rows)
        agent.h[rows] = state
        agent.calls[rows] += 1
        counts[rows] = level
    return counts


def visit(net, body, seeds, lag, *, cap=2, price=0.25, cycles=between.CYCLES, override=None, trace=False):
    """Return per-life FIELDS and the number of silent calls after each issued command.

    The calls field includes two real packets per 80 ms cycle. An override
    supplies only the silent counts, indexed by 40 ms packet and life.
    For live verification trace also returns the physical rewards at 40 ms.
    """
    n = len(seeds)
    if not n or lag not in archive.DELAYS or type(cycles) is not int or cycles < 1:
        raise ValueError("Invalid physical clock or empty visit")
    if type(cap) is not int or not 0 <= cap <= MAX_CAP or not np.isfinite(price) or price < 0:
        raise ValueError("Invalid computation budget or price")
    counts = np.zeros((2 * cycles, n), dtype=np.uint8)
    if override is None:
        uniforms = draws(seeds, cycles)[:, :cap]
    else:
        override = np.asarray(override)
        if (
            override.shape != counts.shape
            or override.dtype.kind not in "iu"
            or override.min() < 0
            or override.max() > cap
        ):
            raise ValueError("Expected bounded integer write counts for every packet and life")

    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds, price=price)
    pending = np.zeros_like(driver.agent.u)
    grants = np.ones(n, bool)
    feedback = np.zeros(n)

    def spend(t):
        if override is None:
            counts[t] = write(driver.agent, uniforms[t])
        else:
            between.write(driver.agent, override[t])
            counts[t] = override[t]

    rewards, power = [], []
    for t in range(0, 2 * cycles, 2):
        first = driver.start(np.stack([w.observation for w in worlds]), feedback, requests=grants)
        early = compute.move(worlds, pending if lag else first, 2)
        spend(t)
        second = driver.middle(np.stack([w.observation for w in worlds]), early)
        late = compute.move(worlds, first if lag else second, 2)
        spend(t + 1)
        _, feedback = driver.complete(late)
        pending = second
        if not np.array_equal(driver.agent.calls, 2 + counts[t] + counts[t + 1]):
            raise ValueError("A real packet or private update was lost")
        rewards.append(np.stack((early, late), -1))
        power.append((first**2 + second**2).mean(1) * 0.5)
    scores = np.stack(rewards, 1).reshape(n, 2 * cycles)
    values = np.stack(
        (
            scores.mean(1),
            scores[:, cycles:].mean(1),
            [w.crashes for w in worlds],
            2 + counts.sum(0) / cycles,
            np.mean(power, 0, dtype=np.float64),
        ),
        axis=-1,
    )
    return (values, counts, scores) if trace else (values, counts)


def schedules(counts, seeds):
    """Preserve each life total for shuffled/even and each packet total for age."""
    shuffled = compute.shuffled(counts, seeds)
    even = compute.even(counts.astype(np.int64)).astype(np.uint8)
    order = np.argsort(seeds)
    rng = np.random.default_rng([AGE, *sorted(seeds)])
    age = np.empty_like(counts)
    age[:, order] = rng.permuted(counts[:, order], axis=1)
    if any(not np.array_equal(v.sum(0), counts.sum(0)) for v in (shuffled, even)):
        raise ValueError("Life budget changed")
    if not np.array_equal(age.sum(1), counts.sum(1)):
        raise ValueError("Population budget changed at a packet")
    return {
        "shuffled": shuffled,
        "even": even,
        "age": age,
        **{key: np.full_like(counts, depth) for depth, key in enumerate(("none", "one", "two"))},
    }


def compare(net, body, seeds, lag, *, cycles=between.CYCLES, price=0.25):
    """Map each primary assignment to its actual visit and private count tape."""
    learned = visit(net, body, seeds, lag, cycles=cycles, price=price)
    results = {"learned": learned}
    for key, plan in schedules(learned[1], seeds).items():
        results[key] = visit(net, body, seeds, lag, cycles=cycles, price=price, override=plan)
    return results


def extrapolate(net, body, seeds, lag, *, cycles=between.CYCLES):
    """Change either price or available depth. Let the model request every write."""
    return {
        key: visit(net, body, seeds, lag, cycles=cycles, price=price, cap=cap) for key, (cap, price) in EXTRA.items()
    }
