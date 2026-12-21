"""Measure how much useful longer-term information survives in the random-versus-zero comparison."""

from itertools import product

import numpy as np

from . import candidates, ring, timing_check
from . import replanning_audit as study
from .run import arguments, run

STARTS = tuple(range(74000, 74064))
DELAYS = (0, 2)
SOURCE = study.SOURCE.with_name("pair-audit.json")
KEYS = ("short", "one", "two", "three", "460", "341")
STREAM = 740


class EndpointDelay(timing_check.Delay):
    """Generated worlds report the reading and feedback at the end of each command."""

    def combine(self, first, last, ticks):
        return last


def world(name, seed, delay):
    body = study.world(name, seed)
    if not delay:
        return body
    wrapper = EndpointDelay if name in ring.FAMILIES else timing_check.Delay
    return wrapper(body, delay)


def sample(models, seed, snapshot, t, action, menus):
    saved, state, _ = snapshot
    pair = np.stack((np.zeros_like(action), action))
    held = candidates.evaluate_candidates(saved, pair, ticks=study.TICKS)

    # First compute all selection measurements. The independent stream is
    # read only for the two final outcomes, after the source differences.
    def difference(model, offset):
        future = menus[offset][t + 1 : t + study.WINDOW]
        values = []
        for j, first in enumerate(pair):
            path, _ = study.rollout(model, seed, saved, state, first, future)
            if path[0] != held[j, 0]:
                raise ValueError("Replanning changed the first reward")
            values.append(path.mean())
        return float(values[1] - values[0])

    return [
        float(held[1].mean() - held[0].mean()),
        *(difference(models[0], k) for k in study.EXTRA_OFFSETS),
        *(difference(model, study.TAIL_OFFSET) for model in models),
    ]


def commands(seed, motors):
    """Use a separate stream for the forced commands. Pair the same draws across timings."""
    return np.random.default_rng([seed, STREAM]).uniform(-1, 1, (len(study.STEPS), motors))


def trial(name, seed, delay):
    if name not in study.NAMES or seed not in STARTS or delay not in DELAYS:
        raise ValueError("Use only the reserved paired starts and timings")
    models = study.load(study.PRIMARY), study.load(study.SECOND)
    body = world(name, seed, delay)
    draws = study.menus(seed, body.motors)
    rewards, states = study.record(models[0], body, seed, draws)
    if delay and name in ring.FAMILIES:
        for saved, _, _ in states.values():
            # A delay wrapper hid the generated body's logging lists from record().
            saved.body.body.readings.clear()
            saved.body.body.commands.clear()
    menus = {k: study.menus(seed + k, body.motors) for k in (*study.EXTRA_OFFSETS, study.TAIL_OFFSET)}
    data = [
        sample(models, seed, states[t], t, a, menus)
        for t, a in zip(study.STEPS, commands(seed, body.motors), strict=True)
    ]
    return {"body": name, "seed": seed, "delay": delay, "visit": float(rewards.mean()), "differences": data}


def settings():
    return {
        "bodies": study.NAMES,
        "starts": STARTS,
        "delays": DELAYS,
        "steps": study.STEPS,
        "columns": KEYS,
        "ticks": study.TICKS,
        "window": study.WINDOW,
        "offsets": study.EXTRA_OFFSETS,
        "evaluation": study.TAIL_OFFSET,
        "primary": study.PRIMARY,
        "second": study.SECOND,
        "stream": STREAM,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(study.NAMES, STARTS, DELAYS)), trial, **settings())
