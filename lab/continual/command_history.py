"""Change how the model explores training worlds, keeping all fork commands fixed."""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    ring,
    screen,
    selection,
)
from .run import arguments, run

CASES = ("base", "hold2", "hold4", "sticky", "coast", "scale", "reverse")


def sequence(actions, seed, shape_id, slot, *, case):
    """Transform prefix commands causally. Keep the two branches at every fork unchanged."""
    if case not in CASES:
        raise ValueError("Unknown exploration method")
    if case == "base":
        return actions
    output = actions.copy()
    rng = np.random.default_rng([seed, 1764, shape_id, slot])
    for step in range(1, len(actions)):
        # Every fourth command starts a new pair of futures. No command
        # on the prefix can depend on the independent draw at that fork.
        offset = (step + 1) % rank_training.STRIDE
        if not offset:
            continue
        if case in ("hold2", "hold4"):
            if offset % int(case[-1]):
                output[step] = output[step - 1]
        elif case == "scale":
            output[step] *= np.max(np.abs(actions[step]), axis=-1, keepdims=True)
        else:
            change = rng.random(actions.shape[1]) < 0.5
            if case == "coast":
                output[step, change] = 0.0
            else:
                sign = 1 if case == "sticky" else -1
                output[step, change] = sign * output[step - 1, change]
    return output


def fit(init, case, **kwargs):
    return latency_training.fit(init, "ends", ticks=4, commands=partial(sequence, case=case), **kwargs)


def measure(init, case, archives):
    draws = latency_selection.seeds(init)
    base, updates = fit(init, case)
    if updates != 8192 or sum(w.size for w in base.weights) != 4058:
        raise ValueError("Changed pretraining budget")
    if archives:
        demo.save(base, archives / f"history-{case}-{init}.npz")
    net = selection.configure(base, "p0.001")
    row = control_selection.assess(net, 4, "radius-square", draws)
    means = [np.mean([t["mean"] for t in row[k]]) for k in ("trials", "delayed")]
    print(f"{init} {case} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return {"init": init, "case": case, "updates": updates, **row}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    run(
        args,
        [(i, k, args.archives) for k, i in product(CASES, selection.INITS)],
        measure,
        cases=CASES,
        inits=selection.INITS,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        calibration="p0.001",
        proposals="radius-square",
        ticks=4,
    )
