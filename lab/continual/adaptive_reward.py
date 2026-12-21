"""Estimate how much older feedback helps using a few recent, measured outcomes."""

from itertools import product
from pathlib import Path

import numpy as np

from . import (
    context_learning,
    control_selection,
    demo,
    latency_selection,
    ring,
    scale_current,
    screen,
    selection,
)
from .run import arguments, run

CASES = {
    "fixed8": (8, 0),
    "fixed9": (9, 0),
    **{f"last{n}-check{k}": (n, k) for n, k in product((16, 24), (1, 2, 4))},
}
BASE = "fixed8"
SOURCE = scale_current.SOURCE.with_name("adaptive-reward.json")


def coefficient(short, long, target):
    """Fit the convex combination on already observed data. Ties use the shorter window."""
    difference = long - short
    size = difference @ difference
    return float(np.clip((target - short) @ difference / size, 0, 1)) if size > 0 else 0.0


def mixing_weight(model, memory, past, fit):
    """None means we cannot yet compare the two histories on real outcomes."""
    n, k, short = model.window, model.held, model.history
    if not k or memory[: -(short + k), -1].sum() == 0:
        return None
    # The latest k sensor readings are the test inputs. Their reward labels
    # are used to estimate one scalar only after we have predicted them.
    prefix = memory[:-k]
    queries = memory[-k:, :-2]
    predictions = [model.score(queries, fit(prefix[-w:], past)) for w in (short, n)]
    return coefficient(*predictions, memory[-k:, -2])


def adjusted(model, memory, past, fit):
    """Keep the original eight-step motion features throughout the comparison."""
    short, n = model.history, model.window
    model.last_mix = weight = mixing_weight(model, memory, past, fit)
    if not model.held:
        return fit(memory[-n:], past)
    if weight is None or weight == 0:
        return fit(memory[-short:], past)
    if weight == 1:
        return fit(memory[-n:], past)
    a, b, gain = fit(memory[-short:], past)
    x, y, _ = fit(memory[-n:], past)
    return a + weight * (x - a), float(b + weight * (y - b)), gain


class CalibratedHistory(context_learning.CalibratedProbe):
    """Same calibrated regression. Its final coefficients can use longer observed histories."""

    def adjust(self, memory, past=None):
        result = adjusted(self, memory, past, super().adjust)
        # Expose the values used in this decision without repeating any solves.
        self.last_gain = result[-1]
        return result


def configure(base, case):
    if case not in CASES:
        raise ValueError("Unknown combination of calibration windows")
    net = CalibratedHistory(0, "full-slope", penalty=0.001)
    for w, original in zip(net.weights, base.weights, strict=True):
        if w.shape != original.shape:
            raise ValueError("Use the existing trained network")
        w[:] = original
    net.window, net.held = CASES[case]
    net.reward_window = net.window + net.held
    return net


def measure(init, case, archives):
    draws = latency_selection.seeds(init)
    path = archives / f"ends-4-{init}.npz"
    net = configure(demo.load(path, centered=True), case)
    row = {
        "init": init,
        "case": case,
        "setting": CASES[case],
        **control_selection.assess(net, 4, "radius-square", draws),
    }
    print(
        init, case, *[round(float(np.mean([t["mean"] for t in row[k]])), 5) for k in ("trials", "delayed")], flush=True
    )
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=scale_current.REFERENCE)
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
