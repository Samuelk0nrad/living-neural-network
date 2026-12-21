"""Change only the number of measured rewards used during planning."""

import json
from itertools import product
from pathlib import Path

from . import (
    control_choice,
    control_selection,
    demo,
    latency_selection,
    ring,
    scale_current,
    screen,
    selection,
)
from .run import arguments, run

WINDOWS = (4, 6, 8, 10, 12, 16, 24, 32)
DEFAULT = 8
CASES = {f"w{n}": n for n in WINDOWS}
SOURCE = control_choice.SOURCE.with_name("reward-window.json")


def model(path, window):
    if window not in WINDOWS:
        raise ValueError("Use only the declared reward windows")
    net = selection.configure(demo.load(path, centered=True), "p0.001")
    net.reward_window = window
    return net


def measure(init, case, archives):
    draws = latency_selection.seeds(init)
    window = CASES[case]
    path = archives / f"ends-4-{init}.npz"
    net = model(path, window)
    row = {
        "init": init,
        "case": case,
        "reward_window": window,
        **control_selection.assess(net, 4, "radius-square", draws),
    }
    if window == DEFAULT:
        scale_current.verify_default(row, json.loads(control_choice.SOURCE.read_text()))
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
