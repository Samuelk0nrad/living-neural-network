"""Cross the two shortlists on the same development fits. Include hidden goals in the selection."""

from functools import partial
from itertools import product
from pathlib import Path

from ..worlds.base import DT
from . import (
    command_interval,
    demo,
    latency_selection,
    proposal_sampling,
    ring,
    screen,
    selection,
    timed_goals,
    timing_check,
)
from .run import arguments, run

# These are global changes to the existing planner. No controller sees the
# body name, feedback condition or true goals. A new menu is drawn every step.
CASES = {
    "original": ("clean", 5, "p0.001", "uniform"),
    **{
        f"{variant}/{mode}": ("ends", 4, variant, mode)
        for variant, mode in product(
            ("p0.001", "p0.003", "full-slope"), ("uniform", "radius-square", "three-quarters", "half")
        )
    },
}


def transform(menu, mode):
    if mode in ("three-quarters", "half"):
        return menu * (0.75 if mode == "three-quarters" else 0.5)
    return proposal_sampling.transform(menu, mode)


def assess(net, ticks, mode, draws):
    choices = partial(transform, mode=mode)
    row = {}
    for key in ("trials", "delayed"):
        samples = []
        for name, seed in product(screen.BODIES, draws):
            body = screen.body(name, seed)
            if key == "delayed":
                body = timing_check.Delay(body)
            stats = command_interval.visit(net, body, seed, ticks, "budget", transform=choices)
            samples.append({"body": name, "seed": seed, **stats})
        row[key] = samples
    row["goals"] = [
        timed_goals.objectives(net, f, i, ticks, transform=choices) for f, i in product(ring.FAMILIES, draws)
    ]
    row["moving"] = [timed_goals.moving(net, i, ticks, transform=choices) for i in draws]
    return row


def measure(init, case, archives):
    draws = latency_selection.seeds(init)
    family, ticks, variant, mode = CASES[case]
    net = selection.configure(demo.load(archives / f"{family}-{ticks}-{init}.npz", centered=True), variant)
    return {"init": init, "case": case, **assess(net, ticks, mode, draws)}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=proposal_sampling.ARCHIVES)
    args = parser.parse_args()
    run(
        args,
        [(i, k, args.archives) for k, i in product(CASES, selection.INITS)],
        measure,
        cases=CASES,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=timing_check.DELAY,
    )
