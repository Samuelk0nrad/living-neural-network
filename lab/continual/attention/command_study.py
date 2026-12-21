"""Replay the locked command-effect diagnostic on the verified frozen memory estimators."""

from itertools import product

from ..run import arguments, run
from . import command_audit as audit
from . import fit, screen, trust

SOURCE = trust.FOLDER / "data/command-audit.json"
INITS = tuple(range(340, 346))
CELLS = tuple(product(audit.PREFIXES, audit.HISTORIES, audit.DELAYS, audit.GOALS, audit.COORDINATES))
METRICS = (
    "motion_rmse",
    "motion_null_rmse",
    "reward_rmse",
    "reward_null_rmse",
    "rank",
    "rank_nonzero",
    "rank_zero",
    "pair_regret",
    "pair_zero_regret",
    "menu_regret",
    "random_regret",
    "zero_regret",
    "best_rate",
    "zero_rate",
)


def seed(init):
    return 84000 + INITS.index(init)


def settings(cases=trust.CASES):
    return {
        "inits": INITS,
        "cases": tuple(cases),
        "fields": audit.GROUPS,
        "cells": CELLS,
        "metrics": METRICS,
        "menus_per_cell": audit.WORLDS * len(audit.FAMILIES) * len(audit.SHAPES),
        "ticks": 4,
        "proposals": "radius-square",
    }


def collect(net, init, *, world_seed=None):
    """Freeze and score one predictor on the same simulated states as its paired controls."""
    for weight in net.weights:
        weight.setflags(write=False)
    result = audit.measure(net, seed(init) if world_seed is None else world_seed)
    cells = {tuple(row[k] for k in audit.GROUPS): row for row in result["cells"]}
    menus = settings()["menus_per_cell"]
    if (
        len(result["cells"]) != len(CELLS)
        or cells.keys() != set(CELLS)
        or any(row["menus"] != menus for row in cells.values())
        or result["summary"]["menus"] != len(CELLS) * menus
    ):
        raise ValueError("Incomplete audit")
    return {
        "seed": result["seed"],
        "summary": [result["summary"][key] for key in METRICS],
        "rows": [[cells[cell][key] for key in METRICS] for cell in CELLS],
    }


def measure(case, init):
    net, meta = screen.estimator(trust.base_file(init), init, case, fit.OUTPUT)
    identity = {k: meta[k] for k in ("case", "init", "source", "weights", "parameters") if k in meta}
    return {**identity, **collect(net, init)}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(trust.CASES, INITS)), measure, **settings())
