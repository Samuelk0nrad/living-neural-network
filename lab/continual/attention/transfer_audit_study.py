"""Reproduce the observed development visits, retaining matched counterfactual summaries."""

import json
from functools import lru_cache
from itertools import product

import numpy as np

from .. import latency_selection, screen, selection
from ..run import arguments, run
from . import motion, motion_choice, reached_study, trust
from . import transfer_audit as audit
from .command_audit import DELAYS

SOURCE = trust.FOLDER / "data/transfer-audit.json"
GROUPS = tuple(product(audit.DRIVERS, DELAYS))
JOBS = tuple(product(selection.INITS, screen.BODIES))


def settings():
    return {
        "inits": selection.INITS,
        "seeds": [list(latency_selection.seeds(i)) for i in selection.INITS],
        "bodies": screen.BODIES,
        "groups": GROUPS,
        "drivers": audit.DRIVERS,
        "prefixes": audit.CHECKS,
        "primary": audit.PRIMARY,
        "shared": audit.SHARED,
        "metrics": audit.METRICS,
        "targets": audit.PROXIES,
        "visits": ("mean128", "failures128", "mean250", "failures250"),
        "ticks": audit.TICKS,
        "proposals": "radius-square",
    }


@lru_cache(maxsize=1)
def reference():
    saved = json.loads(motion.SOURCE.read_text())
    motion_choice.validate(saved)
    return {
        (r["init"], t["body"], r["case"], delay, t["seed"]): t
        for r in saved["runs"]
        if r["case"] in audit.DRIVERS
        for delay, key in zip(DELAYS, ("trials", "delayed"), strict=True)
        for t in r[key]
    }


def measure(init, name):
    digests = reached_study.checkpoints(init)
    models = reached_study.load(init, digests)
    seeds = latency_selection.seeds(init)
    rows = []
    for driver, delay in GROUPS:
        visits, parts = [], []
        for seed in seeds:
            stats, prefix, cells = audit.visit(models, driver, name, seed, delay)
            if stats != reference()[init, name, driver, delay, seed]:
                raise ValueError(f"{init} {name} {driver} {delay} {seed} changed a development visit")
            visits.append([*prefix, stats["mean"], stats["crashes"]])
            parts.append(cells)
        shared = np.array([[s for s, _ in cells] for cells in parts])
        forecasts = np.array([[f for _, f in cells] for cells in parts])
        rows.append([visits, shared.mean(0).tolist(), forecasts.mean(0).tolist()])
    return {"init": init, "body": name, "sha256": digests, "rows": rows}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, JOBS, measure, **settings())
