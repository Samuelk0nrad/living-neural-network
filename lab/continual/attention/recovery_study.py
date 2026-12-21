"""Run the predeclared hidden-change diagnostic on verified frozen checkpoints."""

from itertools import product

from ..run import arguments, run
from . import fit, recovery, screen, trust

SOURCE = trust.FOLDER / "data/recovery.json"
INITS = tuple(range(340, 346))
CONTROLS = ("zero", "random")
CASES = (*trust.CASES, *CONTROLS)
FIELDS = ("seed", "family", "change", "onset", "motor", "prefix_equal", "first_response", "pre")
SCORES = ("changed", "unchanged", "replay")


def seeds(init):
    if init not in INITS:
        raise ValueError("Use a development checkpoint")
    start = 82000 + 4 * (init - INITS[0])
    return range(start, start + 4)


def settings():
    return {
        "inits": INITS,
        "cases": CASES,
        "families": recovery.FAMILIES,
        "changes": recovery.CHANGES,
        "windows": recovery.WINDOWS,
        "fields": (*FIELDS, "windows"),
        "scores": SCORES,
        "ticks": 4,
        "proposals": "radius-square",
    }


def measure(case, init):
    record = {"case": case, "init": init, "rows": []}
    control = case if case in CONTROLS else None
    net = None
    if control is None:
        net, meta = screen.estimator(trust.base_file(init), init, case, fit.OUTPUT)
        record.update({k: meta[k] for k in ("source", "weights", "parameters") if k in meta})
    for seed in seeds(init):
        for row in recovery.suite(net, seed, control=control):
            # Store all measured means at full precision. Gains are exact differences.
            values = [[row["windows"][name][score] for score in SCORES] for name in recovery.WINDOWS]
            record["rows"].append([*(row[key] for key in FIELDS), values])
    return record


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(CASES, INITS)), measure, **settings())
