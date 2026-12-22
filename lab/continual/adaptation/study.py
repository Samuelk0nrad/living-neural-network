"""Matched GPU training on the original paired examples and their longer reward histories."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from ..attention import motion, scale, scale_data, trust
from ..data import SHAPES
from ..decisions import confirm
from ..decisions.study import gpu
from . import model

FOLDER = trust.FOLDER.with_name("round-9")
CACHE = trust.CACHE.with_name("r9")
COHORTS = {
    "adaptation": (model.CASES, (900, 140000, 9109), "fresh"),
    "calibration": (model.CALIBRATION, (920, 144000, 9219), "calibration"),
    "sensors": (model.INTERACTIONS, (940, 148000, 9409), "sensors"),
    "selection": (model.SELECTION, (960, 152000, 9619), "selection"),
    "replication": (
        {k: model.INTERACTIONS[k] for k in ("original", "fit-local", "fit-cross")},
        (980, 156000, 9817),
        "replication",
    ),
}
INITS = tuple(range(900, 912))
BLOCKS, PASSES, BATCH, _ = scale.REGIMES["small"]
MOTION = 8
HISTORY = 18


def arguments(parser):
    parser.add_argument("--cohort", choices=COHORTS, default="adaptation")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cases", nargs="+", choices=model.RECIPES)
    parser.add_argument("--inits", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cases, (first, _, _), folder = COHORTS[args.cohort]
    args.folder = args.folder or CACHE / folder
    args.inits = args.inits or tuple(range(first, first + 12))
    if (args.cases and (not set(args.cases) <= cases.keys() or len(set(args.cases)) != len(args.cases))) or (
        len(set(args.inits)) != len(args.inits) or not set(args.inits) <= set(range(first, first + 12))
    ):
        parser.error("Use the designated training methods and seeds once each")
    return args


def fingerprint(groups):
    h = hashlib.sha256()
    for group in groups:
        for x in group:
            h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def prepare(init):
    long = [scale_data.dataset(init, i, BLOCKS, history=HISTORY) for i in range(len(SHAPES))]
    short = [(x[:, -MOTION - 1 :], u, y) for x, u, y in long]
    return (short, long), (fingerprint(short), fingerprint(long))


def plan(init):
    order = list(scale_data.schedule(init, BLOCKS, PASSES, BATCH))
    if len(order) != motion.UPDATES or any(len(indices) != BATCH for _, indices in order):
        raise ValueError("Unequal update budget")
    layouts, indices = zip(*order, strict=True)
    return order, fingerprint([(np.asarray(layouts, dtype="<i8"), np.asarray(indices, dtype="<i8"))])


def metadata(case, digests, order):
    return {
        "role": case,
        "training_rule": model.RECIPES[case].settings(),
        "short_data": digests[0],
        "long_data": digests[1],
        "schedule": order,
    }


def check_fit(row, init, case, file=None):
    spec = model.RECIPES[case]
    scale.verify_row(row, init, spec.architecture, file, parameters=spec.parameters)
    if (
        row["role"] != case
        or row["training_rule"] != spec.settings()
        or row["data"] != row["long_data" if spec.window else "short_data"]
    ):
        raise ValueError("Wrong training treatment or example prefix")
    if file is not None:
        net = model.load(file, case)
        if case in model.SELECTION and case != "original":
            initial = model.selection_matrix(init)
            for x, y in zip(np.split(net.matrix, 2, axis=1), np.split(initial, 2, axis=1), strict=True):
                if np.allclose(x, y):
                    raise ValueError("Untrained sensor projection")
        elif spec.features != "plain" and not np.any(net.matrix):
            raise ValueError("Feature transform was never trained")


def fit(folder, case, init, examples, digests, schedule, order, resume):
    from ..attention import accelerated

    spec = model.RECIPES[case]
    file = model.path(folder, case, init)
    extra = metadata(case, digests, order)
    if resume and file.with_suffix(".json").exists():
        row = json.loads(file.with_suffix(".json").read_text())
    else:

        def make(net):
            if case == "original":
                return accelerated.Trainer(net)
            from .training import Trainer

            return Trainer(net, spec)

        print(f"Fitting {case} {init}", flush=True)
        row = scale.train_scheduled(
            init,
            spec.architecture,
            file.parent,
            examples[spec.window],
            schedule,
            digests[spec.window],
            make,
            extra,
            factory=model.factory,
        )
    check_fit(row, init, case, file)
    if any(row[k] != v for k, v in extra.items()):
        raise ValueError("Mismatched schedules or training examples")
    return row


def train(folder, cases, inits, resume):
    gpu()
    for init in inits:
        examples, digests = prepare(init)
        schedule, order = plan(init)
        for case in cases:
            fit(folder, case, init, examples, digests, schedule, order, resume)
        del examples


def reproduce(folder, resume, init=800):
    """Rebuild one previous control and compare the short prefix, losses and file bytes."""
    examples, digests = prepare(init)
    reference = next(
        r for r in json.loads(confirm.SOURCE.read_text())["training"] if r["role"] == "control" and r["init"] == init
    )
    if digests[0] != reference["data"]:
        raise ValueError("Longer recording changed the training examples")
    result = fit(folder, "original", init, examples, digests, *plan(init), resume)
    if any(reference[key] != result[key] for key in ("sha256", "data", "losses", "parameters", "updates")):
        raise ValueError("Original training did not reproduce the archived model")
    print("Reproduced original file and losses", result["sha256"])


def records(folder, cases, inits):
    rows = []
    for case, init in product(cases, inits):
        file = model.path(folder, case, init)
        row = json.loads(file.with_suffix(".json").read_text())
        check_fit(row, init, case, file)
        times = json.loads(file.with_suffix(".times.json").read_text())
        rows.append({**row, "time": times})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reproduce", "train"))
    parser.add_argument(
        "--all-drivers", action="store_true", help="Reproduce all twelve original drivers for the bridge"
    )
    args = arguments(parser)
    if args.phase == "reproduce":
        if args.cohort != "adaptation" or args.cases or tuple(args.inits) != INITS:
            parser.error("Reproduce uses fixed Round 8 comparison files")
        gpu()
        for i in confirm.nominated().INITS if args.all_drivers else [800]:
            reproduce(args.folder.parent / "anchor", args.resume, i)
    elif args.all_drivers:
        parser.error("--all-drivers requires reproduce")
    else:
        train(args.folder, args.cases or COHORTS[args.cohort][0], args.inits, args.resume)
