"""Offline function swaps on the frozen calibration histories. No changes to training or live files."""

import argparse
import json
from copy import copy
from itertools import pairwise, permutations, product

import numpy as np

from ..attention import scale, transfer_confirm
from ..attention.scale_choice import table
from ..decisions import audit, audit_results
from . import evaluate, model, report, results, validate

P = evaluate.Protocol("calibration", "original")
PHASE = "swaps"
SOURCE = P.source.with_name("swaps.json")
PAGE = SOURCE.parent.parent / "swaps.md"
ROLES = ("original", "matched", "stop-both")
PAIRS = tuple(pairwise(ROLES))
PARTS = ("Motion", "Prior", "Correction features")


def key(sources):
    return sources[0] if len(set(sources)) == 1 else "/".join(sources)


SOURCES = {key(t): t for pair in PAIRS for t in product(pair, repeat=3)}
PRIORS = {"prior/" + k: k for k in ROLES}
CFG = {**evaluate.settings("decisions", P), "phase": PHASE, "observers": (*SOURCES, *PRIORS)}


class Hybrid(scale.Predictor):
    """Inference only. Supply the entire prior and the entire regression basis separately."""

    def __init__(self, movement, prior, basis):
        self.__dict__.update(vars(movement))
        self.prior, self.basis = prior, basis

    def _gain(self, past, sensors):
        return (self.prior._gain(past, sensors)[0], self.basis._gain(past, sensors)[0]), None

    def _features(self, x, gains):
        prior, _, _, _ = self.prior._features(x, gains[0])
        _, hidden, design, pooled = self.basis._features(x, gains[1])
        return prior, hidden, design, pooled


def identities(digests):
    return {
        **{k: audit.fingerprint([digests[t] for t in sources]) for k, sources in SOURCES.items()},
        **{k: digests[source] for k, source in PRIORS.items()},
    }


def observe(init, body, resume):
    nets, hashes = {}, {}
    for role in ROLES:
        nets[role], hashes[role] = evaluate.controller(P, P.folder, init, role)
    observers = {k: Hybrid(*(nets[t] for t in sources)) for k, sources in SOURCES.items()}
    for k, source in PRIORS.items():
        # Use a separate observer. Setting the variant on the source would also change its live fit.
        observers[k] = copy(nets[source])
        observers[k].variant = "prior"
    return audit.measure_loaded(CFG, model.BASE, init, body, P.folder, observers, identities(hashes), resume)


def collect(jobs, resume):
    work = {(i, b): (i, b, resume) for _, i, b in audit.keys(CFG)}
    measured = transfer_confirm.execute(observe, work, jobs)
    return json.loads(json.dumps({**CFG, "runs": [measured[k] for k in work]}, allow_nan=False))


def measurements(doc):
    validate._check_settings(doc, CFG)
    _, rows, observations = validate.read(p=P)
    original_cfg, reference = observations["decisions"]
    drivers = {}
    files = {}
    for i in P.INITS:
        drivers[model.BASE, i] = rows[audit.DRIVER, i]
        for k, digest in identities({role: rows[role, i]["sha256"] for role in ROLES}).items():
            files[k + "-" + model.BASE, i] = digest
    data = audit_results.measurements(doc, CFG, files, drivers)
    _, values = data
    for name in audit.COMMON:
        if not np.array_equal(values[name], reference[name]):
            raise ValueError("Swaps changed the common histories")
    for role in ROLES:
        for name in audit.SCORES:
            old = reference[name][..., original_cfg["observers"].index(role)]
            new = values[name][..., CFG["observers"].index(role)]
            if not np.array_equal(old, new):
                raise ValueError(f"Swaps did not reconstruct {name} for {role}")
    endpoints = {}
    for j, k in enumerate(CFG["observers"]):
        source = SOURCES[k][0] if k in SOURCES else PRIORS[k]
        movement = values["motion_mse"][..., CFG["observers"].index(source)]
        if not np.array_equal(movement, values["motion_mse"][..., j]):
            raise ValueError("Changing scoring changed a forecast")
        if k in SOURCES:
            actual = values["endpoint_regret"][..., j]
            same = endpoints.setdefault(SOURCES[k][1:], actual)
            if not np.array_equal(actual, same):
                raise ValueError("Changing motion changed the measured-endpoint score")
    return data


def contributions(costs, a, b):
    """Average each signed change over all six paths from aaa to bbb, paired by training seed."""
    records = []
    for order in permutations(range(3)):
        sources = [a] * 3
        steps = [None] * 3
        for j in order:
            previous = costs[key(sources)]
            sources[j] = b
            steps[j] = costs[key(sources)] - previous
        records.append(steps)
    means = np.mean(records, axis=0)
    if not np.allclose(means.sum(0), costs[b] - costs[a], atol=1e-14, rtol=0):
        raise ValueError("Substitutions did not reconstruct the total")
    return means


def summarize(data):
    costs = {k: audit_results.by_fit(data, "menu_regret", k) for k in CFG["observers"]}
    endpoints = {k: audit_results.by_fit(data, "endpoint_regret", k) for k in CFG["observers"]}
    draws = results.resample(P.INITS, P.allocation[2])
    changes = {}
    for a, b in PAIRS:
        changes[a, b] = [results.estimate(diff, draws) for diff in (*contributions(costs, a, b), costs[b] - costs[a])]
    return costs, endpoints, changes


def markdown(data):
    costs, endpoints, changes = summarize(data)
    lines = [
        "# What changed inside the frozen model?",
        "",
        "These diagnostics reuse the 10,752 choices in the [calibration study](calibration.md).",
        "We exchanged whole functions between models from the same training",
        "seed. Each source supplies its own features and motion gain. The",
        "temporary regression and both calibration steps run again on the",
        "same real history. No hybrid was trained or used to drive a visit.",
        "",
        "The three intact combinations reproduce all saved decision statistics.",
        "The last column holds the scoring calculation fixed and supplies",
        "the measured future readings. Changing only the motion forecast",
        "leaves that column identical. Lower missed reward is better.",
    ]
    for a, b in PAIRS:
        lines.extend(
            [
                "",
                "## " + report.NAMES[a] + " to " + report.NAMES[b],
                "",
                *report.header(*PARTS, "Cost", "Measured endpoints"),
            ]
        )
        for sources in product((a, b), repeat=3):
            k = key(sources)
            lines.append(
                table(*(report.NAMES[t] for t in sources), f"{costs[k].mean():.6f}", f"{endpoints[k].mean():.6f}")
            )
        lines.extend(
            [
                "",
                "The change from swapping one function may depend on the others.",
                "Average its contribution over all six orders of replacement.",
                "Positive means more missed reward. The intervals resample all",
                "twelve paired seeds 20,000 times. They are descriptive.",
                "",
                *report.header("Replacement", "Mean change [95% interval]", "Lower cost", "Higher cost"),
            ]
        )
        for name, row in zip((*PARTS, "Total"), changes[a, b], strict=True):
            lines.append(table(name, report.interval(row), row["lower"], row["higher"]))
    lines.extend(
        [
            "",
            "## How would the initial prediction do on its own?",
            "",
            "These choices used the same two-step movement forecasts without",
            "a fitted correction. They never affected the subsequent history.",
            "Selecting a command uniformly at random would miss",
            f"{data[1]['random_regret'].mean():.6f} on average.",
            "",
            *report.header("Model", "Cost", "Prior alone", "Prior alone at measured endpoints"),
        ]
    )
    for k, role in PRIORS.items():
        lines.append(
            table(
                report.NAMES[role], f"{costs[role].mean():.6f}", f"{costs[k].mean():.6f}", f"{endpoints[k].mean():.6f}"
            )
        )
    lines.extend(
        [
            "",
            "Each attribution includes interactions with the calibration rule.",
            "The functions share some weights in an intact network. This test",
            "cannot determine which individual weight or update caused a change.",
            "",
            "[Diagnostic design](swap-protocol.md) · [Frozen choices](data/swaps.json) · [Calibration states](saturation.md)",
            "",
            report.LINKS,
            "",
        ]
    )
    return "\n".join(lines)


def run(jobs=None, resume=False, check=False):
    doc = json.loads(SOURCE.read_text()) if jobs is None else collect(jobs, resume)
    text = markdown(measurements(doc))
    if check:
        if text != PAGE.read_text() or doc != json.loads(SOURCE.read_text()):
            raise ValueError("Swapped decision records changed")
    else:
        if jobs is not None:
            scale.save_json(SOURCE, doc)
        PAGE.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Recompute all swaps from the calibrated networks")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.jobs if args.collect else None, args.resume, args.check)
