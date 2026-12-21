"""Apply the predeclared four-reference screen without choosing a seed or opening fresh results."""

import json
from itertools import product

from .. import latency_selection, selection
from ..attention import choice, motion, physics_choice, scale, screen, trust
from . import data, study

REFERENCES = ("original", "zero", *trust.REFERENCE)
CONTENDERS = tuple(case for case, (method, _) in study.CASES.items() if method != "zero")


def original_runs():
    """Only take the registered unchanged GPU rows with the same feedback rule."""
    archive = physics_choice.scale_references()
    return [
        {**archive["runs"][model + "/adaptive", i], "case": "original-" + model}
        for model, i in product(study.MODELS, selection.INITS)
    ]


def validate(raw, folder=None, controls=scale.OUTPUT):
    """Require the same data within each seed and the precise assessed weights."""
    physics_choice.check_records(raw, study.settings(), study.KEYS, study.CASES)
    samples = {}
    for (case, i), fit, timing, visits in zip(study.KEYS, raw["training"], raw["times"], raw["runs"], strict=True):
        method, model = study.CASES[case]
        if fit.get("method") != method or fit["data"] != samples.setdefault(i, fit["data"]):
            raise ValueError("Wrong method or unmatched training data")
        if folder is not None:
            physics_choice.verify_local(study.path(folder, case, i), model, fit, timing, visits)
    if len(set(samples.values())) != len(samples):
        raise ValueError("Training seed reused the same examples")
    refs = physics_choice.scale_references()
    for model, i in product(study.MODELS, selection.INITS):
        old = refs["training"][model, i]
        if old["data"] == samples[i]:
            raise ValueError("Original training must use the earlier two-action examples")
        if folder is not None:
            physics_choice.verify_local(
                motion.checkpoint(controls, model, i),
                model,
                old,
                refs["times"][model, i],
                refs["runs"][model + "/adaptive", i],
            )
    if folder is not None:
        for i in selection.INITS:
            _, digest = data.prepare(i)
            if digest != samples[i]:
                raise ValueError(f"Different regenerated actions or outcomes at seed {i}")


def priority(case, contrasts):
    """Apply the registered ranking also when the best available comparison fails a screen."""
    if case not in CONTENDERS or set(contrasts) != set(REFERENCES):
        raise ValueError("Expected a candidate and all four comparisons")
    scores = contrasts.values()
    return (
        sum(not physics_choice.passed(d) for d in scores),
        sum(len(d["losses"]) for d in scores),
        sum(sum(v > 0 for v in d["failures"]) for d in scores),
        -min(min(d["ordinary"], d["delayed"]) for d in scores),
        case,
    )


def compare(values, case):
    model = study.CASES[case][1]
    return {
        ref: choice.compare(values, case, ref if ref in trust.REFERENCE else ref + "-" + model) for ref in REFERENCES
    }


def summarize(raw, folder=None, controls=scale.OUTPUT):
    validate(raw, folder, controls)
    cases = (*study.CASES, *("original-" + m for m in study.MODELS))
    values = choice.measurements([*raw["runs"], *original_runs()], cases, latency_selection.seeds)
    cpu = choice.summarize(json.loads(screen.SOURCE.read_text()))[0]
    values.update({ref: cpu[ref] for ref in trust.REFERENCE})
    rows = {case: compare(values, case) for case in CONTENDERS}
    rank = min(priority(case, row) for case, row in rows.items())
    return values, rows, rank[-1], rank[0] == 0


def nominated(path=study.SOURCE):
    """Return the single chosen recipe and whether it passed every development screen."""
    _, _, chosen, eligible = summarize(json.loads(path.read_text()))
    return chosen, eligible
