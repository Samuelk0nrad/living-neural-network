"""Small, matched arrays for comparing research controllers without loading trial archives in the browser."""

import json

import numpy as np

from .. import transfer_results
from . import (
    checkpoint_choice,
    checkpoints,
    choice,
    horizon,
    horizon_results,
    motion,
    motion_choice,
    screen,
)

BODIES = checkpoints.BODIES


def record(label, means, trials, failures, *, parameters, goals=None):
    if (
        means.shape != (2, len(BODIES))
        or trials.shape[0] != 2
        or failures.shape != (2, len(checkpoints.FAILURES))
        or not np.allclose(means.mean(1), trials.mean(1), rtol=0, atol=1e-14)
    ):
        raise ValueError("Inconsistent timing, scores or failures")
    return {
        "label": label,
        "bodies": means.tolist(),
        "pairs": trials.tolist(),
        "failures": failures.tolist(),
        "weights": parameters,
        "goals": goals,
    }


def files():
    raw = json.loads(checkpoints.SOURCE.read_text())
    rows = checkpoint_choice.summarize(raw)
    ranked = checkpoint_choice.rank(rows)
    scores = {}
    for i, k in ranked:
        idx = checkpoints.RULES.index(k)
        trials = np.array([[np.mean(v[0]) for v in r["pair"][idx]] for r in raw["runs"] if r["init"] == i]).T
        r = rows[i, k]
        scores[f"{k}-{i}"] = record(
            f"{checkpoint_choice.RULES[k]} · {i}", r["bodies"], trials, r["failures"], parameters=4058
        )
    return {"rows": scores, "candidate": None, "starts": len(checkpoints.SEEDS)}


def development(summary, labels, parameters):
    values, candidate = summary[0], summary[-1]
    result = {}
    for k, scores in values.items():
        means = np.array([[scores[prefix + b].mean() for b in BODIES] for prefix in ("", "delayed_")])
        trials = np.array([scores["main"], scores["delayed"]])
        failures = np.array([scores["trials_failures"], scores["delayed_failures"]])
        goals = [float(scores[n].mean()) for n in ("feedback", "reversal", "moving")]
        result[k] = record(labels[k], means, trials, failures, parameters=parameters.get(k, 4058), goals=goals)
    return {"rows": result, "candidate": candidate, "starts": 24}


def research():
    groups = {"files": files()}
    for key, source, module in (
        ("memory", screen.SOURCE, choice),
        ("motion", motion.SOURCE, motion_choice),
        ("length", horizon.SOURCE, horizon_results),
    ):
        raw = json.loads(source.read_text())
        groups[key] = development(
            module.summarize(raw), module.NAMES, {r["case"]: r["parameters"] for r in raw["runs"]}
        )
    return {"bodies": {b: transfer_results.NAMES[b] for b in BODIES}, "groups": groups}
