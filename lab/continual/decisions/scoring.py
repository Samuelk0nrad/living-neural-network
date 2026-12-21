"""Train the existing reward function on forecasts or measurements from the same alternative futures."""

import hashlib
import json
import re

import numpy as np

from .. import motion_results
from ..attention import motion, scale, scale_choice
from ..attention.scale_choice import table
from . import (
    additional,
    audit,
    audit_results,
    confirm,
    post,
    selection,
    stage_results,
    stages,
    study,
)

SOURCE = study.FOLDER / "data/scoring.json"
AUDIT = SOURCE.with_name("scoring-decisions.json")
ROLES = ("detached", "measured")
LABELS = {"physics": "Physics first", "detached": "Detached", "measured": "Measured"}


class Protocol(post.Protocol):
    phase, roles = "scoring", ROLES
    observers = ("original", "candidate", *LABELS)


def nominated():
    return Protocol("menus", *selection.nominated())


def train(p, folder, resume):
    post.train(p, folder, resume, lambda role, *_: {"reward_input": role})


def movements(folder, model, i):
    """Check all paired weights before keeping one fingerprint of the shared motion weights."""
    a, b = (scale.load(motion.checkpoint(folder / k, model, i), model, "fixed8") for k in ROLES)
    count = len(a.dynamics.weights)
    same = [np.array_equal(x, y) for x, y in zip(a.weights, b.weights, strict=True)]
    if not all(same[:count]) or all(same[count:]):
        raise ValueError("The two scorers must have identical movement and different reward weights")
    digest = hashlib.sha256()
    for x in a.dynamics.weights:
        digest.update(np.ascontiguousarray(x, dtype="<f8"))
    return digest.hexdigest()


def training(p, folder):
    model = p.gpu["candidate"][1]
    hashes = {i: movements(folder, model, i) for i in p.INITS}
    return [{**r, "motion": hashes[r["init"]]} for r in stages.training(p, folder, ROLES)]


def validate(raw, staged, base, p, folder=None):
    indexed = post.validate(raw, staged, base, p, training, folder)
    hashes = {}
    for fit in raw["training"]:
        if (
            fit.get("reward_input") != fit["role"]
            or "weighting" in fit
            or not re.fullmatch("[0-9a-f]{64}", fit.get("motion", ""))
            or hashes.setdefault(fit["init"], fit["motion"]) != fit["motion"]
        ):
            raise ValueError("Expected matched motion and distinct scoring treatments")
    if len(set(hashes.values())) != len(p.INITS):
        raise ValueError("Reused motion weights across independent seeds")
    return indexed


def observations(raw, staged, base, p, records, before, baseline, folder=None):
    obs = post.observations(raw, staged, base, p, records, before, baseline, folder)
    a, b = (obs[1]["motion_mse"][..., p.observers.index(k)] for k in ROLES)
    np.testing.assert_array_equal(a, b, err_msg="Different movement at evaluation")
    return obs


def report(summary, obs, p):
    scores, failures, comparisons, checks = summary
    decision = checks["measured"]["detached"]
    lines = [
        "# What should the reward function see during training?",
        "",
        "**Measured passed against Detached.**"
        if decision["promote"]
        else "**Measured did not pass against Detached.**",
        "This [exploratory comparison](scoring-protocol.md) reuses the twelve",
        "[physics checkpoints](stages.md), the same goal examples in the same",
        "order and the same test starts. All models continue learning movement.",
        "Physics first also allows reward gradients to change movement.",
        "Detached blocks those gradients. Measured keeps that separation and",
        "supplies measured endpoints instead of forecasts to the reward loss.",
        "At deployment all three must score their own predicted movement.",
        "",
        "## Changes in whole visits",
        "",
        "The first row isolates the effect of training on true movement.",
        "Positive reward changes favor the first column. Fits ahead counts",
        "training seeds out of twelve. Failure changes refer to planar crashes,",
        "cart falls and quad crashes under ordinary timing. Fewer is better.",
        "",
        table("Training", "Reference", "Ordinary", "Fits ahead", "40 ms", "Fits ahead", "Extra failures", "Pass"),
        table("---", "---", "---:", "---:", "---:", "---:", "---", "---"),
    ]
    for key, ref in (("measured", "detached"), ("detached", "physics"), ("measured", "physics")):
        a, b = (comparisons[key][ref][k] for k in ("main", "delayed"))
        change = [failures[key][k] - failures[ref][k] for k in ("raw_drone", "cartpole", "quad")]
        lines.append(
            table(
                LABELS[key],
                LABELS[ref],
                f"{a['gain']:+.5f}",
                a["positive"],
                f"{b['gain']:+.5f}",
                b["positive"],
                scale_choice.counts(change),
                "Yes" if checks[key][ref]["promote"] else "No",
            )
        )
    lines += [
        "",
        "## The same 10,752 decisions",
        "",
        "Detached and Measured have identical motion weights within each pair",
        "and identical movement errors on the [shared histories](fresh-decisions.md).",
        "The first cost is the reward missed using each model's forecasts.",
        "The second recomputes the choice offline with true future readings.",
        "Both compare with the best available command. Lower is better.",
        "The last columns compare the first cost with Detached, resampling",
        "twelve pairs of training seeds. Best chosen excludes all-tied sets.",
        "",
        table(
            "Training",
            "Forecast cost",
            "True readings cost",
            "Best chosen",
            "Gap RMSE",
            "Change",
            "95% interval",
            "Lower fits",
        ),
        table("---", *(["---:"] * 7)),
    ]
    flat = audit_results.by_fit(obs, "flat").mean()
    for name, label in LABELS.items():
        v = {
            k: audit_results.by_fit(obs, k, name).mean()
            for k in ("menu_regret", "endpoint_regret", "best_rate", "reward_mse")
        }
        d = audit_results.interval(obs, name, "detached")
        best = audit_results.best_when_different(v["best_rate"], flat)
        lines.append(
            table(
                label,
                f"{v['menu_regret']:.6f}",
                f"{v['endpoint_regret']:.6f}",
                f"{best:.2%}" if best is not None else "n/a",
                f"{np.sqrt(v['reward_mse']):.6f}",
                f"{d['gain']:+.6f}",
                f"[{d['low']:+.6f}, {d['high']:+.6f}]",
                d["wins"],
            )
        )
    block = {
        "scores": scores,
        "failures": failures,
        "labels": LABELS,
        "comparisons": {k: comparisons["measured"][k] for k in ("detached", "physics")},
        "decision": decision,
    }
    lines += [
        "",
        *motion_results.tables(block, p, "measured", "Pass against Detached"),
        "",
        "[Additional visits](data/scoring.json) · [Decision measurements](data/scoring-decisions.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def render(p, folder):
    raw, staged, base, records, before, baseline = (
        json.loads(f.read_text())
        for f in (SOURCE, stages.SOURCE, confirm.SOURCE, AUDIT, stage_results.AUDIT, audit.SOURCES["fresh"])
    )
    confirm.summarize(base, p.original, folder)
    indexed = validate(raw, staged, base, p, folder)
    obs = observations(raw, staged, base, p, records, before, baseline, folder)
    return report(additional.compare(indexed, p, ROLES), obs, p)


if __name__ == "__main__":
    additional.run(__doc__, "scoring", nominated(), stages.FOLDER, ROLES, train, training, report=render)
