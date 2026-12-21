"""Bound the contribution of situations with unusually large action differences."""

import json

import numpy as np

from .. import motion_results
from .. import selection as development
from ..attention.scale_choice import table
from . import (
    additional,
    audit,
    audit_results,
    confirm,
    data,
    post,
    selection,
    stage_results,
    stages,
    study,
)

observations = post.observations
SOURCE = study.FOLDER / "data/balance.json"
AUDIT = SOURCE.with_name("balance-decisions.json")
ROLES = ("balanced",)
LABELS = {
    "balanced": "Balanced",
    "physics": "Physics first",
    "restart": "Joint with restart",
    "control": "Original training",
}


class Protocol(post.Protocol):
    phase, roles = "balance", ROLES
    observers = ("original", "candidate", "physics", "restart", "balanced")

    def __post_init__(self):
        super().__post_init__()
        if study.CASES[self.chosen][0] != "pairs":
            raise ValueError("Spread weighting requires All pairs")


def nominated():
    return Protocol("menus", *selection.nominated())


def calibrate(examples, plan):
    """Match total loss at predicted ties over the exact post-training draws, including repeats."""
    order, _, menus = plan
    spread = np.concatenate(
        [
            group[-1][..., -1].mean(axis=2).std(axis=1)[menus[np.asarray(order) == layout]].ravel()
            for layout, group in enumerate(examples)
        ]
    )
    if not spread.size or spread.size != menus.size or not np.isfinite(spread).all():
        raise ValueError("Missing or non-finite action scores")
    floor = float(np.median(spread))
    if floor <= 0:
        raise ValueError("The training median must be positive")
    variance = spread**2
    scale = variance.sum() / (variance / np.maximum(floor, spread)).sum()
    return [floor, float(scale)]


def train(p, folder, resume):
    post.train(p, folder, resume, lambda _, x, plan: {"weighting": calibrate(x, plan)})


def training(p, folder):
    return stages.training(p, folder, ROLES)


def training_audit():
    """Reproduce the motivation for the intervention on development examples alone."""
    original = json.loads(study.SOURCE.read_text())["training"]
    draws = []
    for i in development.INITS:
        examples, digest = data.prepare(i)
        if {row["data"] for row in original if row["init"] == i} != {digest}:
            raise ValueError("Different development examples")
        y = np.concatenate([group[-1][..., -1].mean(axis=2) for group in examples])
        draws.append((y.var(axis=1), y.max(axis=1) - y.mean(axis=1)))
        del examples
    variance, missed = np.concatenate(draws, axis=1)
    top = np.argsort(variance)[-int(0.1 * len(variance)) :]
    if len(variance) != 73728:
        raise ValueError("Incomplete development examples")
    np.testing.assert_allclose(
        [x[top].sum() / x.sum() for x in (variance, missed)], [0.5554966576122914, 0.30492146070539844], rtol=1e-10
    )


def validate(raw, staged, base, p, folder=None):
    indexed = post.validate(raw, staged, base, p, training, folder)
    for fit in raw["training"]:
        weights = fit.get("weighting")
        if (
            "reward_input" in fit
            or not isinstance(weights, list)
            or len(weights) != 2
            or not all(type(v) in (float, int) and np.isfinite(v) and v > 0 for v in weights)
            or weights[1] < weights[0]
        ):
            raise ValueError("Invalid training spread or scaling")
        if folder is not None:
            i = fit["init"]
            examples, digest = data.prepare(i)
            if digest != fit["data"] or calibrate(examples, stages.split(data.schedule(i))[1]) != weights:
                raise ValueError("Different training scores or scaling")
            del examples
    return indexed


def report(summary, obs, p):
    scores, failures, comparisons, checks = summary
    decision = checks["balanced"]["physics"]
    lines = [
        "# Does reducing the influence of large reward differences help?",
        "",
        "**Balanced passed against Physics first.**"
        if decision["promote"]
        else "**Balanced did not pass against Physics first.**",
        "This [exploratory test](balance-protocol.md) reuses the same twelve",
        "[physics checkpoints](stages.md), optimizer, examples and test starts.",
        "Only the weight of the All pairs loss in goal training changes.",
        "Sets with a large spread in reward have less influence. The median",
        "spread in the training data limits the weight of nearly tied sets.",
        "The original reward scale is preserved for evaluation.",
        "",
        "## The same 10,752 decisions",
        "",
        "Cost is the reward missed relative to the best command on the",
        "[original histories](fresh-decisions.md). True readings replace",
        "forecast movement with measured sensor endpoints at evaluation.",
        "The last columns compare forecast cost against Physics first.",
        "Lower fits counts reductions out of twelve training pairs.",
        "The interval resamples those pairs 20,000 times.",
        "",
        table(
            "Training",
            "Forecast cost",
            "True readings cost",
            "Best when different",
            "Gap RMSE",
            "Movement RMSE",
            "Change",
            "95% interval",
            "Lower fits",
        ),
        table("---", *(["---:"] * 8)),
    ]
    flat = audit_results.by_fit(obs, "flat").mean()
    for key, label in LABELS.items():
        name = "original" if key == "control" else key
        v = {
            k: audit_results.by_fit(obs, k, name).mean()
            for k in ("menu_regret", "endpoint_regret", "best_rate", "reward_mse", "motion_mse")
        }
        best = audit_results.best_when_different(v["best_rate"], flat)
        d = audit_results.interval(obs, name, "physics")
        lines.append(
            table(
                label,
                f"{v['menu_regret']:.6f}",
                f"{v['endpoint_regret']:.6f}",
                f"{best:.2%}" if best is not None else "n/a",
                f"{np.sqrt(v['reward_mse']):.6f}",
                f"{np.sqrt(v['motion_mse']):.6f}",
                f"{d['gain']:+.6f}",
                f"[{d['low']:+.6f}, {d['high']:+.6f}]",
                d["wins"],
            )
        )
    block = {
        "scores": scores,
        "failures": failures,
        "labels": LABELS,
        "comparisons": {k: comparisons["balanced"][k] for k in LABELS if k != "balanced"},
        "decision": decision,
    }
    lines += [
        "",
        *motion_results.tables(block, p, "balanced", "Pass against Physics first"),
        "",
        "[Visits and training scales](data/balance.json) · [Decision measurements](data/balance-decisions.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def render(p, folder):
    raw, staged, base, records, before, baseline = (
        json.loads(f.read_text())
        for f in (SOURCE, stages.SOURCE, confirm.SOURCE, AUDIT, stage_results.AUDIT, audit.SOURCES["fresh"])
    )
    if folder is not None:
        training_audit()
    confirm.summarize(base, p.original, folder)
    indexed = validate(raw, staged, base, p, folder)
    obs = observations(raw, staged, base, p, records, before, baseline, folder)
    return report(additional.compare(indexed, p, ROLES), obs, p)


if __name__ == "__main__":
    additional.run(__doc__, "balance", nominated(), stages.FOLDER, ROLES, train, training, report=render)
