"""Display paired choices and visits separately, with comparisons restricted to one cohort."""

import json
from functools import partial

import numpy as np

from .. import screen
from ..attention import dashboard, scale_data
from ..decisions import audit, audit_results, example
from ..decisions.dashboard import probe
from . import (
    deployment,
    evaluate,
    live_files,
    model,
    report,
    saturation,
    study,
    timing,
    validate,
)

# Starting views for the reader. These affect navigation only, never training or qualification.
PANELS = {
    "adaptationConfirm": ("adaptation", "matched"),
    "calibrationConfirm": ("calibration", "stop-both"),
    "sensorConfirm": ("sensors", "fit-cross"),
    "selectionConfirm": ("selection", "fit-select"),
    "replicationConfirm": ("replication", "fit-cross"),
}


def add_decisions(group, p, rows, sample, transfer=None):
    """The driver and starting histories are common to every row in this comparison."""
    group["reference"] = "original"
    for k, row in group["rows"].items():
        moving = [x for init in p.INITS for x in rows[k, init]["moving"]]
        row["goals"].append(float(np.mean([x["score"] - x["cross"] for x in moving])))
        row["transferVisits"] = {
            report.BODIES[b]: [
                float(np.mean([v["mean"] for i in p.INITS for v in rows[k, i][field] if v["body"] == b]))
                for field in ("trials", "delayed")
            ]
            for b in p.BODIES
            if b not in screen.BODIES
        }
        row["probe"] = x = probe(sample, model.BASE, k)
        for label, observations in (("costByBody", sample), ("costByTransfer", transfer)):
            if observations is None:
                continue
            x[label] = {
                report.BODIES[b]: [
                    float(audit_results.by_fit(observations, "menu_regret", k, body=b, delay=ms).mean())
                    for ms in audit.DELAYS
                ]
                for b in observations[0]["bodies"]
            }
        x["driver"] = p.study + "-original"
        x["allCost"] = audit_results.by_fit(sample, "menu_regret", k).tolist()
        x["trueEndpoints"] = [
            float(audit_results.by_fit(sample, "endpoint_regret", k, delay=ms).mean()) for ms in audit.DELAYS
        ]
        for extra, original in evaluate.diagnostic_copies(p).items():
            if k == original:
                label = "bypass" if p.study == "calibration" else "uniform"
                x[label] = [
                    float(audit_results.by_fit(sample, "menu_regret", extra, delay=ms).mean()) for ms in audit.DELAYS
                ]
        if transfer is not None:
            x["transfer"] = [
                float(audit_results.by_fit(transfer, "menu_regret", k, delay=ms).mean()) for ms in audit.DELAYS
            ]
            x["transferCount"] = len(transfer[0]["bodies"]) * p.LIVES * len(p.INITS) * len(audit.CHECKS)


def group(name, first):
    p = evaluate.Protocol(name, "original")
    raw, rows, observations = validate.read(p=p)
    weights = {k: r.parameters for k, r in p.recipes.items()}
    group = dashboard.confirmed_rows(rows, p, report.NAMES, weights, first)
    add_decisions(group, p, rows, observations["decisions"], observations.get("transfer"))
    if name == "selection":
        times = timing.summarize(timing.model_latency.read(timing.SOURCE), raw)
    for k, row in group["rows"].items():
        fits = [r for r in raw["training"] if r["role"] == k]
        if demo := live_files.key_for(name, k):
            row["demo"] = demo
        row["cost"] = {
            "batch": study.BATCH,
            "episodes": scale_data.EPISODES * study.BLOCKS * len(study.SHAPES),
            "updates": fits[0]["updates"],
            "gpu": float(np.median([r["time"]["train_s"] for r in fits])),
            "fits": len(fits),
        }
        if name == "selection":
            row["cost"]["p99"] = max(v["p99"] for v in times[k].values()) / 1000
            row["cost"]["timingSeed"] = timing.INIT
    return group


def deployment_group():
    """Different inference rules use the very same fitted files. Nothing was retrained here."""
    p = deployment.P
    rows, choices = deployment.measurements(json.loads(deployment.SOURCE.read_text()))
    weights = dict.fromkeys(p.PRIMARY, model.CASES["original"].parameters)
    group = dashboard.confirmed_rows(rows, p, deployment.NAMES, weights, "prior")
    main = deployment.subset(choices, screen.BODIES)
    transfer = deployment.subset(choices, tuple(b for b in p.BODIES if b not in screen.BODIES))
    add_decisions(group, p, rows, main, transfer)
    return group


def groups():
    return {**{key: group(*spec) for key, spec in PANELS.items()}, "deploymentCheck": deployment_group()}


def explain(agent, predictions, adjustment):
    """Show how the same history corrects all actions, with no simulator measurements."""
    net = agent.model
    factors, _ = saturation.windows(net, agent.memory, agent.past)
    prior = net._features(predictions, adjustment[2])[0]
    return {"prior": prior.tolist(), "long": net.last_mix, "factors": factors}


EXAMPLES = {
    "adaptation": ("adaptationConfirm", "matched", ("rover", "tracker")),
    "replication": ("replicationConfirm", "fit-cross", ("arm", "tanks")),
}


def moments(name, driver):
    """Use one study's first scheduled starts and all 21-command instants, without mixing weights."""
    panel, selected, bodies = EXAMPLES[name]
    p = evaluate.Protocol(name, "original")
    init = p.INITS[0]
    seed = p.seeds(init)[0]
    keys = live_files.specs(name)
    models = {k: live_files.load(k) for k in keys}
    owner = live_files.key_for(name, "original")
    if driver["sha256"] != keys[owner]["sha256"] or driver["init"] != init:
        raise ValueError("Wrong driver for the inspector")
    inspector = partial(example.inspect, specs=keys, explain=explain)
    steps = tuple(t + 1 for t in audit.CHECKS if t % 2)
    result = {}
    for body in bodies:
        records = example.paired(
            models, driver, seed, owner, init, model.BASE, body=body, steps=steps, inspector=inspector
        )
        for row in records:
            result[f"{body}-{row['step']}"] = {
                **row,
                "selected": live_files.key_for(name, selected),
                "group": panel,
                "roles": {k: v["case"] for k, v in keys.items()},
            }
    return result


def examples():
    result = {}
    for name in EXAMPLES:
        p = evaluate.Protocol(name, "original")
        runs = json.loads(p.source.read_text())["runs"]
        (driver,) = [r for r in runs if r["case"] == "original" and r["init"] == p.INITS[0]]
        result.update(moments(name, driver))
    return result
