"""Small, matched arrays for comparing research controllers without loading trial archives in the browser."""

import json

import numpy as np

from .. import latency_results, transfer_results
from . import (
    checkpoint_choice,
    checkpoints,
    choice,
    compute,
    compute_results,
    confirm_results,
    density,
    density_choice,
    gpu_files,
    gpu_files_choice,
    horizon,
    horizon_results,
    learning,
    learning_choice,
    model_latency_results,
    motion,
    motion_choice,
    physics_choice,
    physics_study,
    scale,
    scale_choice,
    screen,
    transfer_confirm,
    volume,
    volume_choice,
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


def gpu(full):
    """Keep live decision cost separate from pretraining throughput and forecast error."""
    times = scale_choice.costs(full, json.loads(scale.TIMES.read_text()))
    speed = {
        row["case"]: max(layout["us"]["controller"]["p99"] for layout in row["layouts"].values()) / 1000
        for row in json.loads(model_latency_results.SUMMARY.read_text())["runs"]
        if row["study"] == "scale"
    }
    parameters = {k: scale.dimensions(case)[2] for k, (case, _) in scale.COMBINATIONS.items()}
    result = development(scale_choice.summarize(full), scale_choice.NAMES, parameters)
    for k, row in result["rows"].items():
        if k not in scale.COMBINATIONS:
            row["cost"] = {"episodes": 4096, "batch": 32, "updates": 8192, "gpu": None, "p99": None}
            continue
        model, _ = scale.COMBINATIONS[k]
        blocks, _, batch, _ = scale.REGIMES[scale.CASES[model][0]]
        row["cost"] = {
            "episodes": 4096 * blocks,
            "batch": batch,
            "updates": 8192,
            "gpu": float(np.median([r["train_s"] for r in times[model]])),
            "p99": speed[k],
        }
    return result


def gpu_files_group():
    raw = json.loads(gpu_files.SOURCE.read_text())
    rows = gpu_files_choice.summarize(raw)
    ranked = gpu_files_choice.rank(rows)
    scores = {}
    for i, k in (*ranked, *gpu_files.CONTROLS):
        x = rows[i, k]
        trials = np.array(
            [
                [np.mean([t["mean"] for t in r[condition]]) for condition in checkpoints.TIMINGS]
                for r in raw["runs"]
                if (r["init"], r["case"]) == (i, k)
            ]
        ).T
        scores[f"{k}-{i}"] = record(
            gpu_files_choice.label((i, k)), x["bodies"], trials, x["failures"], parameters=x["parameters"]
        )
    selected = gpu_files_choice.nominee(rows)
    return {
        "rows": scores,
        "candidate": None if selected is None else f"{selected[1]}-{selected[0]}",
        "starts": len(gpu_files.SEEDS),
    }


def matched_budget(full):
    scores, _, steps, seconds = compute_results.summarize(
        json.loads(compute.SOURCE.read_text()), full, json.loads(scale.TIMES.read_text())
    )
    widths = {v: scale.dimensions(k)[-1] for k, v in compute_results.KEYS.items()}
    result = development((scores, None), scale_choice.NAMES, widths)
    for k, v in compute_results.KEYS.items():
        result["rows"][v]["cost"] = {
            "episodes": 32768,
            "batch": 256,
            "updates": steps[k],
            "gpu": float(np.median(seconds[k])),
        }
    return result


def confirmation(raw, protocol):
    """Keep the twelve independent fits as the unit of comparison."""
    indexed = confirm_results.validate(raw, protocol)
    training = {row["role"]: row["parameters"] for row in raw["training"]}
    labels = {
        "candidate": confirm_results.model_label(protocol),
        "control": "Matched GPU control",
        "fixed8": "Fixed 8",
        "adaptive": "Adaptive 8/16",
    }
    return confirmed_rows(indexed, protocol, labels, training)


def confirmed_rows(indexed, protocol, labels, training, candidate="candidate"):
    """Reduce validated visits, retaining one trial mean per independently trained model."""
    rows = {}
    for k in protocol.PRIMARY:
        values, failures = latency_results.measurements(indexed, k, protocol=protocol)
        means = np.array([[values[p + b].mean() for b in BODIES] for p in ("", "delayed_")])
        pairs = np.stack([values[metric].mean(1) for metric in ("main", "delayed")])
        counts = np.array([[failures[p + k] for k in checkpoints.FAILURES] for p in ("", "delayed_")])
        goals = [float(values[field].mean()) for field in ("feedback", "reversal", "moving")]
        rows[k] = record(
            labels[k], means, pairs, counts, parameters=training[k] if k in training else training["cpu"], goals=goals
        )
    return {"rows": rows, "starts": len(protocol.INITS) * protocol.LIVES, "candidate": candidate}


def research():
    from ..adaptation import dashboard as adaptation
    from ..decisions import dashboard as decisions
    from ..decisions import example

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
    full = json.loads(scale.SOURCE.read_text())
    groups["gpu"] = gpu(full)
    groups["physics"] = development(
        physics_choice.summarize(json.loads(physics_study.SOURCE.read_text())),
        physics_choice.NAMES,
        physics_choice.PARAMETERS,
    )
    groups["gpuFiles"] = gpu_files_group()
    groups["compute"] = matched_budget(full)
    for k, source, module in (("volume", volume.SOURCE, volume_choice), ("density", density.SOURCE, density_choice)):
        groups[k] = development(module.summarize(json.loads(source.read_text())), module.NAMES, module.PARAMETERS)
    for k, path in learning.SOURCES.items():
        groups[k] = development(
            learning_choice.summarize(json.loads(path.read_text()), k),
            learning_choice.names(k),
            {case: scale.dimensions(model)[2] for case, (_, model) in learning.CASES[k].items()},
        )
    for k in ("scale", "physics", "volume", "width"):
        protocol = transfer_confirm.nominated(k)
        groups[k + "Confirm"] = confirmation(json.loads(protocol.source.read_text()), protocol)
    new = decisions.groups()
    example_data = example.current()
    screen_data = new["menus"]
    example_data["selected"] = screen_data["rows"][screen_data["candidate"]]["demo"]
    return {
        "bodies": {b: transfer_results.NAMES[b] for b in BODIES},
        "groups": {**adaptation.groups(), **new, **groups},
        "example": example_data,
        "rewardExamples": adaptation.examples(),
    }
