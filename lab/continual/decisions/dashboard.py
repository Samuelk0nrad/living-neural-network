"""Show both reward in independent simulations and choices made on identical histories."""

import json

import numpy as np

from ..attention import confirm_results, dashboard, scale
from . import (
    additional,
    audit,
    audit_results,
    balance,
    confirm,
    coverage,
    results,
    scoring,
    selection,
    stage_results,
    stages,
    study,
)


def probe(summary, model, method):
    """The driver identifies which histories are comparable. All values use one timing at a time."""
    cfg = summary[0]
    n = len(cfg["bodies"]) * len(cfg["checks"]) * sum(map(len, cfg["seeds"]))
    observed = {}
    for key in ("menu_regret", "best_rate", "motion_mse", "reward_mse"):
        series = np.array(
            [audit_results.by_fit(summary, key, method, model=model, delay=ms).mean() for ms in audit.DELAYS]
        )
        observed[key] = (np.sqrt(series) if key.endswith("_mse") else series).tolist()

    def control(metric):
        return [float(audit_results.by_fit(summary, metric, model=model, delay=ms).mean()) for ms in audit.DELAYS]

    flat = control("flat")
    return {
        "driver": model,
        "decisions": n,
        "regret": observed["menu_regret"],
        "best": observed["best_rate"],
        "flat": flat,
        "randomRegret": control("random_regret"),
        "zeroRegret": control("zero_regret"),
        "bestIfDifferent": [
            audit_results.best_when_different(x, y) for x, y in zip(observed["best_rate"], flat, strict=True)
        ],
        "motionError": observed["motion_mse"],
        "gapError": observed["reward_mse"],
    }


def development(raw, records):
    values, _, chosen, eligible = selection.summarize(raw)
    summary = audit_results.summarize(records, raw)
    selected_model = study.CASES[chosen][1]
    parameters = {k: scale.dimensions(k.split("-", 1)[1])[2] for k in values if k not in ("adaptive", "fixed8")}
    group = dashboard.development((values, chosen), {k: results.label(k) for k in values}, parameters)
    group["reference"] = "zero-" + selected_model
    group["eligible"] = eligible
    for key in parameters:
        method, model = key.split("-", 1)
        row = group["rows"][key]
        row["probe"] = probe(summary, model, method)
        if model == selected_model:
            row["demo"] = "r8-" + method
    return group


def fresh(raw, records, additional, staged_records, p):
    original = p.original
    baseline = confirm_results.validate(raw, original)
    augmented = stage_results.validate(additional, raw, p)
    before = audit_results.summarize(records, raw, original)
    after = stage_results.observations(additional, raw, p, staged_records, records)
    labels = confirm.summarize(raw, original)["labels"]
    parameters = {row["role"]: row["parameters"] for row in [*raw["training"], *additional["training"]]}
    group = dashboard.confirmed_rows(baseline, original, labels, parameters)
    presets = {**labels, **stages.LABELS}
    staged = dashboard.confirmed_rows(augmented, p, presets, parameters, candidate="physics")
    method, model = study.CASES[p.chosen]
    group.update(reference="zero", eligible=original.eligible)
    staged["reference"] = "restart"
    staged["world"] = probe(after, model, "world")
    for role in p.PRIMARY:
        row = staged["rows"][role]
        if role in stages.PARENTS:
            row["probe"] = probe(after, model, role)
        else:
            observer = {"candidate": method, "control": "original"}.get(role, role)
            row["probe"] = group["rows"][role]["probe"] = probe(before, model, observer)
            if role in original.gpu:
                group["rows"][role]["demo"] = "r8-" + observer
    separate = {
        **staged,
        "candidate": "reuse",
        "reference": "reusestart",
        "rows": {k: staged["rows"][k] for k in (*stages.NEW, "physics")},
    }
    for role in stages.NEW:
        del staged["rows"][role]
    return group, staged, separate


def allocation(raw, records, new, measurements, main, p):
    """Reuse the original observations only after checking that all shared decisions agree."""
    protocol = coverage.Protocol(p.study, p.chosen, p.eligible)
    indexed = coverage.validate(new, raw, protocol)
    obs = additional.observations("coverage", new, raw, protocol, measurements, records)
    parameters = {row["role"]: row["parameters"] for row in [*raw["training"], *new["training"]]}
    group = dashboard.confirmed_rows(indexed, protocol, coverage.LABELS, parameters, candidate="seven")
    group["reference"] = "candidate"
    model = study.CASES[p.chosen][1]
    for role, row in group["rows"].items():
        if role in coverage.ALLOCATION:
            row["probe"] = probe(obs, model, role)
        else:
            row["probe"] = main["rows"][role]["probe"]
    return group


def reward_supervision(raw, records, staged, before, p, study_module, candidate, reference):
    protocol = study_module.Protocol(p.study, p.chosen, p.eligible)
    fits = json.loads(study_module.SOURCE.read_text())
    measurements = json.loads(study_module.AUDIT.read_text())
    indexed = study_module.validate(fits, staged, raw, protocol)
    obs = study_module.observations(fits, staged, raw, protocol, measurements, before, records)
    labels = {**confirm.summarize(raw, p.original)["labels"], **stages.LABELS, **study_module.LABELS}
    parameters = {r["role"]: r["parameters"] for x in (raw, staged, fits) for r in x["training"]}
    group = dashboard.confirmed_rows(indexed, protocol, labels, parameters, candidate=candidate)
    group["reference"] = reference
    group["rows"] = {k: group["rows"][k] for k in study_module.LABELS}
    for role, row in group["rows"].items():
        row["probe"] = probe(obs, protocol.gpu[role][1], "original" if role == "control" else role)
    return group


def groups():
    def read(path):
        return json.loads(path.read_text())

    p = stages.nominated()
    screen = development(read(study.SOURCE), read(audit.SOURCES["development"]))
    raw, records = read(confirm.SOURCE), read(audit.SOURCES["fresh"])
    staged, before = read(stages.SOURCE), read(stage_results.AUDIT)
    main, extra, separate = fresh(raw, records, staged, before, p)
    post = (raw, records, staged, before, p)
    budgets = allocation(raw, records, read(coverage.SOURCE), read(coverage.AUDIT), main, p)
    return {
        "menuConfirm": main,
        "stagesConfirm": extra,
        "reuseConfirm": separate,
        "coverageConfirm": budgets,
        "scoringConfirm": reward_supervision(*post, scoring, "measured", "detached"),
        "balanceConfirm": reward_supervision(*post, balance, "balanced", "physics"),
        "menus": screen,
    }
