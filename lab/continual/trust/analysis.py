"""Recompute all quantitative Round 10 claims from the portable study archives."""

import argparse
import json

import numpy as np

from ..adaptation import results
from . import (
    archive,
    choices,
    chronology,
    distribution,
    reliability,
    replication,
    spec,
    stress,
    twins,
    visits,
)

LABELS = {
    "original": "Original",
    "prior": "Prior only",
    "fit-cross": "Fit cross",
    "fixed": "Fixed blend",
    "recent": "Recent error",
    "extended": "Extended fixed blend",
    "switch-value": "Switch by value",
    "switch-win": "Switch by wins",
    "switch-nohistory": "Switch without history",
    "sequence-value": "Sequence by value",
    "sequence-pool": "Unordered sequence by value",
    "sequence-error": "Sequence by error",
    "sequence-margin": "Sequence by margin",
    "sequence-margin-pool": "Unordered sequence by margin",
    "relative-shared": "Shared reward differences",
    "relative-action": "Per-command reward differences",
    "relative-regret": "Relative ranking",
    "relative-regret-shared": "Shared ranking",
    "relative-residual": "Ranking with a residual",
    "relative-direction": "Ranking with a directional correction",
    "switch-replan2": "Switch with 160 ms replanning",
    "switch-replan10": "Switch with 800 ms replanning",
}
SCORE_FIELDS = ("main", "delayed", "both", "reversal", "ring", "feedback", "moving", "late", "tanks_after")


def contrast(driving, case, ref, metric, p, draws):
    """Compare two candidate effects on the same fit, via their differences from Original."""
    a, b = [driving["contrasts"][k, "original"][metric]["by_init"] for k in (case, ref)]
    return results.estimate(np.array([a[str(i)] - b[str(i)] for i in p.INITS]), draws)


def replication_checks(short, drive):
    # All three tests use negative differences for improvement.
    p, draws = replication.P, replication.DRAWS
    reversal = drive["contrasts"]["rank", "original"]["reversal"]
    against = contrast(drive, "menu", "rank", "reversal", p, draws)
    tests = {
        "choices": short["main"]["rank"]["contrasts"]["original"],
        "reversal": results.estimate(-np.array([reversal["by_init"][str(i)] for i in p.INITS]), draws),
        "reversal_history": against,
    }
    holm = results.holm({k: r["p"] for k, r in tests.items()})
    return {k: {**v, "holm": holm[k], "pass": results.reliable(v) and holm[k] < 0.05} for k, v in tests.items()}


def cable_summary(runs, p=archive.PRIMARY):
    """Equal weight per source fit. No independent-row assumption for related visits."""
    result = {}
    draws = results.resample(p.INITS, p.allocation[2])
    groups = [
        ("all", None),
        *(("by_kind", kind) for kind in stress.NAMES),
        *(("by_layout", str(j)) for j in range(2)),
        *(("by_delay", str(t)) for t in stress.DELAYS),
    ]
    for group, key in groups:
        rows = {}
        for case in p.PRIMARY:
            parts = [runs[case, i]["summary"][group] for i in p.INITS]
            values = [r[key] for r in parts] if key is not None else parts
            counts = ("n", "early_n", "informative", "signal_n", "visible1")
            metrics = {k: sum(r[k] for r in values) for k in counts}
            for k in values[0]:
                if k not in counts:
                    nums = [r[k] for r in values if r[k] is not None]
                    metrics[k] = float(np.mean(nums)) if len(nums) == len(values) else None
            metrics["post_fits"] = [r["post"] for r in values]
            metrics["effect_fits"] = [r["post"] - r["post_clean"] for r in values]
            if case != "original":
                d = np.array(metrics["post_fits"]) - np.array(rows["original"]["post_fits"])
                metrics["comparison"] = results.estimate(d, draws)
                effect = np.array(metrics["effect_fits"]) - np.array(rows["original"]["effect_fits"])
                metrics["effect"] = results.estimate(effect, draws)
            rows[case] = metrics
        if key is None:
            result["all"] = rows
        else:
            result.setdefault(group, {})[key] = rows
    result["coverage"] = {
        k: sum(runs["original", i]["coverage"][k] for i in p.INITS)
        for k in ("visits", "controls", "proposals", "decisions", "twins")
    }
    result["checks"] = {
        k: sum(r["coverage"][k] for r in runs.values()) for k in ("twin_checks", "clean_checks", "uninformative_twins")
    }
    return result


def compare(p, tag=""):
    tapes, weights, training, keys = archive.inputs(tag)
    raw = archive.read_json(archive.paths(tag)["visits"])
    rows = archive.check_visits(raw, p, keys)
    draws = replication.DRAWS if tag else choices.DRAWS
    drive = results.driving(rows, draws, p)
    if tag:
        short = replication.evaluate(tapes, weights)
        extra = {"tests": replication_checks(short, drive)}
        pairs = replication.PAIRS
    else:
        short = choices.summarize(tapes, weights)
        dist = distribution.summarize(training["streams"], tapes)
        for name in ("main", "transfer"):
            for key, case in (("cost_prior", "prior"), ("cost_live", "original")):
                if not np.isclose(dist[name]["total"][key], short[name][case]["mean"], rtol=0, atol=1e-12):
                    raise ValueError("Mismatched opportunity and cost totals")
        order = chronology.compare(tapes, weights)
        for group, items in order.items():
            for case, row in items.items():
                if abs(row["mean"] - short[group][case]["mean"]) > 1e-12:
                    raise ValueError("Changed decisions before the order test")
        extra = {"distribution": dist, "chronology": order}
        pairs = choices.PAIRS
    cable = archive.check_stress(archive.read_json(archive.DATA / f"{tag}stress.json.gz"), keys, p)
    extra["cable"] = cable_summary(cable, p)
    twin_doc = twins.read()
    for r in twin_doc["runs"]:
        if r["init"] in p.INITS:
            for case, fingerprint in r["weights"].items():
                if keys["original" if case == "prior" else case, r["init"]] != fingerprint:
                    raise ValueError("A paired surprise used a different trained model")
    extra["twins"] = twins.summarize(twin_doc)["repeat" if tag else "first"]
    controls = {
        k: {ref: {m: contrast(drive, k, ref, m, p, draws) for m in SCORE_FIELDS} for ref in refs}
        for k, refs in pairs.items()
    }
    for field in ("checks", "contrasts"):
        drive[field] = {case: v for (case, ref), v in drive[field].items() if ref == "original"}
    return dict(decisions=short, driving=drive, controls=controls, **extra)


def followups():
    """Keep the repeat, controlled records and installed files distinct from the 22-way test."""
    from . import installed, recovery

    repeat = results_for("repeat-")
    methods = {}
    for key in replication.CASES:
        choices_row = repeat["decisions"]["main"][key]
        drives = repeat["driving"]["scores"][key]
        methods[key] = {
            "missed": choices_row["mean"],
            "shuffle": choices_row["shuffle"],
            "wins": choices_row["contrasts"].get("original", {}).get("lower", 0),
            "drivingWins": {
                metric: repeat["driving"]["contrasts"][key][metric]["positive"]
                for metric in ("main", "delayed", "reversal")
                if key != "original"
            },
            **{metric: drives[metric] for metric in ("main", "delayed", "reversal")},
        }
    intervention = archive.arrays(reliability.FILE)
    costs = reliability.validate(intervention)
    responses = reliability.response(intervention["index"], "rank")
    visits_data = archive.arrays(recovery.FILE)
    recovery.validate(visits_data)
    measured = recovery.blocks(visits_data)
    groups = ("All", *recovery.CHANNELS, "20 ms", "60 ms")
    raw = archive.read_json(installed.ARCHIVE)
    installed.validate(raw)
    presets = {}
    for name in installed.CASES:
        values = installed.samples([r for r in raw["runs"] if r["case"] == name], name)
        presets[name] = {
            k: float(values[k].mean()) for k in ("main", "delayed", "transfer", "delayed_transfer", "reversal")
        }
    return {
        "repeat": {"fits": len(replication.P.INITS), "methods": methods},
        "installed": {"starts": len(installed.SEEDS), "presets": presets},
        "reliability": {
            "paths": int(np.prod(costs.shape[:3])),
            "reports": list(reliability.REPORTS),
            "responses": [{k: row[k] for k in ("n", "clean", "noisy")} for row in responses],
        },
        "recovery": {
            "paths": int(np.prod(visits_data["score"].shape[:3])),
            "steps": recovery.STEPS,
            "rewards": {
                group: {
                    case: float(measured[group][:, recovery.CASES.index(case)].mean()) for case in reliability.CASES
                }
                for group in groups
            },
        },
    }


def dashboard(data):
    short, full = data["decisions"], data["driving"]
    methods = {}
    for case in choices.ALL:
        main, score = short["main"][case], full["scores"][case]
        change = full["contrasts"].get(case, {})
        methods[case] = {
            "label": LABELS[case],
            "primary": case in visits.NOMINATED,
            "main": main["mean"],
            "shuffle": main["shuffle"],
            "transfer": short["transfer"][case]["mean"],
            "wins": main["contrasts"].get("original", {}).get("lower", 0),
            "pass": main.get("pass"),
            "reward": score["main"],
            "delayed": score["delayed"],
            "reversal": score["reversal"],
            "ordinaryWins": change.get("main", {}).get("positive", 0),
            "delayedWins": change.get("delayed", {}).get("positive", 0),
            "failures": {k: full["failures"][case][k] for k in ("raw_drone", "cartpole", "quad")},
            "checks": full["checks"].get(
                case, {"main": False, "delayed": False, "losses": [], "increased": [], "promote": False}
            ),
            "cable": data["cable"]["all"][case]["post"],
        }
    notes = ["round-10/" + file.name for file in sorted(spec.FOLDER.glob("*.md"))]
    notes.append("external/when-to-trust-feedback.md")
    return {
        "fits": len(spec.FITS),
        "starts": len(spec.FITS) * choices.SHAPE[2],
        "decisions": data["distribution"]["main"]["total"]["n"],
        "transfer": data["distribution"]["transfer"]["total"]["n"],
        "methods": methods,
        **followups(),
        "pairs": {
            "reports": list(twins.REPORTS),
            "count": len(spec.FITS) * 2 * len(twins.DELAYS) * 2 * twins.PER_CELL,
            "methods": {
                case: {key: values[key][:-1] for key in ("D", "different", "history_gain")}
                for case, values in data["twins"].items()
            },
        },
        "notes": notes,
    }


def verify(reference, value):
    """Allow last-bit BLAS or reduction differences across machines, never a changed count."""
    if isinstance(reference, dict) and isinstance(value, dict) and set(reference) == set(value):
        for k in reference:
            verify(reference[k], value[k])
    elif isinstance(reference, (list, tuple)) and isinstance(value, (list, tuple)) and len(reference) == len(value):
        for a, b in zip(reference, value, strict=True):
            verify(a, b)
    elif isinstance(reference, float) and isinstance(value, float):
        if not (abs(reference - value) < 1e-12):
            raise ValueError(f"Different aggregate {reference!r} and {value!r}")
    elif reference != value:
        raise ValueError("Different method, evidence, count or decision")


def results_for(tag=""):
    return archive.read_json(archive.DATA / f"{tag}results.json.gz")


def publish(tag, check):
    target = archive.DATA / f"{tag}results.json.gz"
    data = compare(replication.P if tag else archive.PRIMARY, tag)
    if check:
        verify(results_for(tag), data)
    else:
        archive.save_json(target, data)
    for case, values in data["driving"]["scores"].items():
        print(
            f"{case:26s} {data['decisions']['main'][case]['mean']:.6f} {values['main']:+.6f}"
            f" {values['delayed']:+.6f} {values['reversal']:+.6f}",
            data["driving"]["checks"].get(case, {}).get("promote"),
        )


def publish_dashboard(check=False):
    ui = dashboard(results_for())
    file = archive.DATA / "dashboard.json"
    if check:
        verify(json.loads(file.read_text()), ui)
    else:
        file.write_text(json.dumps(ui, allow_nan=False, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--group", choices=("first", "repeat", "both"), default="both")
    args = parser.parse_args()
    if args.group != "repeat":
        publish("", args.check)
    if args.group != "first":
        publish("repeat-", args.check)
    if args.group == "both":
        publish_dashboard(args.check)
