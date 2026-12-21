"""Audit parent weights, goal exposure, closed-loop control and transfer of movement prediction."""

import argparse
import json
import re
import shutil
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from .. import control_results, file_trials, motion_results
from .. import latency_results as paired
from ..attention import confirm_results, motion, scale, scale_choice
from ..attention.scale_choice import table
from . import audit, audit_results, confirm, data, stages, study

AUDIT = stages.SOURCE.with_name("stages-decisions.json")
DISPLAY = ("restart", "candidate", "cold", "physicszero", "zero", "control", "adaptive", "fixed8")


@cache
def schedules(init):
    return tuple(stages.fingerprint(plan) for plan in stages.split(data.schedule(init)))


def validate(raw, original, protocol, folder=None):
    """Match the exact starting weights, data and half of a joint schedule assigned to each file."""
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(protocol.settings())).items()):
        raise ValueError("Unexpected staged experiment")
    if folder is not None and stages.training(protocol, folder) != raw["training"]:
        raise ValueError("Different staged training files")
    method, model = study.CASES[protocol.chosen]
    examples = {r["init"]: r["data"] for r in original["training"] if r["role"] == "candidate"}
    used = {r["sha256"] for r in original["training"]}
    hashes = {}
    scale_choice.costs(raw, [row["time"] for row in raw["training"]])
    for (role, i), row in zip(product(stages.ROLES, protocol.INITS), raw["training"], strict=True):
        scale.verify_row(row, i, model, updates=stages.HALF)
        parent = stages.PARENTS.get(role)
        metadata = stages.metadata(
            role, method, schedules(i)[int(role not in stages.FIRST)], hashes[parent, i] if parent else None
        )
        if (
            row["role"] != role
            or row["data"] != examples[i]
            or row["sha256"] in used
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or any(k not in row or row[k] != v for k, v in metadata.items())
        ):
            raise ValueError("Mismatched phase, objective, schedule, data or parent weights")
        used.add(row["sha256"])
        hashes[role, i] = row["sha256"]
    for (case, i), row in zip(product(stages.PARENTS, protocol.INITS), raw["runs"], strict=True):
        if (row["case"], row["init"], tuple(row["recipe"]), row["sha256"]) != (
            case,
            i,
            protocol.CASES[case],
            hashes[case, i],
        ):
            raise ValueError("Assessment does not match the post-training weights")
        if folder is not None:
            confirm_results._verify_visits(protocol, folder, case, i, row)
    return paired.indexed({**raw, "runs": [*original["runs"], *raw["runs"]]}, protocol=protocol)


def summarize(raw, original, protocol, folder=None):
    fresh = confirm.summarize(original, protocol.original, folder)
    rows = validate(raw, original, protocol, folder)
    scores, failures, comparisons = paired.compare(
        rows, protocol, "physics", protocol.settings()["resampling"], extra_metrics=control_results.after_swap
    )
    checks = {
        ref: paired.adoption(
            {"original": comparisons[ref]},
            {"original": failures[ref], "physics": failures["physics"]},
            "physics",
            ("tanks", "tanks_after", "wheel"),
        )
        for ref in DISPLAY
    }
    labels = {**fresh["labels"], **stages.LABELS}
    return {
        "labels": {k: labels[k] for k in ("physics", *DISPLAY, "neutral")},
        "fits": len(protocol.INITS),
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "checks": checks,
        "decision": checks["restart"],
        "names": motion_results.NAMES,
    }


def observations(raw, original, protocol, records, baseline, folder=None):
    """Verify that the extra observers saw the same situations and the two common models agree exactly."""
    summarize(raw, original, protocol)
    previous = audit_results.summarize(baseline, original, protocol.original)
    cfg = audit.settings("stages", protocol)
    if any(records.get(k) != v for k, v in json.loads(json.dumps(cfg)).items()):
        raise ValueError("Unexpected staged decision records")
    method, model = study.CASES[protocol.chosen]
    files = {(r["role"] + "-" + model, r["init"]): r["sha256"] for r in raw["training"]}
    drivers = {}
    for run in original["runs"]:
        case, i = run["case"], run["init"]
        if case == "control":
            drivers[model, i] = run
            case = "original"
        files[case + "-" + model, i] = run["sha256"]
    if folder is not None:
        for record in records["runs"]:
            path = folder / "audit-stages" / f"{model}-{record['init']}-{record['body']}.json"
            if json.loads(path.read_text()) != record:
                raise ValueError("Different measurements in the staged audit cache")
    summary = audit_results.measurements(records, cfg, files, drivers)
    for k in audit.COMMON:
        np.testing.assert_array_equal(previous[1][k], summary[1][k], err_msg="Different test situations")
    for old, new in (("original", "original"), (method, "candidate")):
        for k in audit.SCORES:
            a = previous[1][k][..., previous[0]["observers"].index(old)]
            b = summary[1][k][..., cfg["observers"].index(new)]
            np.testing.assert_array_equal(a, b, err_msg="The shared observers made different decisions")
    return summary


def examples(raw, protocol, folder=None, *, copy=False):
    """Keep the first designated pair as a loadable example without selecting a training seed."""
    if copy and folder is None:
        raise ValueError("Copying needs the original files")
    init = protocol.INITS[0]
    model = protocol.gpu["candidate"][1]
    by_role = {r["role"]: r["sha256"] for r in raw["training"] if r["init"] == init}
    for role in ("world", "physics"):
        path = study.FOLDER / "stages" / f"{role}-{model}-{init}.npz"
        if copy:
            source = motion.checkpoint(folder / role, model, init)
            if file_trials.fingerprint(source) != by_role[role]:
                raise ValueError("Wrong source file")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".npz.part")
            shutil.copyfile(source, part)
            part.replace(path)
        if file_trials.fingerprint(path) != by_role[role]:
            raise ValueError("Different stage example")
        net = scale.load(path, model, "adaptive")
        if role == "world":
            stages.physics_check(net, init, model)


def report(summary, protocol):
    method, model = study.CASES[protocol.chosen]
    lines = [
        "# Learn physics first or learn everything together?",
        "",
        "**Physics first passed the comparison with Restart.**"
        if summary["decision"]["promote"]
        else "**Physics first did not pass the comparison with Restart.**",
        "This is the [separately specified test](stages-protocol.md) using",
        f"the same {model.replace('-', ' ')} network and {study.NAMES[method]} training",
        "as the [fresh study](fresh.md). No model was selected on these starts.",
        "",
        "Physics first and Restart both take 8,192 updates. In both, we",
        "save the first 4,096 updates, reload the learned parameters and",
        "start a new optimizer. Only Physics first withholds absolute",
        "positions and rewards during the first half. All parameters can",
        "learn in the second half. Each phase predicts 80 and 160 ms ahead.",
        "",
        "Joint uses the full loss throughout with no restart. Cold gets only",
        "the second half from scratch. Physics then zero reloads the same",
        "motion checkpoint but compares the alternatives against zero drive.",
        "All four follow the same order of batches in the second half.",
        "",
        "## Gains from physics first",
        "",
        "Each row subtracts one reference from Physics first. Fits ahead",
        "counts training seeds out of twelve. Failure changes are ordinary",
        "planar crashes, cart falls and quad crashes. A positive count is worse.",
        "The first row is the primary comparison. Other rows are descriptive.",
        "",
        table("Reference", "Ordinary", "Fits ahead", "40 ms", "Fits ahead", "Extra failures", "Pass"),
        table("---", "---:", "---:", "---:", "---:", "---", "---"),
    ]
    for ref, check in summary["checks"].items():
        a, b = (summary["comparisons"][ref][k] for k in ("main", "delayed"))
        extras = [
            summary["failures"]["physics"][k] - summary["failures"][ref][k] for k in ("raw_drone", "cartpole", "quad")
        ]
        lines.append(
            table(
                summary["labels"][ref],
                f"{a['gain']:+.5f}",
                a["positive"],
                f"{b['gain']:+.5f}",
                b["positive"],
                scale_choice.counts(extras),
                "Yes" if check["promote"] else "No",
            )
        )
    lines += [
        "",
        "The decision below concerns the comparison with Restart only.",
        "The experiment does not authorize replacing any deployed model.",
        "",
        *motion_results.tables(summary, protocol, "physics", "Pass against Restart"),
        "",
        "[Movement and decision checks](stages-decisions.md) · [Additional runs](data/stages.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def decision_report(summary):
    cfg, _ = summary
    labels = {"original": "Original training", **stages.LABELS}
    total = int(
        np.prod([len(cfg[k]) for k in ("models", "inits", "bodies", "delays", "checks")]) * len(cfg["seeds"][0])
    )
    lines = [
        "# Does post-training preserve movement prediction?",
        "",
        f"**{total:,} shared decisions per observer.** The original model drove",
        "the same visits as in the [fresh decision study](fresh-decisions.md).",
        "Both shared controllers reproduced their measurements exactly.",
        "All networks saw the same actions and real history at each probe.",
        "",
        "Movement and reward errors measure differences relative to zero",
        "drive. Errors are root mean squared. Regret is the reward lost",
        "by the chosen command against the best in the set over 160 ms.",
        "Lower values are better. The model before goal training only learned",
        "movement. Its initial reward weights have seen no goal labels.",
        "",
        table("Observer", "Movement error", "Reward gap error", "Regret", "Best", "No failure regret"),
        table("---", *(["---:"] * 5)),
    ]
    for key in cfg["observers"]:
        values = {k: audit_results.by_fit(summary, k, key).mean() for k in audit.SCORES}
        lines.append(
            table(
                labels[key],
                f"{np.sqrt(values['motion_mse']):.6f}",
                f"{np.sqrt(values['reward_mse']):.6f}",
                f"{values['menu_regret']:.6f}",
                f"{values['best_rate']:.2%}",
                f"{values['no_failure_regret']:.6f}",
            )
        )
    lines += [
        "",
        "## Change after physics first",
        "",
        "Each row subtracts the indicated checkpoint from Physics first after",
        "both stages. Negative is better. Intervals use 20,000 paired resamples",
        "of the twelve training seeds, without adjusting for multiple tests.",
        "No failure regret excludes sets with any crash or fall.",
        "",
        table("Reference", "Movement error", "Lower fits", "Regret", "95% interval", "Lower fits"),
        table("---", "---:", "---:", "---:", "---:", "---:"),
    ]
    for key in ("world", "restart", "candidate", "cold", "physicszero", "original"):
        diff = audit_results.interval(summary, "physics", key)
        a, b = (audit_results.by_fit(summary, "motion_mse", k) for k in ("physics", key))
        lines.append(
            table(
                labels[key],
                f"{np.sqrt(a.mean()) - np.sqrt(b.mean()):+.6f}",
                int(sum(a < b)),
                f"{diff['gain']:+.6f}",
                f"[{diff['low']:+.6f}, {diff['high']:+.6f}]",
                diff["wins"],
            )
        )
    lines += [
        "",
        "[Whole visits](stages.md) · [Measurements](data/stages-decisions.json) · [Design](stages-protocol.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Local fresh directory including additional phases")
    parser.add_argument("--install", action="store_true", help="Copy the first two stage examples from --verify")
    args = parser.parse_args()
    if args.install and (args.check or not args.verify):
        parser.error("--install requires --verify and cannot be used with --check")
    p = stages.nominated()
    raw, original, records, baseline = (
        json.loads(f.read_text()) for f in (stages.SOURCE, confirm.SOURCE, AUDIT, audit.SOURCES["fresh"])
    )
    summary = summarize(raw, original, p, args.verify)
    obs = observations(raw, original, p, records, baseline, args.verify)
    examples(raw, p, args.verify, copy=args.install)
    for name, content in (("stages", report(summary, p)), ("stages-decisions", decision_report(obs))):
        path = study.FOLDER / (name + ".md")
        if args.check:
            if path.read_text() != content:
                raise SystemExit("Regenerate " + path.name)
        else:
            path.write_text(content)
        print(content.splitlines()[2])
