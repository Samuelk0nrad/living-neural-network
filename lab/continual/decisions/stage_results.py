"""Audit parent weights, goal exposure, closed-loop control and transfer of movement prediction."""

import argparse
import json
import re
import shutil
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from .. import control_results, file_trials, motion_results, screen
from .. import latency_results as paired
from ..attention import confirm_results, motion, scale, scale_choice
from ..attention.scale_choice import table
from . import additional, audit, audit_results, confirm, data, stages, study

AUDIT = stages.SOURCE.with_name("stages-decisions.json")
DISPLAY = ("restart", "candidate", "cold", "physicszero", "zero", "control", "adaptive", "fixed8")
REUSE = ("reusestart", "reusejoint", "physics")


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
    joint = {r["init"]: r for r in original["training"] if r["role"] == "candidate"}
    seen = {r["data"] for r in original["training"] if "data" in r}
    pools = {}
    used = {r["sha256"] for r in original["training"]}
    hashes = {}
    scale_choice.costs(raw, [row["time"] for row in raw["training"]])
    for (role, i), row in zip(product(stages.ROLES, protocol.INITS), raw["training"], strict=True):
        scale.verify_row(row, i, model, updates=stages.HALF)
        parent = stages.PARENTS.get(role)
        seed, expected = i, joint[i]["data"]
        if role in stages.NEW:
            seed = stages.new_seed(i)
            if seed not in pools:
                digest = row["data"]
                if digest in seen or not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ValueError("Reuse needs a new, distinct trajectory pool for each fit")
                if folder is not None and data.prepare(seed)[1] != digest:
                    raise ValueError("Different regenerated post-training examples")
                pools[seed] = digest
                seen.add(digest)
            expected = pools[seed]
        metadata = stages.metadata(
            role, method, schedules(seed)[int(role not in stages.FIRST)], hashes[parent, i] if parent else None
        )
        metadata["data_seed"] = seed
        if (
            row["role"] != role
            or "reward_input" in row
            or "weighting" in row
            or row["data"] != expected
            or row["sha256"] in used
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or any(k not in row or row[k] != v for k, v in metadata.items())
        ):
            raise ValueError("Mismatched phase, objective, schedule, data or parent weights")
        if role == "jointfirst":
            # Each logged block in this half-run covers 512 updates, versus 1024
            # in Joint. Check the shared training trajectory before resetting Adam.
            averaged = np.asarray(row["losses"]).reshape(4, 2).mean(axis=1)
            if not np.allclose(averaged, joint[i]["losses"][:4], rtol=1e-12, atol=1e-14):
                raise ValueError("Restart does not reproduce the first half of Joint")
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


def summarize(raw, original, protocol, folder=None, *, separate=False):
    fresh = confirm.summarize(original, protocol.original, folder)
    rows = validate(raw, original, protocol, folder)
    candidate, refs = ("reuse", REUSE) if separate else ("physics", DISPLAY)
    scores, failures, comparisons = paired.compare(
        rows, protocol, candidate, protocol.settings()["resampling"], extra_metrics=control_results.after_swap
    )
    checks = {
        ref: paired.adoption(
            {"original": comparisons[ref]},
            {"original": failures[ref], candidate: failures[candidate]},
            candidate,
            ("tanks", "tanks_after", "wheel"),
        )
        for ref in refs
    }
    labels = {**fresh["labels"], **stages.LABELS}
    # Sum the durations within a seed before summarizing a complete schedule.
    seconds = {(r["role"], r["init"]): r["time"]["train_s"] for r in raw["training"]}
    medians = {
        k: float(np.median([seconds[k, i] + (seconds[parent, i] if parent else 0) for i in protocol.INITS]))
        for k, parent in stages.PARENTS.items()
    }
    return {
        "labels": {k: labels[k] for k in (candidate, *refs, "neutral")},
        "fits": len(protocol.INITS),
        "train_seconds": medians,
        "scores": scores,
        "failures": failures,
        "comparisons": {k: comparisons[k] for k in (*refs, "neutral")},
        "checks": checks,
        "decision": checks[refs[0]],
        "names": motion_results.NAMES,
    }


def observations(raw, original, protocol, records, baseline, folder=None):
    validate(raw, original, protocol)
    return additional.observations("stages", raw, original, protocol, records, baseline, folder)


def examples(raw, protocol, folder=None, *, copy=False):
    """Keep the first designated before/after pair and its matched joint control."""
    if copy and folder is None:
        raise ValueError("Copying needs the original files")
    init = protocol.INITS[0]
    model = protocol.gpu["candidate"][1]
    by_role = {r["role"]: r["sha256"] for r in raw["training"] if r["init"] == init}
    for role in ("world", "physics", "restart"):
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


def sensitivity(summary, protocol, reference):
    """Describe dependence on each body without changing the registered seven-body average."""
    rows = summary["comparisons"][reference]
    gains = np.array([[rows[f"delayed_{body}"]["by_init"][str(i)] for i in protocol.INITS] for body in screen.BODIES])
    np.testing.assert_allclose(gains.mean(), rows["delayed"]["gain"], atol=1e-14)
    draws = np.random.default_rng(protocol.settings()["resampling"]).integers(
        len(protocol.INITS), size=(20_000, len(protocol.INITS))
    )
    lines = [
        "## How much does each body contribute?",
        "",
        f"This descriptive check compares with {summary['labels'][reference]} at 40 ms.",
        "We added it after seeing the differences across bodies.",
        "Each row omits one body and recomputes the mean reward change",
        "on the other six. Intervals resample the twelve training pairs.",
        "The decision still uses all seven bodies.",
        "",
        table("Omitted body", "Change on this body", "Mean on the other six", "95% interval", "Fits ahead"),
        table("---", "---:", "---:", "---:", "---:"),
    ]
    for j, body in enumerate(screen.BODIES):
        remaining = np.delete(gains, j, axis=0).mean(axis=0)
        low, high = np.quantile(remaining[draws].mean(axis=1), [0.025, 0.975])
        lines.append(
            table(
                summary["names"][body],
                f"{gains[j].mean():+.5f}",
                f"{remaining.mean():+.5f}",
                f"[{low:+.5f}, {high:+.5f}]",
                int((remaining > 0).sum()),
            )
        )
    return [*lines, ""]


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
        "Equal update counts took different amounts of GPU time. The median",
        f"training time across twelve seeds was {summary['train_seconds']['physics']:.2f} seconds for Physics first,",
        f"{summary['train_seconds']['restart']:.2f} for Restart and {summary['train_seconds']['cold']:.2f} for Cold. Each duration includes",
        "all updates in that schedule. Data generation, setup, saving and",
        "evaluation are excluded. Timing plays no part in selection.",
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
        *sensitivity(summary, protocol, "cold"),
        *motion_results.tables(summary, protocol, "physics", "Pass against Restart"),
        "",
        "[New training examples](reuse.md) · [Movement and decision checks](stages-decisions.md) · [Additional runs](data/stages.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def reuse_report(summary, obs, protocol):
    passed = summary["decision"]["promote"]
    lines = [
        "# Does a physics checkpoint still help on new trajectories?",
        "",
        "**Reuse physics passed against Fresh start.**"
        if passed
        else "**Reuse physics did not pass against Fresh start.**",
        "This [follow-up](reuse-protocol.md) keeps the twelve saved",
        "[first phases](stages.md) and replaces the goal training pool",
        "with 32,768 new trajectories per fit from the same generator.",
        "Both Reuse models trained for 8,192 updates in total. Fresh start",
        "trained for 4,096. All three saw the same new examples in the",
        "same order during goal training. Physics first is the earlier",
        "schedule that used one pool for both halves.",
        "",
        "## Gains from reusing physics",
        "",
        "Positive control gains favor Reuse physics. The first comparison",
        "is primary. Negative changes in missed reward favor Reuse physics",
        "on the [same 10,752 decisions](stages-decisions.md). Each count",
        "is out of twelve training pairs. The pass rule concerns full visits",
        "and includes protected measures and ordinary failures.",
        "",
        table(
            "Reference", "Ordinary", "Fits ahead", "40 ms", "Fits ahead", "Missed reward change", "Lower fits", "Pass"
        ),
        table("---", *["---:"] * 6, "---"),
    ]
    for ref, check in summary["checks"].items():
        a, b = (summary["comparisons"][ref][key] for key in ("main", "delayed"))
        gap = audit_results.interval(obs, "reuse", ref)
        lines.append(
            table(
                summary["labels"][ref],
                f"{a['gain']:+.5f}",
                a["positive"],
                f"{b['gain']:+.5f}",
                b["positive"],
                f"{gap['gain']:+.6f}",
                gap["wins"],
                "Yes" if check["promote"] else "No",
            )
        )
    lines += [
        "",
        "The decision below concerns Fresh start only. These are the same",
        "body starts used for the other stage comparisons. Separate pools",
        "double the simulation budget needed from scratch. They do not",
        "establish transfer to a different generator or an actual robot.",
        "",
        *sensitivity(summary, protocol, "reusestart"),
        *motion_results.tables(summary, protocol, "reuse", "Pass against Fresh start"),
        "",
        "[All stage visits](data/stages.json) · [Repeated choices](data/stages-decisions.json) · [Reproduction](reproduce.md)",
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
        "Reuse physics, Reuse joint and Fresh start use the [new goal pool](reuse.md).",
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
    parser.add_argument(
        "--install", action="store_true", help="Copy the first stage pair and its matched joint control from --verify"
    )
    args = parser.parse_args()
    if args.install and (args.check or not args.verify):
        parser.error("--install requires --verify and cannot be used with --check")
    p = stages.nominated()
    raw, original, records, baseline = (
        json.loads(f.read_text()) for f in (stages.SOURCE, confirm.SOURCE, AUDIT, audit.SOURCES["fresh"])
    )
    summary = summarize(raw, original, p, args.verify)
    separate = summarize(raw, original, p, separate=True)
    obs = observations(raw, original, p, records, baseline, args.verify)
    examples(raw, p, args.verify, copy=args.install)
    for name, content in (
        ("stages", report(summary, p)),
        ("stages-decisions", decision_report(obs)),
        ("reuse", reuse_report(separate, obs, p)),
    ):
        path = study.FOLDER / (name + ".md")
        if args.check:
            if path.read_text() != content:
                raise SystemExit("Regenerate " + path.name)
        else:
            path.write_text(content)
        print(content.splitlines()[2])
