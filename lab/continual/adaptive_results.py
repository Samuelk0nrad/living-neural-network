"""Evaluate the one selected adaptive reward fit under both independent decision rules."""

import argparse
import json
from itertools import product

import numpy as np

from . import adaptive_check as study
from . import file_results, file_trials, ring, transfer_check

OUTPUT = file_trials.FOLDER / "adaptive-results.md"
LABELS = {"adaptive": "Adaptive 341", "selected": "Fit 341", "candidate": "Fit 460"}


def decision(changes, failures):
    previous = file_results.decision(
        changes["candidate"], failures["adaptive"]["trials"], failures["candidate"]["trials"]
    )
    same = changes["selected"]
    feedback = same["feedback"]["low"] > 0
    retained = all(same[k]["gain"] > -0.02 for k in ("main", "delayed"))
    losses = [k for k in (*study.BODIES, *file_results.GOALS) if same[k]["high"] < -0.05]
    return {
        "previous": previous,
        "feedback": feedback,
        "retained": retained,
        "losses": losses,
        "promote": previous["promote"] and feedback and retained and not losses,
    }


def failure_intervals(runs, draws):
    """Post hoc uncertainty in ordinary failure totals. This never changes the decision."""
    intervals = {}
    for body in transfer_check.FAILURES:
        j = study.BODIES.index(body)
        counts = {
            k: np.array([row["trials"][j]["crashes"] for row in runs if row["case"] == k])
            for k in ("adaptive", "candidate")
        }
        difference = counts["adaptive"] - counts["candidate"]
        lo, hi = np.quantile(difference[draws].sum(axis=1), [0.025, 0.975])
        intervals[body] = {"change": int(difference.sum()), "low": float(lo), "high": float(hi)}
    return intervals


def summarize(raw):
    study.validate_choices()
    runs = raw["runs"]
    if (
        raw["seeds"] != list(study.SEEDS)
        or tuple(raw["bodies"]) != study.BODIES
        or {k: tuple(v) for k, v in raw["cases"].items()} != study.CASES
        or tuple(raw["conditions"]) != file_trials.TIMINGS
        or tuple(raw["families"]) != ring.FAMILIES
        or [(r["seed"], r["case"]) for r in runs] != list(product(study.SEEDS, study.CASES))
    ):
        raise ValueError("Unexpected adaptive reward confirmation design")
    values, failures = {}, {}
    for case, (init, _) in study.CASES.items():
        rows = [r for r in runs if r["case"] == case]
        if any(r["init"] != init for r in rows):
            raise ValueError("Unexpected weights for this setting")
        name, (_, ticks, _, _) = file_trials.FILES[init]
        digest = file_trials.fingerprint(file_trials.FOLDER / name)
        values[case], failures[case] = file_results.samples(rows, study.BODIES, ticks, digest)
    n = len(study.SEEDS)
    draws = np.random.default_rng(618).integers(n, size=(20_000, n))
    changes = file_results.compare(values, "adaptive", ("candidate", "selected"), study.SEEDS, draws)
    return {
        "chosen": "adaptive",
        "comparisons": changes,
        "failures": failures,
        "failure_intervals": failure_intervals(runs, draws),
        "decision": decision(changes, failures),
    }


def dashboard():
    summary = summarize(json.loads(study.SOURCE.read_text()))
    return file_results.dashboard_rows(summary, {k: k for k in LABELS}, LABELS, len(study.SEEDS))


def report(summary):
    outcome = summary["decision"]
    prior = outcome["previous"]
    changes = summary["comparisons"]

    def yes(passed):
        return "yes" if passed else "no"

    def names(keys):
        return ", ".join(file_results.NAMES[k] for k in keys) or "none"

    lines = [
        "# Can recent prediction errors help on fresh starts?",
        "",
        "**Use adaptive fit 341 as the default.**" if outcome["promote"] else "**Keep fit 460 as the default.**",
        "This test compares the [chosen estimator](adaptive-choice.md) on fit 341",
        "with the two unmodified files. All three receive the same command",
        "proposals. Each uses its own last eight movements. Only adaptive 341",
        "uses the most recent two measured outcomes to estimate how much",
        "of a longer reward fit to include. The other two always use eight.",
        "",
        "The [rule](adaptive-protocol.md) was fixed at `76fbc0e`. The choice",
        "and the runner were committed at `59e0a45` before evaluating any",
        "of these 96 starts. We used the [original decision criteria](reward-window-protocol.md)",
        "for both comparisons with no further selection.",
        "",
        "## Changes with adaptive 341",
        "",
        "| Test | Against 460 | Against 341 |",
        "| --- | ---: | ---: |",
    ]
    for key in ("main", "delayed", *file_results.GOALS):
        lines.append(
            f"| {file_results.NAMES[key]} | {changes['candidate'][key]['gain']:+.4f} | {changes['selected'][key]['gain']:+.4f} |"
        )
    lines += [
        "",
        "## Decision relative to fit 460",
        "",
        "- Positive lower bounds in ordinary and delayed conditions — " + yes(prior["gains"]),
        "- Both averages survive removing any one body — " + yes(prior["stable"]),
        "- Increased ordinary failures — " + names(prior["increased"]),
        "- Clear losses larger than 0.05 — " + names(prior["losses"]),
        "",
        "## Decision relative to fit 341",
        "",
        "- Positive lower bound for ring feedback benefit — " + yes(outcome["feedback"]),
        "- Both control changes above −0.02 — " + yes(outcome["retained"]),
        "- Clear losses larger than 0.05 — " + names(outcome["losses"]),
        "",
        "Intervals are the middle 95% of 20,000 resampled groups of",
        "96 starts, keeping all bodies and goal conditions together for",
        "each start. The primary means weight the seven main mechanisms",
        "equally. Crashes and falls count every occurrence in 96 visits.",
        "The goal scores use ordinary timing and the last ten seconds.",
        "Benefit is the gain from correct feedback compared with feedback",
        "for moving to the center. The intervals cover starting conditions",
        "for these specific files only. No weights changed.",
        "",
    ]
    lines += [
        "## How uncertain are the extra crashes?",
        "",
        "The original rule uses observed totals. In a separate check, we",
        "resampled the same paired starts to estimate how much those totals",
        "vary. Both drone intervals include zero. The counts disqualify the",
        "model under the rule, but do not establish a higher crash rate.",
        "",
        "| Body | Ordinary events over fit 460 | 95% interval |",
        "| --- | ---: | ---: |",
    ]
    for body, row in summary["failure_intervals"].items():
        lines.append(f"| {file_results.NAMES[body]} | {row['change']:+d} | [{row['low']:+.1f}, {row['high']:+.1f}] |")
    lines.append("")
    lines.extend(file_results.tables(summary, LABELS, "{} against {}", "Controller"))
    lines += [
        "",
        "[Saved visits](./data/adaptive-check.json) · [Evaluation](../../lab/continual/adaptive_check.py) ·",
        "[Analysis](../../lab/continual/adaptive_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary = summarize(json.loads(study.SOURCE.read_text()))
    text = report(summary)
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Adaptive reward confirmation report is stale")
    else:
        OUTPUT.write_text(text)
    print(summary["decision"])
