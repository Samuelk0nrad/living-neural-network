"""Apply the predeclared rule for selecting and testing an individual controller."""

import argparse
import json
from itertools import product

import numpy as np

from . import file_trials as study
from . import (
    motion_results,
    ring,
    scale_current,
    screen,
    selection,
    transfer_check,
    transfer_results,
)
from .command_interval import DURATION

GOALS = ("ring", "feedback", "reversal", "moving", "moving_benefit")
CHOICE = study.FOLDER / "file-choice.md"
OUTPUT = study.FOLDER / "file-results.md"
NAMES = {**motion_results.NAMES, "delayed_tanks_after": "Tanks after target swap, 40 ms delay"}


def arrays(data, chosen=None):
    """One row per shared start. Keep body and objective scores paired."""
    starts, bodies, cases = study.design(chosen)
    files = {str(i): [study.FILES[i][0], list(study.FILES[i][1])] for i in cases}
    runs = data["runs"]
    if (
        data["seeds"] != list(starts)
        or tuple(data["bodies"]) != bodies
        or data["files"] != files
        or tuple(data["families"]) != ring.FAMILIES
        or tuple(data["conditions"]) != study.TIMINGS
        or [(r["seed"], r["init"]) for r in runs] != list(product(starts, cases))
    ):
        raise ValueError("Unexpected checkpoint comparison design")
    # Earlier budget controls both retrained and hashed the six originals.
    budget = json.loads(scale_current.SOURCE.read_text())
    digests = {r["init"]: r["sha256"] for r in budget["runs"] if r["case"] == scale_current.DEFAULT}
    for i in cases:
        if i not in selection.INITS or chosen is not None:
            digest = study.fingerprint(study.FOLDER / study.FILES[i][0])
            if i in selection.INITS and digest != digests[i]:
                raise ValueError("Saved file differs from the selection weights")
            digests[i] = digest
    values, failures = {}, {}
    for i in cases:
        rows = [r for r in runs if r["init"] == i]
        values[i], failures[i] = samples(rows, bodies, study.FILES[i][1][1], digests[i])
    return values, failures


def samples(rows, bodies, ticks, digest):
    """Validate measurements and preserve whole starts for resampling."""
    for r in rows:
        seed = r["seed"]
        if r["sha256"] != digest or r["moving"]["seed"] != seed:
            raise ValueError("Mismatched weights or moving trial")
        transfer_results.validate_goals(r["goals"], [seed])
        transfer_results.validate_scores([r["moving"]], ("score", "cross"))
        for key in study.TIMINGS:
            transfer_results.validate_visits(r[key], [seed], bodies=bodies)
            if any(t["decisions"] * ticks != DURATION or t["proposals"] != 5000 for t in r[key]):
                raise ValueError("Unequal planning budgets")
    v = transfer_results.metrics(rows, mechanisms=bodies)
    v["moving"] = np.array([[r["moving"]["score"]] for r in rows])
    v["moving_benefit"] = v["moving"] - np.array([[r["moving"]["cross"]] for r in rows])
    counts = {}
    for key in study.TIMINGS:
        arrays = np.array([[t["mean"] for t in r[key]] for r in rows])
        counts[key] = [
            sum(t["crashes"] for r in rows for t in r[key] if t["body"] == k) for k in transfer_check.FAILURES
        ]
        prefix = "" if key == "trials" else "delayed_"
        if "tanks" in bodies:
            v[prefix + "tanks_after"] = np.array([[r[key][bodies.index("tanks")]["late"]] for r in rows])
        if prefix:
            v["delayed"] = arrays[:, [bodies.index(k) for k in screen.BODIES]]
            v.update({prefix + k: arrays[:, j : j + 1] for j, k in enumerate(bodies)})
    return v, counts


def rank(rows):
    def priority(i):
        gains = [rows[i][key] - rows[study.CURRENT][key] for key in ("main", "delayed")]
        return min(gains), sum(gains) / 2, -i

    return max(selection.INITS, key=priority)


def choose(data):
    values, failures = arrays(data)
    scores = {i: {k: float(a.mean()) for k, a in row.items()} for i, row in values.items()}
    return rank(scores), scores, failures


def choice_report(data):
    winner, scores, failures = choose(data)
    lines = [
        "# Choosing one 80 ms checkpoint",
        "",
        f"**Fit {winner}** ranked first. We compared each file with fit {study.CURRENT}",
        "at both timings and ranked it by its weaker result.",
        "This is a development result. All seven files use exactly the same",
        "training and planning recipe. Each received the same 16 starts on",
        "each of seven mechanisms. No later mechanisms were consulted.",
        "The [rule](selection-protocol.md) was fixed at `9ac2d3a`.",
        "",
        "| Fit | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |",
        "| ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for i, row in scores.items():
        minimum = min(row[k] - scores[study.CURRENT][k] for k in ("main", "delayed"))
        counts = [" / ".join(map(str, failures[i][key])) for key in study.TIMINGS]
        lines.append(
            f"| {i} | {row['main']:+.5f} | {row['delayed']:+.5f} | {minimum:+.5f} | {counts[0]} | {counts[1]} |"
        )
    lines += [
        "",
        "Failures list planar crashes, cart falls and quad crashes in that",
        "order. The columns below are diagnostics, excluded from the ranking.",
        "",
        "| Fit | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, row in scores.items():
        lines.append(f"| {i} | " + " | ".join(f"{row[k]:+.4f}" for k in ("center", *GOALS)) + " |")
    lines += [
        "",
        f"[Selected weights]({study.FILES[winner][0]}) · [All development visits](./data/file-selection.json) ·",
        "[Runner](../../lab/continual/file_trials.py) · [Decision](../../lab/continual/file_results.py)",
    ]
    return "\n".join(lines) + "\n"


def decision(changes, new, old):
    gains = all(changes[k]["low"] > 0 for k in ("main", "delayed"))
    stable = all(min(changes[k]["omissions"].values()) > 0 for k in ("main", "delayed"))
    increased = [k for k, a, b in zip(transfer_check.FAILURES, new, old, strict=True) if a > b]
    losses = [k for k in (*study.motion_check.BODIES, *GOALS) if changes[k]["high"] < -0.05]
    return {
        "gains": gains,
        "stable": stable,
        "increased": increased,
        "losses": losses,
        "promote": gains and stable and not losses and not increased,
    }


def compare(values, chosen, references, seeds, draws):
    """Compute paired changes in fixed controllers on common starts."""
    comparisons = {}
    for reference in references:
        scores = comparisons[reference] = {}
        for k, a in values[chosen].items():
            b = values[reference][k]
            change = transfer_results.paired(a, b, draws, inits=seeds)
            scores[k] = {
                "new": float(a.mean()),
                "old": float(b.mean()),
                **{n: v for n, v in change.items() if n != "by_init"},
            }
            if k in ("main", "delayed"):
                scores[k]["omissions"] = {
                    body: float(np.delete(a - b, j, axis=1).mean()) for j, body in enumerate(screen.BODIES)
                }
    return comparisons


def summarize(data, chosen):
    values, failures = arrays(data, chosen)
    seeds = study.FRESH
    draws = np.random.default_rng(617).integers(len(seeds), size=(20_000, len(seeds)))
    comparisons = compare(values, chosen, (study.CURRENT, study.PREVIOUS), seeds, draws)
    outcome = decision(comparisons[study.CURRENT], failures[chosen]["trials"], failures[study.CURRENT]["trials"])
    return {"chosen": chosen, "comparisons": comparisons, "failures": failures, "decision": outcome}


def dashboard():
    """Adapt the fixed-file study to the shared reward chart. A sample here is one starting seed."""
    chosen = choose(json.loads(study.SOURCE.read_text()))[0]
    if chosen != 341:
        raise ValueError("The chosen file and viewer registry disagree")
    summary = summarize(json.loads(study.CONFIRMATION.read_text()), chosen)
    aliases = {chosen: "selected", study.CURRENT: "candidate", study.PREVIOUS: "immediate"}
    labels = {"selected": "Fit 341 · 80 ms", "candidate": "Fit 460 · 80 ms", "immediate": "Fit 380 · 100 ms"}
    return dashboard_rows(summary, aliases, labels, len(study.FRESH))


def dashboard_rows(summary, aliases, labels, starts):
    """Use one chart format for each fixed-file comparison."""
    focus = aliases[summary["chosen"]]
    scores, comparisons, failures = {}, {}, {}
    for i, rows in summary["comparisons"].items():
        comparisons[aliases[i]] = rows
        scores[aliases[i]] = {k: v["old"] for k, v in rows.items()}
        scores[focus] = {k: v["new"] for k, v in rows.items()}
    for i, counts in summary["failures"].items():
        failures[aliases[i]] = {
            prefix + k: v
            for key, prefix in (("trials", ""), ("delayed", "delayed_"))
            for k, v in zip(transfer_check.FAILURES, counts[key], strict=True)
        }
    return {
        "labels": labels,
        "names": {k: NAMES[k] for k in scores[focus]},
        "starts": starts,
        "scores": scores,
        "comparisons": comparisons,
        "failures": failures,
        "decision": summary["decision"],
    }


def tables(summary, labels, heading="Fit {} against fit {}", column="Fit"):
    chosen = labels[summary["chosen"]]
    names = NAMES
    lines = [
        "## Crashes and falls",
        "",
        f"| {column} | Extra delay | Planar | Cart | Quad |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for i, c in summary["failures"].items():
        i = labels[i]
        for key, label in (("trials", "0 ms"), ("delayed", "40 ms")):
            lines.append(f"| {i} | {label} | " + " | ".join(map(str, c[key])) + " |")
    for ref, rows in summary["comparisons"].items():
        ref = labels[ref]
        lines.extend(
            [
                "",
                f"## {heading.format(chosen, ref)}",
                "",
                f"| Test | {chosen} | {ref} | Change | 95% interval | Paired wins |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k, r in rows.items():
            lines.append(
                f"| {names[k]} | {r['new']:+.4f} | {r['old']:+.4f} | {r['gain']:+.4f} | "
                f"[{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} |"
            )
        lines.extend(
            [
                "",
                "Removing one body from the primary mean leaves the following changes.",
                "",
                "| Omit | Ordinary | 40 ms |",
                "| --- | ---: | ---: |",
            ]
        )
        for k in screen.BODIES:
            lines.append(
                f"| {names[k]} | {rows['main']['omissions'][k]:+.4f} | {rows['delayed']['omissions'][k]:+.4f} |"
            )
    return lines


def report(summary):
    chosen = summary["chosen"]
    decision = summary["decision"]
    names = NAMES
    lines = [
        "# Which file works better on fresh starts?",
        "",
        f"**{'Recommend fit ' + str(chosen) if decision['promote'] else 'Keep fit 460 as the default'}.**",
        "This test uses the [chosen file](file-choice.md) without retraining",
        "or switching again. Each comparison uses 96 new starts per body",
        "and the same sampled motor proposals for both 80 ms files.",
        "The 100 ms file ranks the same total number of proposals with",
        "a different schedule and distribution. The [selection rules](selection-protocol.md)",
        "were committed before comparing the files.",
        "",
        "## Decision relative to fit 460",
        "",
        "- Positive lower bounds in ordinary and delayed conditions — " + ("yes" if decision["gains"] else "no"),
        "- Both averages survive removing any one body — " + ("yes" if decision["stable"] else "no"),
        "- Increased ordinary failures — " + (", ".join(names[k] for k in decision["increased"]) or "none"),
        "- Clear losses larger than 0.05 — " + (", ".join(names[k] for k in decision["losses"]) or "none"),
        "",
        "Intervals are the middle 95% of 20,000 resampled groups of",
        "96 starts. We keep all results for a start together. The seven",
        "main mechanisms have equal weight. The four others were excluded",
        "from choosing the file. The goal rows use ordinary timing only",
        "and score the last ten seconds. Benefit compares matching goal",
        "feedback with center feedback on the same initial world.",
        "",
    ]
    lines.extend(tables(summary, {k: k for k in summary["failures"]}))
    lines += [
        "",
        "Only the starting conditions vary here. To estimate variability",
        "from training see the [twelve-pair study](control.md).",
        "",
        "[Saved visits](./data/file-confirmation.json) · [Evaluation](../../lab/continual/file_trials.py) ·",
        "[Analysis](../../lab/continual/file_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.loads(study.SOURCE.read_text())
    outputs = {CHOICE: choice_report(raw)}
    if not args.selection_only:
        summary = summarize(json.loads(study.CONFIRMATION.read_text()), choose(raw)[0])
        outputs[OUTPUT] = report(summary)
    for path, body in outputs.items():
        if args.check:
            if path.read_text() != body:
                raise SystemExit(f"Out of date report {path.name}")
        else:
            path.write_text(body)
        print(path.name)
