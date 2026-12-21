"""Generate and check reports from complete training, control and decision records."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_results
from ..attention import physics_choice, scale, trust
from ..attention.scale_choice import counts, table
from . import audit, audit_results, confirm, data, selection, study

REFERENCES = {
    "original": "Original training",
    "zero": "Same menus vs zero",
    "fixed8": "Fixed 8 (CPU)",
    "adaptive": "Adaptive 8/16 (CPU)",
}


def label(case):
    if case in trust.REFERENCE:
        return REFERENCES[case]
    method, model = case.split("-", 1)
    return f"{study.NAMES[method]} · {model.replace('-', ' ')}"


def pooled(values, method, ref):
    """Average over models within seed before counting independent improvements."""

    def difference(model, k):
        return values[method + "-" + model][k] - values[ref + "-" + model][k]

    a, b = (np.stack([difference(m, k) for m in study.MODELS]) for k in ("main", "delayed"))
    return {
        "ordinary": a.mean(),
        "delayed": b.mean(),
        "first": int((a.mean(0) > 0).sum()),
        "second": int((b.mean(0) > 0).sum()),
        "both": int(((a.mean(1) > 0) & (b.mean(1) > 0)).sum()),
        "extra": np.sum([difference(m, "trials_failures") for m in study.MODELS], axis=0).tolist(),
    }


def _comparisons(rows):
    lines = [
        table(
            "Reference",
            "Ordinary",
            "40 ms",
            "Fits ahead",
            "Worst omission",
            "Extra failures",
            "With delay",
            "Losses",
            "Pass",
        ),
        table("---", *(["---:"] * 4), "---", "---", "---", "---"),
    ]
    for ref, r in rows.items():
        lines.append(
            table(
                REFERENCES[ref],
                f"{r['ordinary']:+.5f}",
                f"{r['delayed']:+.5f}",
                f"{r['first']} / {r['second']}",
                f"{r['minimum']:+.5f}",
                counts(r["failures"]),
                counts(r["delayed_failures"]),
                ", ".join(r["losses"]) or "None",
                "Yes" if physics_choice.passed(r) else "No",
            )
        )
    return lines


def development(raw, folder=None):
    values, rows, selected, eligible = selection.summarize(raw, folder)
    ranks = sorted(selection.priority(k, row) for k, row in rows.items())
    passed = sum(r[0] == 0 for r in ranks)
    lines = [
        "# Can full action sets improve control? · Development",
        "",
        f"**{label(selected)}** advances to the independent test.",
        f"{passed} of {len(ranks)} methods passed all four comparisons.",
        "The nominee is eligible for confirmation."
        if eligible
        else "The independent test is exploratory. The nominee cannot be promoted.",
        "",
        "The [registered plan](protocol.md) at `cc6494a` fixed the score,",
        "selection rule and budgets. No single weight file is selected here.",
        "The [earlier GPU study](../round-7/scale.md) supplies the original",
        "training controls. Zero uses the same full action sets as each",
        "new loss but measures each candidate against zero drive. Both",
        "controllers can choose nonzero commands. The CPU references share",
        "the same weights with different amounts of feedback.",
        "",
        "## Chosen recipe against all four references",
        "",
        "Fits ahead counts wins out of six at ordinary timing and at 40 ms.",
        "Worst omission is the smallest change in combined reward after",
        "removing one of the seven bodies. Failures count planar crashes,",
        "cart falls and quad crashes, including repeats. Losses flag checks",
        "where at least five fits and the average got worse.",
        "",
        *_comparisons(rows[selected]),
        "",
        "## Which part of the change helped?",
        "",
        "Changes are in mean reward. For each of six seeds, first average",
        "over the nine predictors. Both counts the predictors with a positive",
        "average at both timings. Failure changes sum over predictors.",
        "Comparing Effects with All pairs isolates centered movement error.",
        "",
        table("Method", "Against", "Ordinary", "40 ms", "Fits ahead", "Both", "Extra ordinary failures"),
        table("---", "---", "---:", "---:", "---:", "---:", "---"),
    ]
    for method, ref in [*product(data.METHODS, ("original", "zero")), ("effects", "pairs")]:
        if method == ref:
            continue
        d = pooled(values, method, ref)
        lines.append(
            table(
                study.NAMES[method],
                study.NAMES[ref],
                f"{d['ordinary']:+.5f}",
                f"{d['delayed']:+.5f}",
                f"{d['first']} / {d['second']}",
                f"{d['both']}/9",
                counts(d["extra"]),
            )
        )
    lines += [
        "",
        "## All 36 contenders",
        "",
        "Rank first by failed comparisons, then consistent losses,",
        "then increased failure categories and finally the worst mean gain.",
        "The scores in the last four columns show changes against the",
        "previous GPU training and against the same examples trained",
        "with zero as the reference. Each change uses the same architecture.",
        "",
        table(
            "Method and predictor",
            "Failed",
            "Losses",
            "Failures",
            "Worst change",
            "Original",
            "Original 40 ms",
            "Zero",
            "Zero 40 ms",
        ),
        table("---", *(["---:"] * 8)),
    ]
    for failed, losses, failures, neg, k in ranks:
        scores = [
            f"{rows[k][ref][measure]:+.5f}" for ref, measure in product(("original", "zero"), ("ordinary", "delayed"))
        ]
        lines.append(table(label(k), failed, losses, failures, f"{-neg:+.5f}", *scores))
    previous = physics_choice.scale_references()
    times = {m: [row["train_s"] for row in raw["times"] if study.CASES[row["case"]][0] == m] for m in data.METHODS}
    times["original"] = [row["train_s"] for (model, _), row in previous["times"].items() if model in study.MODELS]
    lines += [
        "",
        "## Resource cost",
        "",
        "All GPU models use 1,835,008 simulated commands and 4,194,304 two-step",
        "forecasts per fit. Timing is descriptive and excludes setup and data",
        "generation. Fitting several alternatives per prefix changes how the",
        "GPU groups the work. The original measurements come from Round 7.",
        "",
        table("Method", "Fits", "Median GPU training seconds", "Total GPU training seconds"),
        table("---", "---:", "---:", "---:"),
    ]
    for method in study.NAMES:
        seconds = times[method]
        lines.append(table(study.NAMES[method], len(seconds), f"{np.median(seconds):.2f}", f"{sum(seconds):.1f}"))
    lines += [
        "",
        "## Every model on the same starts",
        "",
        "Each row pools 24 visits per body at each timing. Feedback measures",
        "how much ring reward changes when the correct feedback replaces",
        "the wrong feedback. Moving measures performance on a moving target.",
        "",
        table("Model", "Ordinary", "40 ms", "Feedback", "After reversal", "Moving", "Failures", "Delayed failures"),
        table("---", "---:", "---:", "---:", "---:", "---:", "---", "---"),
    ]
    for key in (*trust.REFERENCE, *(f"{m}-{v}" for v, m in product(study.MODELS, study.NAMES))):
        x = values[key]
        lines.append(
            table(
                label(key),
                *[f"{x[k].mean():+.5f}" for k in ("main", "delayed", "feedback", "reversal", "moving")],
                counts(x["trials_failures"]),
                counts(x["delayed_failures"]),
            )
        )
    lines += [
        "",
        "[Decision costs](development-decisions.md) · [Independent test](fresh.md) ·",
        "[All new runs](data/development.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def fresh(raw, protocol, folder=None):
    s = confirm.summarize(raw, protocol, folder)
    if folder is not None:
        confirm.verify_examples(protocol, raw["training"])
    method, model = study.CASES[protocol.chosen]
    lines = [
        f"# Fresh training · {label(protocol.chosen)}",
        "",
        "**The method passed the full transfer rule.**"
        if s["decision"]["promote"]
        else "**Keep the existing training recommendation.**",
        "The method qualified on development data."
        if protocol.eligible
        else "This test is exploratory because no method passed the full development screen.",
        f"Only the [development choice](development.md), `{protocol.chosen}`,",
        f"entered this [test](protocol.md). Each GPU model has {scale.dimensions(model)[2]:,} weights.",
        "",
        f"{study.NAMES[method]} and the menu control saw identical labels and",
        "batches. Original training used the same predictor and resource",
        "budgets with the old two-command data. The two CPU controls use",
        "different memory windows on the same 4,058 trained weights.",
        "No drive is a separate diagnostic and never proposes an action.",
        "",
        "Seeds 800–811 each faced eight new starts per body (110000–110095).",
        "Each score weights the seven primary bodies equally. The other four",
        "are measured separately. No saved controller was selected on these starts.",
        "",
        "## Which comparisons held?",
        "",
        "Fits ahead counts the twelve independent training pairs at each",
        "timing. Both means must improve with at least ten paired wins each.",
        "Report the three ordinary failure differences separately. Positive",
        "counts mean more crashes or falls. Repeated failures count.",
        "",
        table(
            "Against",
            "Ordinary",
            "Fits ahead",
            "40 ms",
            "Fits ahead",
            "Extra planar crashes",
            "Extra cart falls",
            "Extra quad crashes",
            "Pass",
        ),
        table("---", *(["---:"] * 7), "---"),
    ]
    for k, row in s["checks"].items():
        a, b = [s["comparisons"][k][key] for key in ("main", "delayed")]
        lines.append(
            table(
                s["labels"][k],
                f"{a['gain']:+.5f}",
                a["positive"],
                f"{b['gain']:+.5f}",
                b["positive"],
                *[
                    s["failures"]["candidate"][body] - s["failures"][k][body]
                    for body in ("raw_drone", "cartpole", "quad")
                ],
                "Yes" if row["promote"] else "No",
            )
        )
    lines += [
        "",
        *motion_results.tables(s, protocol, "candidate", "Change the general training method"),
        "",
        "[Decision costs](fresh-decisions.md) · [Full results](data/fresh.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def generate(phase, *, verify=None):
    kind = phase.removesuffix("-decisions")
    raw = json.loads((study.SOURCE if kind == "development" else confirm.SOURCE).read_text())
    protocol = None if kind == "development" else confirm.nominated()
    if phase != kind:
        records = json.loads(audit.SOURCES[kind].read_text())
        if verify is not None:
            for run in records["runs"]:
                path = verify / "audit" / f"{run['model']}-{run['init']}-{run['body']}.json"
                if json.loads(path.read_text()) != run:
                    raise ValueError(f"Different decision measurements in {path}")
        return audit_results.report(audit_results.summarize(records, raw, protocol))
    return development(raw, verify) if kind == "development" else fresh(raw, protocol, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*audit.SOURCES, *(k + "-decisions" for k in audit.SOURCES)))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify against local checkpoints, samples and runs")
    args = parser.parse_args()
    content = generate(args.phase, verify=args.verify)
    path = study.FOLDER / (args.phase + ".md")
    if args.check:
        if path.read_text() != content:
            raise SystemExit("Regenerate " + path.name)
    else:
        path.write_text(content)
    print(content.splitlines()[2])
