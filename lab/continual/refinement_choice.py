"""Evaluate the four predeclared training experiments on one common set of starts."""

import argparse
import json
from itertools import product

import numpy as np

from . import (
    capacity,
    command_history,
    control_choice,
    latency_selection,
    ring,
    scale_current,
    screen,
    selection,
    train_penalty,
    transfer_results,
    unstable_training,
)

FOLDER = transfer_results.FOLDER
OUTPUT = FOLDER / "refinements.md"
STUDIES = {
    "capacity": (capacity.CASES, "base", "capacity.md"),
    "command-history": (command_history.CASES, "base", "command-history.md"),
    "train-penalty": (train_penalty.CASES, train_penalty.DEFAULT, "train-penalty.md"),
    "unstable-training": (unstable_training.CASES, "base", "instability.md"),
}


def scores(raw, name, studies=STUDIES):
    """Align the controls, settings, visits, goals, failure counts and training budgets."""
    cases, reference, _ = studies[name]
    if (
        raw["cases"] != json.loads(json.dumps(cases))
        or tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(cases, selection.INITS))
        or any(r["updates"] != 8192 for r in raw["runs"])
    ):
        raise ValueError(f"Unexpected development records for {name}")
    fixed = json.loads(control_choice.SOURCE.read_text())
    for r in raw["runs"]:
        if r["case"] == reference:
            scale_current.verify_default(r, fixed)
    measurements = control_choice.summarize_runs(raw["runs"], dict.fromkeys(cases, 4), latency_selection.seeds)
    for case, values in measurements.items():
        rows = [r for r in raw["runs"] if r["case"] == case]
        for body in screen.BODIES:
            values["delayed_" + body] = np.array(
                [np.mean([t["mean"] for t in r["delayed"] if t["body"] == body]) for r in rows]
            )
    baseline = measurements[reference]
    return {
        case: {k: array - baseline[k] for k, array in v.items()}
        for case, v in measurements.items()
        if case != reference
    }


def describe(delta):
    a, b = delta["main"], delta["delayed"]
    combined = np.array([(delta[key] + delta["delayed_" + key]).mean() / 2 for key in screen.BODIES])
    if not np.isclose(combined.mean(), (a + b).mean() / 2, atol=1e-14, rtol=0):
        raise ValueError("Body changes do not add up")
    omitted = (combined.sum() - combined) / (len(combined) - 1)
    return {
        "ordinary": float(a.mean()),
        "delayed": float(b.mean()),
        "first": int((a > 0).sum()),
        "second": int((b > 0).sum()),
        "minimum": float(omitted.min()),
        "omit": screen.BODIES[int(omitted.argmin())],
        "losses": [k for k in control_choice.GUARDS if delta[k].mean() < 0 and (delta[k] < 0).sum() >= 5],
        "failures": delta["trials_failures"].tolist(),
        "delayed_failures": delta["delayed_failures"].tolist(),
    }


def select(rows):
    eligible = {}
    for key, r in rows.items():
        margin = min(r["ordinary"], r["delayed"])
        if margin > 0 and min(r["first"], r["second"]) >= 4 and r["minimum"] > 0:
            eligible[key] = (len(r["losses"]), sum(v > 0 for v in r["failures"]), -margin, key)
    return min(eligible, key=eligible.get) if eligible else None


def load(studies=STUDIES):
    rows = {}
    for name in studies:
        raw = json.loads((FOLDER / "data" / (name + ".json")).read_text())
        rows.update({(name, case): describe(v) for case, v in scores(raw, name, studies).items()})
    return rows


def failures(changes):
    return " / ".join(f"{n:+d}" for n in changes)


def report(rows):
    selected = select(rows)
    outcome = (
        f"Nominate {selected[1]} from {selected[0]} for a fresh test."
        if selected
        else "No setting qualified for a fresh training comparison."
    )
    lines = [
        "# Which training changes held up across bodies?",
        "",
        f"**{outcome}** We compared {len(rows)} settings in four parallel",
        "experiments. Every reference run reproduced the same 80 ms",
        "controller on all development trials. Each setting uses the",
        "same six training seeds, four starts per fit, seven mechanisms,",
        "5,000 proposals per visit and 8,192 training updates. Network",
        "sizes and computation can change in the capacity study.",
        "",
        "Ordinary and 40 ms give mean reward changes. Fits gives the number",
        "of improvements out of six at each timing. The minimum column",
        "drops one body at a time and shows the lowest equal average change",
        "across the six others and both timings. Failure changes list planar",
        "drone crashes, cart falls and quad crashes. A positive count is worse.",
        "Losses count ordinary outcomes that fell on average and in at least",
        "five fits. The [selection rule](selection-protocol.md) was fixed at",
        "`9ac2d3a` before scoring these comparisons.",
        "",
        "These starts informed model development. They cannot establish",
        "transfer to an unseen mechanism or the value of a particular",
        "[viewer file](file-choice.md).",
    ]
    lines.extend(tables(rows, STUDIES))
    return "\n".join(lines) + "\n"


def tables(rows, studies):
    lines = []
    for name, (_, _, page) in studies.items():
        lines += [
            "",
            f"## {name.replace('-', ' ').capitalize()}",
            "",
            "[Design and interpretation](" + page + ") · [All trials](./data/" + name + ".json)",
            "",
            "| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
        for (group, case), r in rows.items():
            if group != name:
                continue
            lines.append(
                f"| {case} | {r['ordinary']:+.5f} | {r['delayed']:+.5f} | {r['first']} / {r['second']} | "
                f"{r['minimum']:+.5f} | {failures(r['failures'])} | {failures(r['delayed_failures'])} | {len(r['losses'])} |"
            )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records = load()
    text = report(records)
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Training comparison is out of date")
    else:
        OUTPUT.write_text(text)
    print(select(records))
