"""Evaluate the locked two-step training comparison and its matched controls."""

import argparse
import json
import re
from itertools import product

import numpy as np

from . import branch_training as study
from . import (
    control_choice,
    file_trials,
    refinement_choice,
    scale_current,
    screen,
    selection,
    transfer_results,
)

OUTPUT = study.SOURCE.parent.parent / "branch-choice.md"
NAME = "branch-training"
LABELS = {
    "base": "Two steps",
    "more": "Four times as many short episodes",
    "regression-replan": "Regression",
    "regression-random": "Regression with random actions",
    "regression-shuffle": "Regression with shuffled labels",
    "preference-replan": "Preference",
    "preference-random": "Preference with random actions",
    "preference-shuffle": "Preference with shuffled labels",
}


def validate(raw):
    saved = raw["examples"]
    teacher = file_trials.FOLDER / file_trials.FILES[study.TEACHER][0]
    if (
        tuple(raw["inits"]) != selection.INITS
        or (raw["horizon"], raw["streams"], raw["forks"], raw["temperature"], raw["strength"]) != (15, 3, 2, 0.03, 60)
        or saved["teacher"] != study.TEACHER
        or saved["teacher_sha256"] != file_trials.fingerprint(teacher)
        or saved["episodes"] != study.EPISODES
        or [(r["init"], r["layout"]) for r in saved["runs"]] != list(product(selection.INITS, study.LAYOUTS))
        or any(r["parameters"] != 4058 for r in raw["runs"])
        or len(raw["diagnostics"]) != len(selection.INITS)
    ):
        raise ValueError("Unexpected teaching record")
    for group in (saved["runs"], raw["runs"]):
        hashes = {r["sha256"] for r in group}
        if len(hashes) != len(group) or not all(re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
            raise ValueError("Unexpected duplicate or invalid archive")
    for rows in raw["diagnostics"]:
        if [r["delay"] for r in rows] != [0, 2] or any(r["comparisons"] != 4096 for r in rows):
            raise ValueError("Expected balanced supervision across delays")
        for r in rows:
            for field in ("replan", "random"):
                record = r[field]
                if not 0 <= record["agreed_changes"] <= record["changed"] <= r["comparisons"] or any(
                    not 0 <= v <= 2
                    for v in (r["short"], record["long"], record["mixed"], record["held_short"], record["held_mixed"])
                ):
                    raise ValueError("Invalid training gap data")
    prior = json.loads(scale_current.SOURCE.read_text())
    hashes = {r["init"]: r["sha256"] for r in prior["runs"] if r["case"] == scale_current.DEFAULT}
    if any(r["sha256"] != hashes[r["init"]] for r in raw["runs"] if r["case"] == "base"):
        raise ValueError("The reference weights changed")


def select(rows):
    candidates = {"more": rows["more"]}

    def mean(k):
        return (rows[k]["ordinary"] + rows[k]["delayed"]) / 2

    for mode in study.OBJECTIVES:
        key = mode + "-replan"
        if all(mean(key) > mean(k) for k in ("more", mode + "-random", mode + "-shuffle")):
            candidates[key] = rows[key]
    return refinement_choice.select(candidates)


def summarize(raw):
    validate(raw)
    changes = refinement_choice.scores(raw, NAME, {NAME: (study.CASES, "base", OUTPUT.name)})
    rows = {k: refinement_choice.describe(v) for k, v in changes.items()}
    return rows, changes, select(rows)


def report(raw):
    rows, changes, chosen = summarize(raw)
    decision = (
        f"**Nominate {LABELS[chosen]} for an independent test.**"
        if chosen
        else "**Keep the existing two-step recipe.** No setting qualified for an independent test."
    )
    lines = [
        "# Can the model learn which move leaves it better off a second later?",
        "",
        decision,
        "We tested the [rule fixed at `171b4f9`](branch-protocol.md). Each",
        "setting used the same six development seeds and 24 starts per",
        "body, with the same two-step planner making decisions every 80 ms.",
        "All six reference runs reproduced the earlier weights and scores.",
        "",
        "## What we taught the model",
        "",
        "During two of the eight comparisons in a training episode, we",
        "continued from the first command on two simulator copies. In each",
        "copy the same frozen network made 14 more decisions from its own",
        "measurements. We repeated this with three sets of future choices.",
        "The teaching signal was half the measured advantage of acting over",
        "zero after 160 ms, and half its average advantage over 1.20 seconds.",
        "We used only generated worlds and rewards to train the model.",
        "",
        "**Regression** asks for the size of that advantage in the extra",
        "contrast loss. **Preference** adds a reward for ranking the",
        "actions correctly, weighted by the size of that advantage. Both",
        "retain both original short forecasts and their endpoint losses.",
        "Each has controls using common random commands instead of the",
        "frozen planner, or shuffling the mixed target between examples",
        "of the same family, wiring layout, delay and fork position.",
        "",
        "## Does the trained model do better?",
        "",
        "Changes are relative to the ordinary 4,096-episode controller.",
        "Fits counts improvements out of six at each timing. Minimum is",
        "the worst combined change when omitting one body. The last two",
        "columns give changes in planar crashes, cart falls and quad crashes.",
        "Negative means fewer failures. All settings use 8,192 updates.",
        "",
        "| Training | Ordinary | 40 ms | Fits | Combined | Minimum | Failures | With delay |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for k, r in rows.items():
        fields = [
            LABELS[k],
            f"{r['ordinary']:+.5f}",
            f"{r['delayed']:+.5f}",
            f"{r['first']} / {r['second']}",
            f"{(r['ordinary'] + r['delayed']) / 2:+.5f}",
            f"{r['minimum']:+.5f}",
            refinement_choice.failures(r["failures"]),
            refinement_choice.failures(r["delayed_failures"]),
        ]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "The [ordinary rule](selection-protocol.md#which-new-recipes-warrant-an-independent-training-comparison)",
        "requires gains at both timings with at least four of six fits",
        "ahead at each, and a positive minimum. Teaching with replanning",
        "also has to beat the larger short study and both matched controls",
        "on the mean of the two timing conditions.",
        "",
        "## Which comparisons changed?",
        "",
        "Each timing includes 24,576 selected training points across six",
        "fits. Values are mean absolute reward gaps. Changed counts switches",
        "in which command beats zero between the short and mixed comparisons.",
        "",
        "| Extra delay | Future actions | Short | Long | Mixed | Changed |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for delay, source in product((0, 2), ("replan", "random")):
        measures = [row for batch in raw["diagnostics"] for row in batch if row["delay"] == delay]
        count = sum(r[source]["changed"] for r in measures)
        total = sum(r["comparisons"] for r in measures)
        label = "Replan" if source == "replan" else "Random"
        fields = [f"{delay * 20} ms", label, f"{np.mean([r['short'] for r in measures]):.5f}"]
        fields.extend(f"{np.mean([r[source][k] for r in measures]):.5f}" for k in ("long", "mixed"))
        fields.append(f"{count:,} / {total:,} ({count / total:.1%})")
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## Do different futures agree on the better command?",
        "",
        "We checked the training labels after selection. When mixing changed",
        "the preferred action, all three long comparisons agreed on the winner",
        "in fewer than half of those cases. We then held out one of the three",
        "futures, combined the other two with the short comparison, and scored",
        "the decision against the unused future. A mistake costs the reward",
        "gap on that future. Lower is better.",
        "",
        "| Extra delay | Unanimous among changes | Short cost | Mixed cost |",
        "| --- | ---: | ---: | ---: |",
    ]
    for delay in (0, 2):
        samples = [r["replan"] for batch in raw["diagnostics"] for r in batch if r["delay"] == delay]
        changed, agreed = (sum(r[key] for r in samples) for key in ("changed", "agreed_changes"))
        fields = [f"{delay * 20} ms", f"{agreed:,} / {changed:,}"]
        fields.extend(f"{np.mean([r[key] for r in samples]):.5f}" for key in ("held_short", "held_mixed"))
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "The three splits reuse the same generated training states. On these",
        "states mixing measured returns reduced the cost of a wrong choice.",
        "The trained predictor only sees a history and a proposed command.",
        "We used the complete visit scores above to decide what to keep.",
        "",
        "## Where did the scores change?",
        "",
        "The body rows average both timings. The goal rows use ordinary",
        "timing. Every column subtracts the matching two-step reference.",
        "",
        "| Measure | More short episodes | Regression | Preference |",
        "| --- | ---: | ---: | ---: |",
    ]
    names = {**transfer_results.NAMES, "moving": "Moving goal", "moving_benefit": "Moving feedback benefit"}
    for k in control_choice.GUARDS:
        fields = [names[k]]
        for case in ("more", "regression-replan", "preference-replan"):
            r = changes[case]
            score = (r[k] + r["delayed_" + k]) / 2 if k in screen.BODIES else r[k]
            fields.append(f"{score.mean():+.5f}")
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## Cost and limits",
        "",
        "We matched 917,504 simulator commands between each longer setting",
        "and the larger short control. The original costs 229,376. Replanned",
        "futures also need 688,128 extra choices from an existing teacher",
        "per fit, or 13,762,560 scored command proposals. Training that",
        "teacher previously took 8,192 updates of its own. We shared the",
        "same measured futures across both objectives and their shuffles.",
        "Elapsed training time can differ at the same simulator budget.",
        "",
        "The [initial pair check](pair-audit.md) tested which action won with",
        "measured outcomes on histories from fit 460. Here the network must",
        "predict the answer on different histories from random commands.",
        "Its tests cover complete visits with 19 or 21 options per decision.",
        "",
        "[Saved trials](./data/branch-training.json) · [Teaching examples](../../lab/continual/branch_teacher.py) ·",
        "[Training](../../lab/continual/branch_training.py) · [Preference loss](../../lab/continual/branch_objective.py) ·",
        "[Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.loads(study.SOURCE.read_text())
    content = report(raw)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the branch study")
    else:
        OUTPUT.write_text(content)
    print(summarize(raw)[-1])
