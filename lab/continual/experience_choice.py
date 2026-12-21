"""Evaluate nine changes to the experience used by the shared two-step predictor."""

import argparse

from . import disturbance_training, refinement_choice, reward_shape, second_action

OUTPUT = refinement_choice.FOLDER / "experience-choice.md"
STUDIES = {
    "disturbance-training": (disturbance_training.CASES, "base", "disturbance.md"),
    "reward-shape": (reward_shape.CASES, "base", "reward-shape.md"),
    "second-action": (second_action.CASES, "base", "second-action.md"),
}


def load():
    return refinement_choice.load(STUDIES)


def report(rows):
    selected = refinement_choice.select(rows)
    outcome = (
        f"Nominate {selected[1]} from {selected[0]} for a fresh test."
        if selected
        else "No setting qualified for a fresh training comparison."
    )
    lines = [
        "# Can we improve the two-step predictor by changing its training examples?",
        "",
        f"**{outcome}** We tested {len(rows)} settings across three experiments.",
        "The [rule](experience-protocol.md) was fixed at `447f498` before",
        "scoring. We used the [same selection code](../../lab/continual/refinement_choice.py)",
        "as in the [earlier comparison](refinements.md). Each reference",
        "reproduced the previous 80 ms controller on every development trial.",
        "",
        "These experiments change the simulated motion, the way a goal",
        "is scored or what happens after the first command. All still use",
        "4,058 weights and two predictions, with 8,192 updates per fit.",
        "All have the same control and calibration rules at evaluation.",
        "There is no new runtime information or physics in the learner.",
        "",
        "## How to read the tables",
        "",
        "The first two numbers are changes in mean reward with ordinary",
        "and delayed motors. Fits counts improvements among six paired",
        "training runs for those two conditions. Minimum drops one body",
        "at a time, then shows the worst change across the remaining six",
        "and both timings. Failure changes list planar crashes, cart falls",
        "and quad crashes. Negative is fewer failures. Losses counts",
        "ordinary scores lower on average and in at least five pairs.",
        "",
        "Each setting has 168 visits per timing across the same seven",
        "bodies, with four starts per fit. These starts and six training",
        "seeds have been used for many comparisons. A new experiment",
        "needs independent starts and weights to establish whether a",
        "change holds up.",
    ]
    lines.extend(refinement_choice.tables(rows, STUDIES))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records = load()
    text = report(records)
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Training examples comparison is out of date")
    else:
        OUTPUT.write_text(text)
    print(refinement_choice.select(records))
