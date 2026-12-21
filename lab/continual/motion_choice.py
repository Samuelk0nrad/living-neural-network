"""Audit motor variations and apply the locked selection rule to the paired motion loss."""

import argparse
import json
from itertools import product

from . import (
    control_choice,
    latency_selection,
    motion_study,
    ring,
    screen,
    selection,
    transfer_results,
)

FOLDER = transfer_results.FOLDER
SOURCE = FOLDER / "data/motion-selection.json"
GEOMETRY = FOLDER / "data/motor-geometry.json"
PILOT = FOLDER / "data/motion-development.json"
DRAWS = tuple(motion_study.RELATIVE)


def scores(raw, *, cases=DRAWS, pilot=False):
    inits = screen.INITS if pilot else selection.INITS
    if (
        tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or tuple(raw["inits"]) != inits
        or raw["lives"] != (screen.LIVES if pilot else selection.LIVES)
        or raw["calibration"] != "p0.001"
        or raw["proposals"] != "radius-square"
        or raw["ticks"] != 4
        or tuple(raw["cases"]) != cases
        or any(r["updates"] != 8192 for r in raw["runs"])
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(cases, inits))
    ):
        raise ValueError("Unexpected motion study")
    return control_choice.summarize_runs(
        raw["runs"], dict.fromkeys(cases, 4), screen.seeds if pilot else latency_selection.seeds
    )


def decide(values):
    base = values["base"]
    ranking, rows = {}, {}
    for k, v in values.items():
        gains = {name: outcomes - base[name] for name, outcomes in v.items()}
        a, b = gains["main"], gains["delayed"]
        row = rows[k] = {
            "ordinary": float(a.mean()),
            "delayed": float(b.mean()),
            "fits": int((a + b > 0).sum()),
            "rover": float(gains["rover"].mean()),
            "ordinary_failures": gains["trials_failures"].tolist(),
            "delayed_failures": gains["delayed_failures"].tolist(),
            "losses": [n for n in control_choice.GUARDS if gains[n].mean() < 0 and (gains[n] < 0).sum() >= 5],
        }
        floor = min(row["ordinary"], row["delayed"])
        if floor > 0 and row["fits"] >= 4:
            ranking[k] = (len(row["losses"]), sum(x > 0 for x in row["ordinary_failures"]), -floor)
    return min(ranking, key=ranking.get) if ranking else None, rows


def table(values, pilot=True):
    _, rows = decide(values)
    lines = [
        "| Setting | Ordinary | 40 ms | Paired fits | Rover | Failures | Delayed failures |"
        + ("" if pilot else " Consistent losses |"),
        "| --- | ---: | ---: | ---: | ---: | --- | --- |" + ("" if pilot else " --- |"),
    ]
    n = len(values["base"]["main"])
    for k, row in rows.items():

        def changes(field, r=row):
            return " / ".join(f"{d:+d}" for d in r[field + "_failures"])

        line = (
            f"| {k} | {row['ordinary']:+.4f} | {row['delayed']:+.4f} | {row['fits']}/{n} | "
            f"{row['rover']:+.4f} | {changes('ordinary')} | {changes('delayed')} |"
        )
        if not pilot:
            line += " " + (", ".join(row["losses"]) or "none") + " |"
        lines.append(line)
    return lines


def report():
    geometry = scores(json.loads(GEOMETRY.read_text()), cases=motion_study.GEOMETRY, pilot=True)
    pilot = scores(json.loads(PILOT.read_text()), pilot=True)
    selection_values = scores(json.loads(SOURCE.read_text()))
    chosen, _ = decide(selection_values)
    lines = [
        "# Can we improve predicted movement?",
        "",
        f"Selected **{chosen or 'none'}** by the [rule](motion-protocol.md) committed at `c1762d2`.",
        "All scores are changes against the same 80 ms controller in that group.",
        "The ordinary and delayed means each cover seven bodies with equal weight.",
        "Fits count positive changes averaged over the two timings. Rover reports",
        "the ordinary change. Failure counts are changes in planar crashes, cart",
        "falls and quad crashes. A positive failure change is worse.",
        "",
        "## Motor physics on three development fits",
        "",
        "We started with the four usual generated families. In separate variants",
        "we varied motor directions independently, weakened a random axis by",
        "70–100%, rotated the directions with position, increased drag or cut",
        "the available force to 15–65%. The mixed generator draws uniformly",
        "between these and unchanged physics. All share the same initial conditions,",
        "command draws, length, goal procedure, delays and paired loss. The actual",
        "trajectories change, so the achieved goals and goal-relative histories",
        "can differ too. Only the loss variants below keep all training rows fixed.",
        "[Motor trials](./data/motor-geometry.json)",
        "",
        *table(geometry),
        "",
        "## Extra loss on three development fits",
        "",
        "Keep the original physics. Try the three ways to weight differences in",
        "movement. The number in each setting is the coefficient. All models",
        "use 8,192 parameter updates and the same two-step planner. Quiet and",
        "small also change the average strength of the training signal. Equal",
        "coefficients therefore cannot isolate the effect of weighting alone.",
        "[Development trials](./data/motion-development.json)",
        "",
        *table(pilot),
        "",
        "## Extra loss on six selection fits",
        "",
        "Repeat the full grid on the six selection fits. A loss needs both a",
        "negative mean and five or more negative fit differences to count.",
        "These visits informed selection and cannot confirm the method.",
        "[Selection trials](./data/motion-selection.json)",
        "",
        *table(selection_values, False),
        "",
        "## Goals on the selection fits",
        "",
        "Here the scores are absolute. Benefit subtracts performance with the",
        "original center feedback. Reversal and moving goals use the final ten seconds.",
        "",
        "| Setting | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in selection_values.items():
        cells = [
            f"{stats[k].mean():+.4f}" for k in ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        ]
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = FOLDER / "motion-choice.md"
    content = report()
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the motion report")
    else:
        output.write_text(content)
    print(content)
