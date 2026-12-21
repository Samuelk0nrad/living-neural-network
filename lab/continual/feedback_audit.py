"""On the measured development paths, check whether longer memory was used at useful times."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    adaptive_check,
    adaptive_reward,
    command_interval,
    context_learning,
    control_selection,
    demo,
    latency_selection,
    planning_check,
    ring,
    scale_current,
    selection,
    timed_goals,
)
from .context import ContextAgent
from .run import arguments, run

TICKS = 4
WARMUP = 18
NATIVE_STEPS = command_interval.DURATION // TICKS
CUT = timed_goals.CUT // TICKS
GOALS = ("center", "ring", "reversal", "moving")
METHODS = ("short", "long", "equal", "shuffled", "adaptive")
SOURCE = adaptive_check.SOURCE.with_name("feedback-audit.json")


def schedules():
    for init in selection.INITS:
        for seed in latency_selection.seeds(init):
            yield from ((init, seed, f, k) for f, k in product(ring.FAMILIES, GOALS[:3]))
            yield init, seed, planning_check.HOLDOUT, "moving"


def statistics(rows):
    """Mean squared errors. Shuffling reuses the same weights in expectation, within the visit."""
    short, long, weight = np.asarray(rows).T
    difference = long - short
    permuted = (
        (short**2).mean()
        + 2 * weight.mean() * (short * difference).mean()
        + (weight**2).mean() * (difference**2).mean()
    )
    return {
        "n": len(weight),
        "weight": float(weight.mean()),
        "short": float((short**2).mean()),
        "long": float((long**2).mean()),
        "equal": float(((short + long) ** 2).mean() / 4),
        "shuffled": float(permuted),
        "adaptive": float(((short + weight * difference) ** 2).mean()),
    }


def environment(seed, family, goal):
    if goal == "moving":
        if family != planning_check.HOLDOUT:
            raise ValueError("Unexpected moving family")
        body = planning_check.Moving(seed, feedback=True)
        body.targets = timed_goals._targets(seed)
    elif goal == "reversal":
        body = timed_goals._Reversal(family, seed)
    else:
        body = ring.RingTrial(family, seed, goal)
    body.world.ticks = 1
    return body


def audit(net, body, seed):
    """Keep the live choices fixed. Evaluate all estimates before adding the next outcome."""
    agent = ContextAgent(net, "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    if net.reward_window != WARMUP or net.history != 8 or net.window != 16:
        raise ValueError("Use the selected reward estimator")
    held = timed_goals._Held(body)
    fit = context_learning.CalibratedProbe.adjust
    rows = []
    for t, menu in enumerate(command_interval.proposals(seed, body.motors, TICKS, "budget")):
        command = agent.choose(before, control_selection.transform(menu, "radius-square"), horizon=2, reward=True)
        if t >= WARMUP:
            weight = net.last_mix
            estimates = [fit(net, agent.memory[-k:], agent.past) for k in (8, 16)]
        reward = held.step(command, ticks=TICKS)
        after = np.append(body.observation, reward)
        if t >= WARMUP:
            # Give both estimates identical realized sensors to isolate reward fit from errors in motion.
            errors = [float(net.score(after[None, :-1], f)[0] - reward) for f in estimates]
            rows.append((*errors, weight))
        agent.observe(command, after - before, before=before)
        before = after
    return rows


def measure(init, seed, family, goal, archives):
    model = demo.load(archives / f"ends-4-{init}.npz", centered=True)
    net = adaptive_reward.configure(model, adaptive_check.CHOSEN)
    body = environment(seed, family, goal)
    errors = audit(net, body, seed)
    row = {"init": init, "seed": seed, "family": family, "goal": goal, "full": statistics(errors)}
    if goal == "moving":
        late = np.mean(body.actual[timed_goals.CUT :])
    elif goal == "reversal":
        late = np.mean(body.body.scores[timed_goals.CUT :])
        i = CUT - WARMUP
        row["transition"] = statistics(errors[i : i + 16])
    else:
        late = ring.scores(np.asarray(body.readings))[goal]["late"]
    return {**row, "late": float(late)}


def summarize(data):
    runs = data["runs"]
    if (
        data["setting"] != adaptive_check.CHOSEN
        or data["warmup"] != WARMUP
        or [(r["init"], r["seed"], r["family"], r["goal"]) for r in runs] != list(schedules())
    ):
        raise ValueError("Unexpected audit design")
    reference = json.loads(adaptive_reward.SOURCE.read_text())
    scores = {}
    for record in reference["runs"]:
        if record["case"] != adaptive_check.CHOSEN:
            continue
        i = record["init"]
        for g in record["goals"]:
            for goal in GOALS[:3]:
                scores[i, g["seed"], g["family"], goal] = g[goal]
        for g in record["moving"]:
            scores[i, g["seed"], planning_check.HOLDOUT, "moving"] = g["score"]
    for row in runs:
        if row["late"] != scores[row["init"], row["seed"], row["family"], row["goal"]]:
            raise ValueError("Live controller did not reproduce its original visit")
    output = {}
    for goal in (*GOALS, "transition"):
        transition = goal == "transition"
        rows = [
            r["transition" if transition else "full"] for r in runs if r["goal"] == ("reversal" if transition else goal)
        ]
        count = 16 if transition else NATIVE_STEPS - WARMUP
        if any(
            row["n"] != count
            or not 0 <= row["weight"] <= 1
            or not all(np.isfinite(row[k]) and row[k] >= 0 for k in METHODS)
            for row in rows
        ):
            raise ValueError("Unexpected reward error")
        output[goal] = {
            "n": len(rows) * count,
            "visits": len(rows),
            "weight": float(np.mean([r["weight"] for r in rows])),
            "wins": sum(r["adaptive"] < r["shuffled"] for r in rows),
            **{name: float(np.sqrt(np.mean([r[name] for r in rows]))) for name in METHODS},
        }
    return output


def table(results):
    labels = {
        "center": "Center",
        "ring": "Ring",
        "reversal": "Reversal",
        "moving": "Moving",
        "transition": "After reversal",
    }
    lines = [
        "| Goal | Outcomes | Long share | 8 | 16 | Half | Shuffled | Adaptive | Visits ahead |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, row in results.items():
        fields = [labels[key], f"{row['n']:,}", f"{row['weight']:.1%}"]
        fields.extend(f"{row[name]:.4f}" for name in METHODS)
        lines.append("| " + " | ".join(fields) + f" | {row['wins']}/{row['visits']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=scale_current.REFERENCE)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args, [(*job, args.archives) for job in schedules()], measure, setting=adaptive_check.CHOSEN, warmup=WARMUP)
    print(table(summarize(json.loads(args.output.read_text()))))
