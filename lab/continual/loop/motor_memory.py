"""One prespecified six-block replication. All other contrasts describe existing visits."""

import numpy as np

from ..adaptation import results as paired
from . import archive, guards, preference, streaming
from . import coverage_eval as trials

BODIES = guards.motor_switch.BODIES
WINDOWS = ("10-12", "10-20")
HALVES = {"discovery": slice(0, 6), "replication": slice(6, 12), "all": slice(None)}
PLANS = (trials.PLAN, trials.REFINEMENT, trials.RECOVERY, trials.BATCHING, trials.CHANGING)
NAMES = {
    "coverage": "Physical practice",
    "refinement": "Refinements",
    "recovery": "Learning from falls",
    "batching": "Order and restart",
    "changing": "Changing motor effects",
}


def interval(values, *, confirm=False):
    """Treat the independently trained fit as the unit, averaging its eight matched starts."""
    x = np.asarray(values)
    if x.shape not in ((6,), (12,)) or not np.isfinite(x).all():
        raise ValueError("Expected one finite value per training block")
    if confirm and x.size != 6:
        raise ValueError("Only six unexamined blocks enter the replication")
    index = paired.resample(x, seed=619225)
    low, high = np.quantile(x[index].mean(1), [0.025, 0.975])
    plus, minus = int((x > 0).sum()), int((x < 0).sum())
    result = {
        "gain": float(x.mean()),
        "low": float(low),
        "high": float(high),
        "positive": plus,
        "negative": minus,
        "blocks": x.tolist(),
    }
    if confirm:
        p = paired.sign_test(plus, minus)
        result.update(p=p, passed=p < 0.05)
    return result


def signals(data, plan):
    if (
        trials.FITS != tuple(range(1240, 1252))
        or tuple(BODIES) != ("arm", "tracker", "rover")
        or guards.SWITCH != ("early", "late", "steady_early", "steady_late")
        or preference.WINDOWS != ("before", "first_two", "last_ten")
        or preference.FEEDBACK[0] != "true"
        or tuple(archive.BODIES[: len(streaming.MAIN)]) != tuple(streaming.MAIN)
    ):
        raise ValueError("The order of fits or physical measurements changed")
    shapes = trials.shapes(plan)
    for k in ("values", "lag", "switch", "reversal"):
        v = data[k]
        if v.shape != (len(trials.FITS), *shapes[k]) or not np.isfinite(v).all():
            raise ValueError("Expected every paired physical start")
    flipped = data["switch"].mean(2)
    goals = data["reversal"][..., 0, :].mean((2, 3))
    steady = data["values"][
        :, :, : len(streaming.MAIN), archive.DELAYS.index(0), :, archive.RESULTS.index("late")
    ].mean((2, 3))
    delayed = data["lag"][:, :, :, guards.SCENARIOS.index("change"), :, guards.LAG.index("late")].mean((2, 3))
    output = {}
    for j, k in enumerate(plan.cases):
        output[k] = {}
        for b, body in enumerate(BODIES):
            for w, period in enumerate(WINDOWS):
                changed, regular = flipped[:, j, b, w], flipped[:, j, b, w + 2]
                output[k][body + "_" + period] = {"steady": regular, "switched": changed, "cost": regular - changed}
        output[k]["boundaries"] = {
            "goal_before": goals[:, j, 0],
            "goal_two": goals[:, j, 1],
            "goal_ten": goals[:, j, 2],
            "goal_drop": goals[:, j, 0] - goals[:, j, 2],
            "ordinary": steady[:, j],
            "delayed": delayed[:, j],
            "lag_cost": steady[:, j] - delayed[:, j],
        }
    return output


def summarize(data, plan=trials.PLAN):
    records = signals(data, plan)
    parts = HALVES if plan == trials.PLAN else {"all": HALVES["all"]}
    study = {}
    for portion, group in parts.items():
        means = {
            k: {item: {key: float(v[group].mean()) for key, v in row.items()} for item, row in report.items()}
            for k, report in records.items()
        }
        changes = {}
        pairs = [(k, "parent") for k in plan.cases if k != "parent"]
        if plan == trials.PLAN:
            pairs += [("continuous", "clear"), ("continuous", "fresh"), ("lag", "continuous")]
        for a, b in pairs:
            changes[a + "-" + b] = {
                item: {
                    key: interval(
                        (x - records[b][item][key])[group],
                        confirm=(portion, a, b, item, key)
                        == ("replication", "continuous", "clear", "tracker_10-12", "cost"),
                    )
                    for key, x in report.items()
                }
                for item, report in records[a].items()
            }
        study[portion] = {"fits": trials.FITS[group], "means": means, "changes": changes}
    return study


def read(plan):
    data = [trials.read(i, plan) for i in trials.FITS]
    return {k: np.stack([b[k] for b in data]) for k in ("switch", "values", "reversal", "lag")}


def summary():
    return {p.name: summarize(read(p), p) for p in PLANS}


def results(study):
    from .tables import estimate, label, number, table

    def name(k):
        return "Long Changing" if k == "parent" else label(k)

    def main_row(key):
        half = study["coverage"][key]
        d = half["changes"]["continuous-clear"]["tracker_10-12"]
        x = d["cost"]
        return (
            f"{half['fits'][0]}–{half['fits'][-1]}",
            estimate(d["steady"]),
            estimate(d["switched"]),
            estimate(x),
            f"{x['positive']}/{len(half['fits'])}",
            number(x.get("p"), 6),
        )

    test = study["coverage"]["replication"]["changes"]["continuous-clear"]["tracker_10-12"]["cost"]
    verdict = (
        "The tracker prediction replicated."
        if test["passed"]
        else "The tracker prediction did not pass the six-run replication."
    )
    parts = [
        "# What happened when motor effects reversed?",
        "[One registered prediction](motor-memory-design.md) · [Intervention on memory](wiring-reset-design.md) · [Flight practice](coverage-design.md)",
        "The original prediction uses the CPU schedules. Follow-up panels have their own [matched GPU controls](device-design.md).",
        (
            f"**{verdict}** During seconds 10–12 the cost difference was positive in {test['positive']} of the six new blocks. "
            "Cost means reward on unchanged motors minus reward with both signs reversed. Larger positive values indicate more disruption. We measured the same starting states and no extra motor delay."
        ),
        "Continuous carries recurrent state between four successive practice windows. Clear zeros only that tensor at the three boundaries. Both keep the same physical world and train with truncated gradients. Every policy retains its neural state throughout this test.",
        table(
            "Fits|Steady difference|Reversed difference|Cost difference [95% interval]|Higher cost|One-sided p",
            [main_row(k) for k in HALVES],
        ),
        "Each difference subtracts Clear from Continuous. The sign test uses only the second six training blocks, discarding exact ties. The other intervals are descriptive. Resampling paired training blocks cannot compensate for having only six independent units. Each block contains eight starts.",
        table(
            "Fit|Steady difference|Reversed difference|Cost difference",
            [
                [
                    i,
                    *(
                        number(
                            study["coverage"]["all"]["changes"]["continuous-clear"]["tracker_10-12"][k]["blocks"][j], 6
                        )
                        for k in ("steady", "switched", "cost")
                    ),
                ]
                for j, i in enumerate(trials.FITS)
            ],
        ),
        "## Where else do the scores change?",
        "The tables use all twelve fits per panel. Seconds 10–20 include seconds 10–12. For hidden goals we compare reward before the reversal with the next two seconds and with the full next ten seconds. These stages can differ even without a reversal. For a new 60 ms delay we compare the second ten seconds with a matched undelayed drive on the seven main bodies. The tasks use different reward functions. A small cost can hide poor unchanged performance.",
        "These checks reuse the same networks in multiple panels. Only the six-run prediction above uses a significance test. Scores on other bodies and both boundary checks are descriptive.",
    ]
    for panel, split in study.items():
        means = split["all"]["means"]
        parts += ["## " + NAMES[panel]]
        for period in WINDOWS:
            parts.extend(
                [
                    f"### Seconds {period.replace('-', '–')}",
                    table(
                        "Method|"
                        + "|".join(f"{label(b)} {term}" for b in BODIES for term in ("steady", "reversed", "cost")),
                        [
                            (
                                name(k),
                                *(
                                    number(row[b + "_" + period][term])
                                    for b in BODIES
                                    for term in ("steady", "switched", "cost")
                                ),
                            )
                            for k, row in means.items()
                        ],
                    ),
                ]
            )
        parts.extend(
            [
                "### Hidden goal and additional delay",
                table(
                    "Method|Goal before|Goal 10–12 s|Goal 10–20 s|Goal drop|No delay|New delay|Delay cost",
                    [(name(k), *map(number, row["boundaries"].values())) for k, row in means.items()],
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"
