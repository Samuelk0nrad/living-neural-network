"""What changed when the training signal followed observations of a fallen body?"""

from itertools import product

import numpy as np

from . import (
    archive,
    coverage,
    coverage_results,
    flight,
    refinement_results,
    statistics,
)
from . import coverage_eval as trials
from .coverage_eval import RECOVERY as PLAN

PAIRS = coverage.ATTACHED


def summarize(data, airborne):
    rows, signals, goals = coverage_results.matched_rows(data, PLAN)
    scores = coverage_results.endpoints(rows, goals)
    per_body = refinement_results.per_body
    old = refinement_results.OLD
    for k, v in rows.items():
        scores[k]["old"] = per_body(v, old)
    changes = {
        k: {m: statistics.effect(values, scores[ref][m]) for m, values in scores[k].items()} for k, ref in PAIRS.items()
    }
    retention = {
        k: {b: statistics.effect(per_body(rows[k], (b,)), per_body(rows[ref], (b,))) for b in old}
        for k, ref in PAIRS.items()
    }
    return {
        "labels": {
            k: {"attached_focus": "Attached Focus", "hover": "Hover at launch"}.get(k, coverage_results.names(k))
            for k in (*PLAN.cases, *PLAN.anchors, "hover")
        },
        "tests": statistics.family({k: v["planar"] for k, v in changes.items()}),
        "changes": changes,
        "retention": retention,
        "below": {k: [b for b, row in bodies.items() if row["low"] <= -0.05] for k, bodies in retention.items()},
        "means": {k: {m: float(v.mean()) for m, v in r.items()} for k, r in scores.items()},
        "guards": statistics.safety(rows, signals, PLAN.learned),
        "panels": coverage_results.panel(rows, data, anchors=PLAN.anchors),
        "flight": refinement_results.flight_table(airborne, PLAN),
    }


def summary():
    native = [trials.read(i, plan=PLAN) for i in coverage.FITS]
    return summarize(
        {k: np.stack([r[k] for r in native]) for k in trials.shapes(plan=PLAN)},
        np.stack([flight.read(i, plan=PLAN)["values"] for i in coverage.FITS]),
    )


def results(s):
    from .tables import estimate, label, number, table

    labels = s["labels"]
    rows = s["means"]

    def contrast(k):
        return labels[k] + " − " + labels[PAIRS[k]]

    def flight_row(k, delay, duration):
        v = s["flight"][k][f"{delay}_{duration}"]
        return (
            labels[k],
            number(v["reward"]),
            f"{v['free']}/{v['visits']}",
            v["events"],
            number(v["first"], 2),
            number(v["rate"], 2),
            number(v["air"], 2),
            number(v["distance"], 3),
            number(v["scored"], 2),
        )

    sections = [
        "# Can the controller learn from the position after a fall?",
        "[Training plan](recovery-design.md) · [Flight measurements](flight-design.md) · [Physical practice](coverage.md)",
        f"**{sum(r['passed'] for r in s['tests'].values())} of two registered comparisons passed.** The change lets a later action teach the network through the sensor readings available before relaunch. Both versions use the same simulator and neural calculation when they act. This test checks whether the derivative helps after 1,024 training updates.",
        "The first two comparisons average 20 seconds of planar reward across 96 visits per delay. The intervals resample paired training blocks and the sign tests adjust across both comparisons. Each Lag run includes ordinary practice and each Focus run uses all its experience on the new mechanics.",
        table(
            "Training change|Reward difference [95% interval]|Improved runs|Adjusted p|Passed",
            [
                (
                    contrast(k),
                    estimate(t, 5),
                    f"{t['positive']}/12",
                    number(t["adjusted"], 6),
                    "Yes" if t["passed"] else "No",
                )
                for k, t in s["tests"].items()
            ],
        ),
        "## Other effects of the same training change",
        table(
            "Comparison|Immediate flight|Delayed flight|Ten other bodies|Reversal",
            [(contrast(k), *(estimate(s["changes"][k][m]) for m in ("now", "late", "old", "reversal"))) for k in PAIRS],
        ),
        table(
            "Controller|Seven main bodies|Immediate flight|Delayed flight|Ten other bodies|Quad|Hidden reversal",
            [
                (labels[k], *(number(rows[k][m]) for m in ("main", "now", "late", "old", "quad", "reversal")))
                for k in PLAN.cases
            ],
        ),
        "## Did the earlier skills survive?",
        "For each recipe we checked all ten other bodies against the same recipe with the derivative stopped. A lower endpoint of −0.05 or less misses the margin. The descriptive intervals do not adjust for multiple comparisons.",
        table(
            "Body|" + "|".join(contrast(k) for k in PAIRS),
            [(label(b), *(estimate(s["retention"][k][b]) for k in PAIRS)) for b in refinement_results.OLD],
        ),
        "## What happened during flight?",
        "Time to first crash includes clear visits capped at the end of the window. Rates use active minutes. Distance to the target is conditional on successful time airborne. Hover aims at the launch point with access to the true state. The expert also knows the goal. The 60-second visits include their first 20 seconds.",
    ]
    for duration, delay in product(flight.WINDOWS, archive.DELAYS):
        sections.extend(
            [
                f"### {duration} seconds with {delay} ms motor delay",
                table(
                    "Controller|Reward|Clear|Crashes|First crash, s|Crashes/min|Active s|Target miss, m|Scored s",
                    [flight_row(k, delay, duration) for k in s["flight"]],
                ),
            ]
        )
    sections.append(
        "These controllers used fresh starts on familiar bodies. The independently sealed test used a separate list of weights."
    )
    return "\n\n".join(sections) + "\n"
