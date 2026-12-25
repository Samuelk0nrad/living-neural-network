"""What does training on late physical states buy, separately from late recurrent states?"""

import numpy as np

from . import capacity, lifetime, lifetime_eval

LABELS = {
    "s64": "Short",
    "hold": "Carry memory",
    "clear": "Carry body",
    "s4096": "Long",
    "exchange": "Exchange memory",
}
PRIMARY = {
    "memory": "Carry memory across practice boundaries",
    "body": "Continue physical and packet history",
    "exchange": "Exchange memory − Short",
}
SECONDARY = {
    "memory_reset": "Carry memory − Short",
    "memory_continue": "Long − Carry body",
    "body_clear": "Carry body − Short",
    "body_keep": "Long − Carry memory",
    "interaction": "Change in memory effect with continuing bodies",
    "specific": "Exchange memory − Carry memory",
}


def effects(scores):
    """Compute each contrast at the training run level before resampling."""
    if set(scores) != set(LABELS) or any(np.shape(a) != (len(lifetime.FITS),) for a in scores.values()):
        raise ValueError("Expected five complete paired training schedules")
    s, h, b, l, x = (np.asarray(scores[k]) for k in ("s64", "hold", "clear", "s4096", "exchange"))
    return {
        "memory": ((h - s) + (l - b)) / 2,
        "body": ((b - s) + (l - h)) / 2,
        "exchange": x - s,
        "memory_reset": h - s,
        "memory_continue": l - b,
        "body_clear": b - s,
        "body_keep": l - h,
        "interaction": (l - b) - (h - s),
        "specific": x - h,
    }


def comparisons(rows):
    def group(group, field):
        return effects({k: rows[k][group][field] for k in LABELS})

    def descriptive(changes):
        return {
            k: {name: v for name, v in t.items() if name not in ("p", "adjusted", "passed")}
            for k, t in capacity._family(changes).items()
        }

    standard = group("main", "blocks")
    return {
        "primary": capacity._family({k: standard[k] for k in PRIMARY}),
        "diagnostics": descriptive({k: standard[k] for k in SECONDARY}),
        "early": descriptive(group("main", "blocks_20")),
        "late": descriptive(group("main", "blocks_late")),
        "extra": descriptive(group("extra", "blocks")),
    }


def summary(duration):
    rows = {k: duration["records"][k] for k in ("s64", "s4096")}
    rows.update(lifetime_eval.records(lifetime.COMPANION))
    return {"records": rows, "tests": comparisons(rows)}


def results(data, transfer):
    from .tables import estimate, number, table

    rows, tests = data["records"], data["tests"]

    def score(k):
        v = rows[k]
        return [
            LABELS[k],
            number(v["main"]["reward"][2]),
            number(v["main"]["reward"][-1]),
            number(v["main"]["late"]),
            number(v["extra"]["reward"][-1]),
            number(v["main"]["calls"][-1]),
            number(v["main"]["per_minute"], 3),
        ]

    def test(k):
        t = tests["primary"][k]
        return [
            PRIMARY[k],
            estimate(t, 5),
            t["positive"],
            t["negative"],
            number(t["adjusted"], 6),
            "Yes" if t["passed"] else "No",
        ]

    parts = [
        "# Which kinds of continuity help?",
        "[Design fixed before fitting](continuity-design.md) · [Lifetime comparison](lifetime.md) · [Memory intervention](history.md) · [Reproduction](reproduce.md)",
        "Short and Long are the same controls used in the lifetime study. This comparison shares their test worlds. Training varies what crosses each 64-tick boundary. Every deployed controller starts from zero and drives without interruptions for 655.36 seconds.",
        table(
            "Practice|First 20 s|Full visit|Last half|Four extra bodies|Request fraction|Crashes/min",
            [score(k) for k in LABELS],
        ),
        "## Planned contrasts",
        "The first two rows average the effect of changing one factor across both levels of the other. The third compares exchanging recurrent states between bodies with ordinary short practice. The three tests share one Holm correction across eight paired training runs.",
        table("Training change|Reward Δ [95% interval]|Wins|Losses|Adjusted p|Passed", [test(k) for k in PRIMARY]),
        "## What the average effects can hide",
        "Physical history includes the motor queue, previous measurements and feedback. The memory effect concerns only the recurrent tensor. Exchange moves the previous tensor between bodies with the same number of sensors and motors. A tensor's older history can eventually revisit a previous row.",
        table(
            "Comparison|Full visit [95% interval]|First 20 s|Last half|Four extra bodies",
            [
                [
                    label,
                    estimate(tests["diagnostics"][k], 5),
                    *(number(tests[group][k]["gain"], 5) for group in ("early", "late", "extra")),
                ]
                for k, label in SECONDARY.items()
            ],
        ),
        "## Transfer and training measurements",
        "External task rewards are eight-second averages, weighted equally per task. The fraction clipped and mean multiplier refer to the global gradient limit before each optimizer step. These outcomes are descriptive.",
        table(
            "Practice|14 tasks|6 larger tasks|Fraction clipped|Mean multiplier",
            [
                [
                    label,
                    *(number(transfer[s]["records"][k]["mean"], 5) for s in ("standard", "large")),
                    number(rows[k]["clip"]["frequency"]),
                    number(rows[k]["clip"]["multiplier"]),
                ]
                for k, label in LABELS.items()
            ],
        ),
    ]
    return "\n\n".join(parts) + "\n"
