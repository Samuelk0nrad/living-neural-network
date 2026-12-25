"""Change the final training rate and sensor delivery while preserving the wide parent."""

from dataclasses import replace

from . import capacity, cohort, continuation

ROOT = cohort.FOLDER / "refit"
FITS = capacity.FITS
ORIGINAL = continuation.ORIGINAL
TRAIN = ("half", "reliable", "both")
CASES = (*ORIGINAL, *TRAIN)
LABELS = ("Longer", "Wider + longer", "Half rate", "Reliable readings", "Both")
TESTS = {
    "half": "Half rate − Wider + longer",
    "reliable": "Reliable readings − Wider + longer",
    "both": "Both − Wider + longer",
    "smaller": "Both − Longer",
    "interaction": "Change in the effect of halving the rate with reliable delivery",
}


def schedule(case, i):
    if case not in CASES or i not in FITS:
        raise ValueError("Unregistered online training condition")
    cfg = capacity.schedule(case if case in ORIGINAL else "expanded", i, "online")
    return replace(
        cfg,
        lr=cfg.lr / 2 if case in ("half", "both") else cfg.lr,
        availability=1.0 if case in ("reliable", "both") else cfg.availability,
    )


study = continuation.Study(ROOT, 1180000, "goals", TRAIN, schedule)


def comparisons(records):
    # Compute both halving effects on each fit before any resampling.
    scores = {k: capacity._scores(records[k], "requested") for k in CASES}
    changes = {k: scores[k] - scores["expanded"] for k in TRAIN}
    changes["smaller"] = scores["both"] - scores["longer"]
    changes["interaction"] = (scores["both"] - scores["reliable"]) - changes["half"]
    return capacity._family(changes)


def summary():
    return study.summary(comparisons)


def results(study):
    from .tables import estimate, number, table

    tests = study["tests"]
    labels = dict(zip(CASES, LABELS, strict=True))
    text = [
        "# Can training settings explain the gap at larger width?",
        "[Follow-up design](refit-design.md) · [Reading schedules](cadence.md) · [Scaling comparison](scaling.md)",
        (
            f"**{sum(v['passed'] for v in tests.values())} of 5 planned tests passed.** The wide controllers share their goal-trained file within each fit. "
            "Each completed the same 12,288 online updates. Half rate lowers the initial learning rate from 0.0007 to 0.00035. "
            "Reliable readings delivers every requested packet during training instead of 80%. All requests are granted at evaluation."
        ),
        "## Requested readings on the seven main bodies",
        table(
            "Paired change|Reward difference [95% interval]|Improved runs|Adjusted p|Cleared criteria",
            [
                [
                    name,
                    estimate(tests[k], 5),
                    f"{tests[k]['positive']}/8",
                    number(tests[k]["adjusted"], 6),
                    "yes" if tests[k]["passed"] else "no",
                ]
                for k, name in TESTS.items()
            ],
        ),
        (
            "The last row subtracts the effect of halving the rate under 80% delivery from the effect with reliable delivery. "
            "All intervals resample paired training runs. Earlier results with six of these eight wide parents motivated this investigation. "
            "The simulator starts are new. No comparison selects a controller for live use."
        ),
    ]
    return "\n\n".join(text) + "\n\n" + continuation.details(study, labels)


if __name__ == "__main__":
    study.run(__doc__)
