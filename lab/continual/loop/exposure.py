"""More time in each world, with and without gradients across training boundaries."""

from dataclasses import replace

import numpy as np

from . import capacity, cohort, continuation, policy

FITS = capacity.FITS
TRAIN = ("brief", "cut", "continuous")
CASES = (*continuation.ORIGINAL, *TRAIN)
LABELS = ("Longer", "Wider + longer", "Short visits", "Long visits, cut", "Long visits, full")
CONTRASTS = {
    "age": ("cut", "brief"),
    "together": ("continuous", "brief"),
    "gradient": ("continuous", "cut"),
    "parent": ("continuous", "expanded"),
    "smaller": ("continuous", "longer"),
}


def schedule(case, i):
    if case not in CASES or i not in FITS:
        raise ValueError("Unregistered length continuation")
    if case in continuation.ORIGINAL:
        return capacity.schedule(case, i, "online")
    base = capacity.schedule("expanded", i, "online")
    return replace(
        base,
        stream=1210000 + i,
        updates=1536,
        lr=base.lr / 4,
        batch=80 if case == "brief" else 20,
        steps=64 if case == "brief" else 256,
        clock="chunk64" if case == "cut" else "online",
    )


study = continuation.Study(cohort.FOLDER / "exposure", 1190000, "online", TRAIN, schedule, record_clipping=True)


def comparisons(records):
    scores = {k: capacity._scores(records[k], "requested") for k in CASES}
    return capacity._family({name: scores[a] - scores[b] for name, (a, b) in CONTRASTS.items()})


def summary():
    data = study.summary(comparisons)
    data["clipping"] = {}
    for k in TRAIN:
        rows = np.stack([policy.load(study.path(k, i))[1]["history"] for i in FITS])
        # All three reporting intervals are equally long.
        data["clipping"][k] = dict(
            zip(("norm", "fraction", "scale"), rows[:, :, -3:].mean((0, 1)).tolist(), strict=True)
        )
    return data


def results(study):
    from .tables import estimate, number, table

    tests = study["tests"]
    labels = dict(zip(CASES, LABELS, strict=True))
    text = [
        "# What does a longer life during training teach the network?",
        "[Training plan](exposure-design.md) · [Generated worlds](practice-length.md) · [Rate and delivery](refit.md) · [Scaling](scaling.md)",
        f"**{sum(v['passed'] for v in tests.values())} of 5 planned tests passed.** We continued the same wide weights for 1,536 updates. All three continuations used 7,864,320 simulated steps. Short visits lasted 2.56 seconds. Both longer versions lasted 10.24 seconds. The cut version preserved the physical and recurrent state but stopped the gradient every 2.56 seconds. The two original files received no extra training.",
        "## Requested physical reward on seven main bodies",
        table(
            "Paired change|Difference [95% interval]|Improved runs|Adjusted p|Cleared criteria",
            [
                [
                    f"{labels[a]} − {labels[b]}",
                    estimate(tests[k], 5),
                    f"{tests[k]['positive']}/8",
                    number(tests[k]["adjusted"], 6),
                    "yes" if tests[k]["passed"] else "no",
                ]
                for k, (a, b) in CONTRASTS.items()
            ],
        ),
        "Long visits, full vs cut varies the derivative window on matched training draws. Comparing either to short visits also changes the number of initial worlds and event timing. Differences relative to the original files include extra training. Results on other bodies and reading schedules are descriptive.",
        "## How often did the global limit reduce the gradients?",
        table(
            "Training|Mean norm before clipping|Fraction clipped|Mean multiplier",
            [[labels[k], *(number(study["clipping"][k][m], 5) for m in ("norm", "fraction", "scale"))] for k in TRAIN],
        ),
        "The global limit is 0.5 in all three treatments. The multiplier includes steps left at one. This describes the gradient supplied to AdamW. The optimizer keeps moments, so a smaller multiplier need not imply a proportionally smaller weight update. The separate clamps inside the recurrent computation are unchanged. The long gradient paths include both body and controller dynamics.",
    ]
    return "\n\n".join(text) + "\n\n" + continuation.details(study, labels)


if __name__ == "__main__":
    study.run(__doc__)
