"""Repeat fixed-file qualification after longer training and occasional hidden goal changes."""

import argparse

import numpy as np

from . import archive, cohort, duration, installed, statistics

ROOT = cohort.FOLDER / "duration-fixed"
FILE = ROOT / "visits.npz"
STARTS = np.arange(1090000, 1090096).reshape(12, 8)
PRESETS = {
    **{k: installed.PRESETS[k] for k in (*installed.CONTROLS, "mixed")},
    "long": "r12-long",
    "long_mixed": "r12-long-mixed",
}
CANDIDATE = "long_mixed"


def direct_file(case, agent):
    """Verify the training ancestry and the arrays the viewer actually loaded."""
    if case in ("mixed", "changing"):
        return installed.direct_file(case, agent)
    net = duration.model(case, 1240)
    loaded = agent.model
    settings = ("attention", "change", "time_feature", "query")
    if any(getattr(net, k) != getattr(loaded, k) for k in settings) or any(
        not np.array_equal(a, b) for a, b in zip(net.arrays, loaded.arrays, strict=True)
    ):
        raise ValueError(f"Viewer weights differ from the nominated {case} file")
    return 1240, archive.digest(duration.path(case, 1240))


STUDY = installed.Comparison(FILE, STARTS, PRESETS, direct_file)


def validate():
    return installed.validate(STUDY)


def summary(study=STUDY, *, candidate=CANDIDATE):
    return fixed_comparisons(study, *installed.read(study), candidate=candidate)


def fixed_comparisons(study, data, rows, signals, *, candidate):
    if candidate not in study.new:
        raise ValueError("The nominated file must be one of the direct controllers")
    result = installed.summarize(study, data, rows, signals)
    result["candidate"] = candidate
    result["passed"] = result["both"][candidate]
    result["descriptive"] = {
        ref: {
            "ordinary": statistics.effect(statistics.endpoint(rows[candidate]), statistics.endpoint(rows[ref])),
            "reversal": statistics.effect(signals[candidate]["reversal"], signals[ref]["reversal"]),
        }
        for ref in study.new
        if ref != candidate
    }
    return result


def results(study):
    return report(
        study,
        STUDY,
        title="# Does the longer-trained file pass the live comparison?",
        links="[Study and criteria](duration-fixed-design.md) · [Independent fits](duration.md) · [Original fixed files](installed.md)",
        history="Long supplied the starting weights of Long Mixed. Mixed came from a different training seed.",
    )


def report(study, comparison, *, title, links, history, finding=None):
    from .tables import estimate, label, number, table

    def name(k):
        return k.replace("_", " ").title() if k.startswith("long_") else label(k)

    def yes(passed):
        return "yes" if passed else "no"

    def losses(keys):
        return ", ".join("Long lag" if k == "long" else label(k) for k in keys) or "—"

    candidate = study["candidate"]
    outcome = "passed" if study["passed"] else "did not pass"
    records = study["records"]
    sections = [
        title,
        links,
        f"**{name(candidate)} {outcome} the fixed-file test.** It was the only nominated file. Each row represents one trained controller tested on the same 96 new starts. The twelve groups measure variation across starts. A separate experiment checks variation across trained networks.",
        *([finding] if finding else []),
        table(
            "Controller|Viewer key|Seed|Mean|0 ms|40 ms|Additional bodies|Goal reversed|Cleared both references",
            (
                (
                    name(k),
                    f"`{study['identities'][k]['model']}`",
                    study["identities"][k]["seed"],
                    number(v["mean"]),
                    *map(number, v["margins"]),
                    number(v["transfer"]),
                    number(study["means"][k]["reversal"]),
                    yes(study["both"][k]) if k in comparison.new else "reference",
                )
                for k, v in records.items()
            ),
        ),
        "Mean combines seven primary bodies at both motor delays. Four additional bodies contribute to the transfer score and protected tests. Goal reversed averages the final ten seconds of the hidden-goal test.",
        "## What changed relative to the earlier files?",
        f"These descriptive contrasts do not affect qualification. {history} The intervals resample paired groups of starts.",
        table(
            f"{name(candidate)} minus|Ordinary [95% interval]|Improved groups|Reversal [95% interval]|Improved groups",
            (
                (
                    name(ref),
                    *(
                        v
                        for row in (pair["ordinary"], pair["reversal"])
                        for v in (estimate(row, 5), f"{row['positive']}/12")
                    ),
                )
                for ref, pair in study["descriptive"].items()
            ),
        ),
        "## Qualification against both references",
        "The primary test adjusts for the "
        + ("six" if len(comparison.tests) == 6 else str(len(comparison.tests)))
        + " comparisons together. Each also needs consistent gains at both delays, no additional ordinary failures on any counted body and no consistent losses among the 21 protected outcomes.",
        table(
            "Difference|Mean [95% interval]|Improved groups|Adjusted p|Primary|0 ms|40 ms|Protected losses|More failures|Guards",
            (
                (
                    f"{name(case)} − {name(ref)}",
                    estimate(test, 5),
                    f"{test['positive']}/12",
                    number(test["adjusted"], 6),
                    yes(test["passed"]),
                    yes(d["main"]),
                    yes(d["delayed"]),
                    losses(d["losses"]),
                    losses(d["increased"]),
                    yes(d["passed"]),
                )
                for key, (case, ref) in comparison.tests.items()
                for test, d in [(study["tests"][key], study["guards"][key]["decision"])]
            ),
        ),
        "## Counts of failures",
        "Each entry gives ordinary failures followed by failures with a 40 ms motor delay.",
        table(
            "Controller|" + "|".join(label(body) for body in records["rank"]["ordinary"]),
            (
                (
                    name(k),
                    *(f"{v['ordinary'][body]} / {v['delayed_failures'][body]}" for body in records["rank"]["ordinary"]),
                )
                for k, v in records.items()
            ),
        ),
        "## Protected outcomes",
        "Each contrast shows the mean change and the number of groups with a lower score. The lag lasting the entire visit appears as Long lag.",
    ]
    for case in comparison.new:
        sections += [
            f"### {name(case)}",
            table(
                "Outcome|Mean|Versus Fit 460|Losses|Versus Rank|Losses",
                (
                    (
                        "Long lag" if metric == "long" else label(metric),
                        number(study["means"][case][metric]),
                        *(
                            item
                            for ref in installed.CONTROLS
                            for change in [study["guards"][case + "-" + ref]["changes"][metric]]
                            for item in (number(change["gain"], 5), f"{change['negative']}/12")
                        ),
                    )
                    for metric in installed.PROTECTED_OUTCOMES
                ),
            ),
        ]
    return "\n\n".join(sections) + "\n"


def run(study, description):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    installed.evaluate(args.jobs, replay=args.replay, study=study)
    print(installed.validate(study))


def main():
    run(STUDY, __doc__)


if __name__ == "__main__":
    main()
