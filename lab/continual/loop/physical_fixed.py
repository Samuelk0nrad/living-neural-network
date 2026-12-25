"""Check the first physical practice files against the unchanged live references."""

import numpy as np

from . import archive, cohort, coverage, duration_fixed, installed, statistics

ROOT = cohort.FOLDER / "physical-fixed"
FILE = ROOT / "visits.npz"
STARTS = np.arange(1380000, 1380096).reshape(12, 8)
NEW = ("lag", "focus", "extended", "preserve", "varied")
PRESETS = {
    **{k: installed.PRESETS[k] for k in installed.CONTROLS},
    "long_changing": "r12-long-changing",
    **{k: "r12-" + k for k in NEW},
}
CANDIDATE = "preserve"


def direct_file(case, agent):
    if case == "long_changing":
        return duration_fixed.direct_file(case, agent)
    if case not in NEW or agent.spec.get("physical") != case:
        raise ValueError("Unexpected physical practice preset")
    net = coverage.model(case, 1240)
    loaded = agent.model
    settings = ("attention", "change", "time_feature", "query")
    if any(getattr(net, k) != getattr(loaded, k) for k in settings) or any(
        not np.array_equal(a, b) for a, b in zip(net.arrays, loaded.arrays, strict=True)
    ):
        raise ValueError("Viewer and physical practice weights differ")
    return 1240, archive.digest(coverage.path(case, 1240))


STUDY = installed.Comparison(FILE, STARTS, PRESETS, direct_file)


def validate():
    return installed.validate(STUDY)


def summary(study=STUDY):
    data, rows, signals = installed.read(study)
    study_data = duration_fixed.fixed_comparisons(study, data, rows, signals, candidate=CANDIDATE)
    b = archive.BODIES.index("raw_drone")
    planes = {k: v[:, b, ..., 0] for k, v in rows.items()}
    study_data["flight"] = {
        k: {
            "mean": v.mean((0, 2)).tolist(),
            "clear": (rows[k][:, b, ..., 3] == 0).sum((0, 2)).tolist(),
            "changes": [statistics.effect(planes[CANDIDATE][:, d], v[:, d]) for d in range(2)]
            if k != CANDIDATE
            else [],
        }
        for k, v in planes.items()
    }
    return study_data


def results(study):
    from .tables import estimate, number, table

    body = duration_fixed.report(
        study,
        STUDY,
        title="# Which exact physical practice files keep their other skills?",
        links="[Registered test](physical-fixed-design.md) · [Independent fits](refinement.md) · [Live examples](live.md)",
        history="Each continuation uses the same Long Changing file. Lag and Focus use CPU training. The three longer continuations use [GPU training](device-design.md). Preserve and Extended differ only in the penalty on changing old actions.",
    )

    def row(k, v):
        name = {"long_changing": "Long Changing", "fit460": "Fit 460"}.get(k, k.title())
        diffs = [estimate(r) for r in v["changes"]] if v["changes"] else ["—", "—"]
        return name, *[number(x) for x in v["mean"]], *[str(x) + "/96" for x in v["clear"]], *diffs

    return (
        body.rstrip()
        + "\n\n## Planar flight for the exact viewer files\n\n"
        + (
            "Clear visits last the full 20 seconds without a crash. Changes are Preserve minus the row at that delay. "
            "These descriptive contrasts use paired groups of starts.\n\n"
        )
        + table(
            "File|0 ms|40 ms|Clear 0 ms|Clear 40 ms|Change 0 ms|Change 40 ms",
            (row(k, study["flight"][k]) for k in STUDY.cases),
        )
        + "\n"
    )


def main():
    duration_fixed.run(STUDY, __doc__)


if __name__ == "__main__":
    main()
