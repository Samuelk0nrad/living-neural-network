"""Count airborne exposure explicitly and check each retained skill separately."""

from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    coverage,
    coverage_eval,
    coverage_results,
    flight,
    statistics,
)


def aggregate(rows):
    """Pool physical durations before computing rates, so a crash cannot earn extra exposure."""
    reward, events, seconds, risk, survived, distance = rows.reshape(-1, len(flight.FIELDS)).T
    if not len(reward) or not np.isfinite(rows).all() or risk.min() <= 0 or (risk - survived != events).any():
        raise ValueError("Inconsistent flight exposure")
    return {
        "visits": len(reward),
        "reward": float(reward.mean()),
        "events": int(events.sum()),
        "free": int((events == 0).sum()),
        "first": float(seconds.mean()),
        "rate": float(3000 * events.sum() / risk.sum()),
        "air": float(risk.sum() / 50),
        "scored": float(survived.sum() / 50),
        "distance": float(distance.sum() / survived.sum()) if survived.sum() else None,
    }


def transfer(native):
    main, reference = native["values"], native["zero"]
    index = coverage_eval.CASES.index
    b = archive.BODIES.index("quad")
    zero = reference[:, coverage_eval.ANCHORS["zero"].index("quad"), :, :, 0]
    take = main[:, index("lag")]
    original = main[:, index("parent")]
    old = {
        name: statistics.effect(take[:, j, ..., 0], original[:, j, ..., 0])
        for j, name in enumerate(archive.BODIES)
        if name != coverage_results.AIR
    }
    quad = {}
    for k in coverage.TRAIN:
        aimed = main[:, index(k), b, ..., 0]
        diffs = {
            f"{ref}_{delay}": statistics.effect(aimed[:, j], base[:, j])
            for ref, base in (("parent", original[:, b, ..., 0]), ("zero", zero))
            for j, delay in enumerate(archive.DELAYS)
        }
        quad[k] = {"changes": diffs, "passes": all(v["low"] > 0 for v in diffs.values())}
    return {"bodies": old, "retained": all(v["low"] > -0.05 for v in old.values()), "quad": quad}


def summarize(data, signs, native, tests):
    if (
        data.shape != (len(coverage.FITS), len(flight.CASES), 2, cohort.LIVES, 2, 6)
        or signs.shape != (len(coverage.FITS), cohort.LIVES)
        or signs.dtype != np.bool_
        or not np.isfinite(data).all()
        or set(tests) != set(coverage_results.HYPOTHESES)
    ):
        raise ValueError("Expected complete paired flights and the original four tests")
    rates = {}
    rows = {}
    for i, k in enumerate(flight.CASES):
        x = data[:, i]
        rates[k] = np.asarray([aggregate(r)["rate"] for r in x[:, 0, :, 0]])
        cells = {}
        for d, t in product(range(2), repeat=2):
            a = x[:, d, :, t]
            cell = aggregate(a)
            for name, group in (("same", signs), ("opposite", ~signs)):
                cell[name] = aggregate(a[group]) if group.any() else None
            cells[f"{flight.WINDOWS[t]}_{archive.DELAYS[d]}"] = cell
        rows[k] = cells
    contrast = statistics.effect(rates["fresh"], rates["continuous"])
    expanded = statistics.family({**tests, "airborne": contrast})
    return {
        "rows": rows,
        "test": contrast,
        "sensitivity": {k: {"adjusted": t["adjusted"], "passed": t["passed"]} for k, t in expanded.items()},
        **transfer(native),
    }


def summary(study):
    flights = [flight.read(i) for i in coverage.FITS]
    trials = [coverage_eval.read(i) for i in coverage.FITS]
    return summarize(
        np.stack([v["values"] for v in flights]),
        np.stack([v["same_sign"] for v in flights]),
        {k: np.stack([v[k] for v in trials]) for k in ("values", "zero")},
        study["tests"],
    )


def results(study):
    from .tables import estimate, label, number, table

    name = lambda k: "Hover at launch" if k == "hover" else coverage_results.names(k)
    cases = ("zero", "hover", "expert", *coverage.ALL)
    check = study["test"]
    quad = study["quad"]
    parts = [
        "# Can the controller fly toward its goal?",
        "[Added tests](flight-design.md) · [Coverage results](coverage.md) · [Physical references](anchors-design.md) · [Overview](README.md)",
        "A model can avoid a crash by remaining near launch. The hover reference uses privileged state to hold the launch position while we score the same changing target as every other pilot. Neither script is a training signal.",
        "## Time at risk",
        f"Over 20 seconds with ordinary motors, Fresh minus Continuous gave **{estimate(check, 3)} crashes per minute airborne**, with fewer crashes per airborne minute under Continuous in {check['positive']} of 12 blocks. The one-sided sign test gives p = {number(check['p'], 6)}. This was an additional test recorded before these visits. The original decision on the share of clear flights stands separately.",
        "Including this new test in the correction gives the following sensitivity check.",
        table(
            "Measure|Adjusted p across five|Meets rule",
            (
                (label(k), number(t["adjusted"], 6), "Yes" if t["passed"] else "No")
                for k, t in study["sensitivity"].items()
            ),
        ),
        "Each row uses 96 starts. The 20 s results are prefixes of the 60 s visits. Time to a first crash is capped at the horizon. Air time counts each 20 ms tick begun in flight. Distance averages the true target miss on the subset completed in flight. Scored time is the denominator of that conditional average. Native reward includes both crash and recovery penalties.",
    ]
    for horizon, lag in product(flight.WINDOWS, archive.DELAYS):
        key = f"{horizon}_{lag}"

        def row(k, key=key):
            a = study["rows"][k][key]
            return (
                name(k),
                number(a["reward"]),
                a["free"],
                a["events"],
                number(a["rate"], 2),
                number(a["first"], 2),
                number(a["air"], 2),
                number(a["scored"], 2),
                number(a["distance"], 3),
            )

        parts.extend(
            [
                f"## {horizon} seconds · {lag} ms delay",
                table(
                    "Control|Reward|Clear|Crashes|Crashes / air min|First (s)|Air time (s)|Scored time (s)|Target miss",
                    (row(k) for k in cases),
                ),
            ]
        )

    def split(k, group):
        x = study["rows"][k]["20_0"][group]
        return "—" if x is None else f"{x['free']} / {x['visits']}"

    parts.extend(
        [
            "## Motor wiring",
            "Clear 20 s flights at zero delay, grouped by the signs of the two actuator wires. These groups can have different numbers of starts and other physical differences. The policy never receives a group label.",
            table(
                "Control|Same signs|Opposite signs", ((name(k), split(k, "same"), split(k, "opposite")) for k in cases)
            ),
            "## What transferred to four rotors?",
            "A transfer claim requires the lower paired endpoint above zero against both the parent and zero input at both delays. Less harm than the parent alone is insufficient.",
            table(
                "Practice|vs parent · 0 ms|vs parent · 40 ms|vs zero · 0 ms|vs zero · 40 ms|Clears all",
                (
                    (name(k), *(estimate(a) for a in v["changes"].values()), "Yes" if v["passes"] else "No")
                    for k, v in quad.items()
                ),
            ),
            "## Did the Lag continuation keep its other skills?",
            "The prespecified descriptive check "
            + ("passed" if study["retained"] else "failed")
            + ". Every lower endpoint must exceed −0.05. Each row averages both delays and all starts within each fit, then compares Lag with Long Changing.",
            table(
                "Other body|Change in reward [95% interval]|Runs up|Clears margin",
                (
                    (label(k), estimate(a), str(a["positive"]) + "/12", "Yes" if a["low"] > -0.05 else "No")
                    for k, a in study["bodies"].items()
                ),
            ),
        ]
    )
    return "\n\n".join(parts) + "\n"
