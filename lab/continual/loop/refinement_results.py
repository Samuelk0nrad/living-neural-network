"""Paired duration, mechanics and retention checks on a second set of starts."""

from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    coverage,
    coverage_transfer,
    flight,
    flight_results,
    guards,
    statistics,
)
from . import coverage_eval as trials
from . import coverage_results as original
from .coverage_results import names

AIR = original.AIR
OLD = tuple(k for k in archive.BODIES if k != AIR)
OTHER_COUPLED = ("crane", "cartpole")
QUAD = "quad"
HYPOTHESES = {
    "tilt": ("planar", "lag", "twin", "Planar flight"),
    "swing": ("planar", "swing", "twin", "Planar flight"),
    "coupled": ("coupled", "lag", "twin", "Crane and cartpole"),
    "gentle": ("old", "gentle", "lag", "Ten previous bodies"),
    "duration": ("planar", "extended", "gentle", "Planar flight"),
    "retention": ("old", "preserve", "extended", "Ten previous bodies"),
    "variety": ("old", "varied", "preserve", "Ten previous bodies"),
    "outside": ("outside", "varied", "preserve", "14 outside tasks"),
}


def per_body(rows, bodies):
    selected = np.take(rows[..., 0], [archive.BODIES.index(k) for k in bodies], axis=1)
    return selected.mean(axis=(1, 2, 3))


def paired(rows, goals, transfer):
    """Average conditions inside a block. Each block has exactly one vote."""
    scores = original.endpoints(rows, goals)
    for k, row in rows.items():
        scores[k].update(old=per_body(row, OLD), coupled=per_body(row, OTHER_COUPLED))
        if k != "rank":
            outside = np.asarray(transfer["standard"]["records"][k]["blocks"])
            if outside.shape != (len(cohort.FITS),) or not np.isfinite(outside).all():
                raise ValueError("Incomplete paired outside evaluation")
            scores[k]["outside"] = outside
    tests = statistics.family(
        {k: statistics.effect(scores[a][measure], scores[b][measure]) for k, (measure, a, b, _) in HYPOTHESES.items()}
    )
    return scores, tests


def protections(rows, zero):
    """Measure direct change from the starting weights separately from Rank's vetoes."""
    if len(OLD) != 10 or len(set(OLD)) != len(OLD):
        raise ValueError("Unexpected list of previous bodies")
    i = archive.BODIES.index(QUAD)
    references = {
        "parent": rows["parent"][:, i, ..., 0],
        "zero": zero[:, trials.REFINEMENT.anchors["zero"].index(QUAD), ..., 0],
    }
    out = {}
    for k, v in rows.items():
        if k in ("parent", "rank"):
            continue
        bodies = {b: statistics.effect(per_body(v, (b,)), per_body(rows["parent"], (b,))) for b in OLD}
        quad = {
            f"{ref}_{delay}": statistics.effect(v[:, i, j, :, 0], reference[:, j])
            for ref, reference in references.items()
            for j, delay in enumerate(archive.DELAYS)
        }
        out[k] = {
            "old": bodies,
            "retained": all(row["low"] > -0.05 for row in bodies.values()),
            "quad": quad,
            "quad_pass": all(row["low"] > 0 for row in quad.values()),
        }
    return out


def summarize(data, airborne, transfer):
    plan = trials.REFINEMENT
    expected = trials.shapes(plan=plan)
    if set(data) != set(expected) or any(
        values.shape != (len(cohort.FITS), *expected[k]) or values.dtype != np.float64 or not np.isfinite(values).all()
        for k, values in data.items()
    ):
        raise ValueError("Expected complete paired native follow-up")
    if airborne.shape != (len(cohort.FITS), *flight.shapes(plan=plan)["values"]) or not np.isfinite(airborne).all():
        raise ValueError("Expected complete flight follow-up")
    rows = dict(zip(plan.cases, data["values"].swapaxes(0, 1), strict=True))
    signals = guards.signals(plan.cases, rows, *(data[k].swapaxes(0, 1) for k in ("lag", "switch", "goals", "moving")))
    goals = dict(zip(plan.cases, data["reversal"].mean((2, 3)).swapaxes(0, 1), strict=True))
    scores, tests = paired(rows, goals, transfer)
    comparisons = [(k, "parent") for k in plan.learned if k != "parent"]
    comparisons.extend((a, b) for _, a, b, _ in HYPOTHESES.values())
    contrasts = {
        f"{k}-{ref}": {m: statistics.effect(v, scores[ref][m]) for m, v in scores[k].items()}
        for k, ref in dict.fromkeys(comparisons)
    }
    flights = {
        k: {
            f"{d}_{w}": flight_results.aggregate(airborne[:, j, di, :, wi])
            for di, d in enumerate(archive.DELAYS)
            for wi, w in enumerate(flight.WINDOWS)
        }
        for j, k in enumerate(flight.cases(plan=plan))
    }
    return {
        "labels": {k: names(k) for k in (*plan.cases, *trials.ANCHORS, "hover")},
        "visits": original.N,
        "tests": tests,
        "records": {k: statistics.summary(v) for k, v in rows.items()},
        "goals": {
            k: {"actual": float(v[:, 0, 2].mean()), "previous": float(v[:, 1, 2].mean())} for k, v in goals.items()
        },
        "means": {k: {m: float(v.mean()) for m, v in metrics.items()} for k, metrics in scores.items()},
        "contrasts": contrasts,
        "guards": statistics.safety(rows, signals, plan.learned),
        "panels": original.panel(rows, {k: data[k] for k in plan.anchors}, anchors=plan.anchors),
        "protections": protections(rows, data["zero"]),
        "flight": flights,
    }


def summary(transfer=None):
    if transfer is None:
        transfer = coverage_transfer.summary(refinement=True)
    plan = trials.REFINEMENT
    native = [trials.read(i, plan=plan) for i in coverage.FITS]
    flight_data = np.stack([flight.read(i, plan=plan)["values"] for i in coverage.FITS])
    return summarize({k: np.stack([v[k] for v in native]) for k in trials.shapes(plan=plan)}, flight_data, transfer)


def results(study):
    from .tables import estimate, guard_checks, label, number, table

    plan = trials.REFINEMENT

    def mark(flag):
        return "Yes" if flag else "No"

    def test(k, r):
        _, a, b, metric = HYPOTHESES[k]
        return (
            metric,
            names(a) + " − " + names(b),
            estimate(r),
            f"{r['positive']}/12",
            number(r["adjusted"], 6),
            mark(r["passed"]),
        )

    def means(k):
        m = study["means"][k]
        return (
            names(k),
            *(number(m.get(v)) for v in ("main", "planar", "old", "coupled", "quad", "reversal", "outside")),
        )

    def criteria(k):
        rec = study["protections"][k]
        fails = [label(b) for b, r in rec["old"].items() if r["low"] <= -0.05]
        return names(k), mark(rec["retained"]), ", ".join(fails) or "None", mark(rec["quad_pass"])

    def air(k, d, w):
        r = study["flight"][k][f"{d}_{w}"]
        return (
            names(k),
            d,
            w,
            number(r["reward"]),
            r["free"],
            r["events"],
            number(r["first"], 2),
            number(r["rate"], 2),
            number(r["air"], 2),
            number(r["scored"], 2),
            number(r["distance"], 3),
        )

    def pair(values):
        return " / ".join(number(v) if type(v) is float else str(v) for v in values)

    def visit(k, row):
        fields = [names(k), pair(row["rewards"])]
        if "versus_zero" in row:
            fields.append(pair(row["versus_zero"]) if k != "zero" else "—")
        if "events" in row:
            fields.extend((pair(row["events"]), pair(row["clear"])))
        return fields

    parts = [
        "# Can the shared controller gain a skill without losing its earlier ones?",
        "[Training plan](refinement-design.md) · [Earlier experiment](coverage.md) · [Other simulator](refinement-transfer.md) · [Overview](README.md)",
        "All six new schedules continue the same parents as Lag and Focus. Twin removes steering through tilt and the angle limit. Swing adds a suspended load. Gentle lowers the learning rate. Extended stretches Gentle to four times as many updates. Preserve adds a training penalty for changing old actions. Varied keeps this penalty while replacing half the tilt practice with Twin and Swing.",
        "## Eight registered tests",
        "Each comparison uses twelve paired training blocks. Intervals use block resampling. Adjusted p accounts for all eight comparisons. The flight endpoint is mean 20-second reward over both motor delays including recovery.",
        table(
            "Measure|Comparison|Change [95% interval]|Wins|Adjusted p|Pass",
            (test(k, r) for k, r in study["tests"].items()),
        ),
        "## What changed?",
        "Main averages the usual seven bodies. Previous averages all ten native bodies other than planar flight. Coupled averages crane and cartpole. Hidden measures the last ten seconds after reversal. Outside averages the 14 standard tasks in the second simulator.",
        table("Controller|Main|Planar|Previous|Coupled|Quad|Hidden|Outside", (means(k) for k in plan.cases)),
        "## How much did older skills change?",
        "Every previous body must have a lower endpoint above −0.05 against the parent. Passing the separate quad check requires all four lower endpoints above zero. The guard checks use Rank as their reference. None of these screens changes the viewer default.",
        table("Controller|Retained|Below margin or uncertain|Quad check", (criteria(k) for k in study["protections"])),
        guard_checks(study, plan.learned),
        "### Differences on the quad",
        table(
            "Controller|Parent, 0 ms|Parent, 40 ms|Zero, 0 ms|Zero, 40 ms",
            (
                (
                    names(k),
                    *(estimate(v["quad"][f"{ref}_{d}"]) for ref, d in product(("parent", "zero"), archive.DELAYS)),
                )
                for k, v in study["protections"].items()
            ),
        ),
        "### Differences from Long Changing on each previous body",
        table(
            "Controller|Body|Change [95% interval]|Wins",
            (
                (names(k), label(b), estimate(row), row["positive"])
                for k, v in study["protections"].items()
                for b, row in v["old"].items()
            ),
        ),
        "## How well did it fly?",
        "Each row covers 96 starts. The 20 seconds begin the corresponding 60-second visit. First is time to first crash, capped at the visit length. Rates pool time under control and exclude downtime. Scored seconds also exclude the crash ticks and give the denominator for mean target distance. The hover reference ignores the target.",
        table(
            "Controller|Lag ms|Window s|Reward|Clear|Crashes|First s|Crashes/min|Airborne s|Scored s|Distance",
            (air(k, d, w) for k, d, w in product(study["flight"], archive.DELAYS, flight.WINDOWS)),
        ),
        "## Scores at the two delays",
        "Pairs show 0 / 40 ms. Zero commands can generate lift. A scripted reference uses privileged information only during evaluation.",
    ]
    for body, rows in study["panels"].items():
        heading = "Controller|Reward"
        if body in plan.anchors["zero"]:
            heading += "|Above zero"
        if body in statistics.FAILURES:
            heading += "|Events|Clear visits"
        keys = [k for k in ("zero", "expert", *plan.cases) if k in rows]
        parts.extend(["### " + label(body), table(heading, (visit(k, rows[k]) for k in keys))])
    return "\n\n".join(parts) + "\n"
