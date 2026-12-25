"""Paired physical coverage effects. Keep the two motor delays and raw failures visible."""

import numpy as np

from . import archive, cohort, coverage, guards, statistics, streaming
from . import coverage_eval as trials

AIR = "raw_drone"
OTHERS = tuple(b for b in streaming.MAIN if b != AIR)
N = len(coverage.FITS) * cohort.LIVES
HYPOTHESES = {
    "family": ("planar", "fresh", "familiar", "Planar reward at both delays"),
    "duration": ("clear0", "continuous", "fresh", "Fraction of clear planar visits at 0 ms"),
    "latency": ("late", "lag", "continuous", "Planar reward at 40 ms"),
    "retention": ("other", "lag", "focus", "Mean reward on six other bodies"),
}


def names(k):
    return {"rank": "Rank", "parent": "Long Changing", "zero": "Zero command", "expert": "Privileged expert"}.get(
        k, k.title()
    )


def panel(rows, references, *, anchors=trials.ANCHORS):
    """Combine checkpoints and references only for tasks that support each measure."""
    panels = {}
    for b in archive.BODIES:
        groups = {
            k: (v[:, archive.BODIES.index(b), ..., 0], v[:, archive.BODIES.index(b), ..., 3]) for k, v in rows.items()
        }
        for k, bodies in anchors.items():
            if b in bodies:
                a = references[k][:, bodies.index(b)]
                groups[k] = (a[..., 0], a[..., 1])
        outcomes = {}
        for k, (reward, counts) in groups.items():
            result = {"rewards": reward.mean((0, 2)).tolist()}
            if "zero" in groups:
                result["versus_zero"] = (reward - groups["zero"][0]).mean((0, 2)).tolist()
            if b in statistics.FAILURES:
                result["events"] = counts.sum((0, 2)).astype(int).tolist()
                result["clear"] = (counts == 0).sum((0, 2)).tolist()
            outcomes[k] = result
        panels[b] = outcomes
    return panels


def endpoints(rows, goals):
    scores = {}
    for key, v in rows.items():
        drone = v[:, archive.BODIES.index(AIR)]
        other = v[:, [archive.BODIES.index(b) for b in OTHERS]]
        scores[key] = {
            "planar": drone[..., 0].mean((1, 2)),
            "now": drone[:, 0, :, 0].mean(1),
            "late": drone[:, 1, :, 0].mean(1),
            "clear0": (drone[:, 0, :, 3] == 0).mean(1),
            "clear40": (drone[:, 1, :, 3] == 0).mean(1),
            "other": other[..., 0].mean((1, 2, 3)),
            "quad": v[:, archive.BODIES.index("quad"), ..., 0].mean((1, 2)),
            "reversal": goals[key][:, 0, 2],
            "main": statistics.endpoint(v),
            "additional": v[:, statistics.EXTRA, ..., 0].mean((1, 2, 3)),
        }
    return scores


def matched_rows(data, plan):
    expected = trials.shapes(plan=plan)
    if set(data) != set(expected) or any(
        arr.shape != (len(coverage.FITS), *expected[k]) or arr.dtype != np.float64 or not np.isfinite(arr).all()
        for k, arr in data.items()
    ):
        raise ValueError("Expected complete paired native coverage measurements")
    rows = dict(zip(plan.cases, data["values"].swapaxes(0, 1), strict=True))
    signals = guards.signals(plan.cases, rows, *(data[k].swapaxes(0, 1) for k in ("lag", "switch", "goals", "moving")))
    goals = dict(zip(plan.cases, data["reversal"].mean((2, 3)).swapaxes(0, 1), strict=True))
    return rows, signals, goals


def summarize(data):
    rows, signals, goals = matched_rows(data, trials.PLAN)
    scores = endpoints(rows, goals)
    tests = statistics.family(
        {k: statistics.effect(scores[a][field], scores[b][field]) for k, (field, a, b, _) in HYPOTHESES.items()}
    )
    contrasts = {}
    for a, b in [
        *((k, "parent") for k in coverage.TRAIN),
        ("continuous", "clear"),
        ("lag", "continuous"),
        ("lag", "focus"),
    ]:
        contrasts[f"{a}-{b}"] = {m: statistics.effect(v, scores[b][m]) for m, v in scores[a].items()}
    return {
        "labels": {k: names(k) for k in (*trials.CASES, *trials.ANCHORS)},
        "visits": N,
        "tests": tests,
        "records": {k: statistics.summary(v) for k, v in rows.items()},
        "goals": {
            k: {"actual": float(v[:, 0, 2].mean()), "previous": float(v[:, 1, 2].mean())} for k, v in goals.items()
        },
        "means": {k: {m: float(v.mean()) for m, v in metrics.items()} for k, metrics in scores.items()},
        "contrasts": contrasts,
        "guards": statistics.safety(rows, signals, coverage.ALL),
        "panels": panel(rows, {k: data[k] for k in trials.ANCHORS}),
    }


def summary():
    blocks = [trials.read(i) for i in coverage.FITS]
    return summarize({k: np.stack([b[k] for b in blocks]) for k in trials.shapes()})


def results(study):
    from .tables import estimate, guard_checks, label, number, table

    def paired_test(key, row):
        _, a, b, metric = HYPOTHESES[key]
        return (
            metric,
            names(a) + " − " + names(b),
            estimate(row),
            str(row["positive"]) + "/12",
            number(row["adjusted"], 6),
            "Yes" if row["passed"] else "No",
        )

    def main_row(key):
        mean = study["means"][key]
        return (
            names(key),
            *[number(mean[m]) for m in ("main", "planar", "other", "quad", "additional", "reversal")],
            number(study["goals"][key]["previous"]),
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
        "# What does changing physical practice teach the network?",
        "[Training plan](coverage-design.md) · [Zero and expert controls](anchors-design.md) · [Independent simulator](coverage-transfer.md) · [Overview](README.md)",
        "The same 101,640 parameters drive every body. Each continuation gets 5,242,880 ticks per fit. Long Changing is the untouched parent. Familiar repeats prior practice. Fresh replaces half of it with coupled force and torque. Continuous carries state and physics over four windows. Clear removes only recurrent state at those boundaries. Lag includes motor latency in the longer experience. Focus spends all the practice on these rigs with latency.",
        "## Registered comparisons",
        "Eight held-out starts in each of twelve paired training blocks. Intervals use block resampling. Adjusted p uses Holm correction across these four tests. The planar drone shares its physical family and kinds of readings with training. The four-rotor drone tests substantially different mechanics and sensors.",
        table(
            "Measure|Comparison|Gain [95% interval]|Wins|Adjusted p|Passed",
            (paired_test(k, r) for k, r in study["tests"].items()),
        ),
        "## Are older skills intact?",
        "Main gives equal weight to all seven main bodies. Other six excludes the planar drone. Additional covers four further bodies. Hidden goal measures the ten seconds after reversal. Stale scores the same goal with the previous feedback signal.",
        table(
            "File family|Main|Planar|Other six|Quad|Additional|Hidden goal|Stale", (main_row(k) for k in trials.CASES)
        ),
        "The separate protected checks compare with Rank. They do not measure forgetting relative to Long Changing. The table after them compares directly to the parent.",
        guard_checks(study, coverage.ALL),
        table(
            "Difference|Planar|Other six|Quad|Hidden goal|Additional",
            (
                (
                    names(k) + " − parent",
                    *(
                        estimate(study["contrasts"][k + "-parent"][m])
                        for m in ("planar", "other", "quad", "reversal", "additional")
                    ),
                )
                for k in coverage.TRAIN
            ),
        ),
        "## Did carrying the recurrent state matter?",
        "Continuous minus Clear starts with identical physical draws. Clearing the state can change the next command and every later physical observation. The contrast is descriptive.",
        table(
            "Measure|Difference [95% interval]|Wins",
            (
                (label(m), estimate(v), str(v["positive"]) + "/12")
                for m, v in study["contrasts"]["continuous-clear"].items()
            ),
        ),
        "## Individual bodies and motor delays",
        f"Each pair below shows **0 / 40 ms**. There are {N} visits per delay and method on each body. Clear visits last the entire 20 s without a recorded fall or crash. Only three bodies have these counters. The physical references have the same starting conditions and motor delays. Zero input still generates thrust on both aircraft. Experts have access to privileged information. None of their commands enter training.",
    ]
    for body, rows in study["panels"].items():
        fields = "Controller|Reward"
        if body in streaming.MAIN:
            fields += "|Above zero command"
        if body in statistics.FAILURES:
            fields += "|Events|Clear visits"
        keys = [k for k in ("zero", "expert", *trials.CASES) if k in rows]
        parts.extend(["### " + label(body), table(fields, (visit(k, rows[k]) for k in keys))])
    return "\n\n".join(parts) + "\n"
