"""Audit errors between the best two commands, including ties. No controller imports this analysis."""

import numpy as np

from . import archive, cohort, consequence, effects, statistics


def _pairs(values, a, b):
    """Weights of the first two places under a uniform ordering of ties."""
    first = values.max(-1, keepdims=True)
    second = np.partition(values, -2, axis=-1)[..., -2:-1]
    mask = (np.maximum(values[..., a], values[..., b]) == first) & (
        np.minimum(values[..., a], values[..., b]) == second
    )
    return mask / mask.sum(-1, keepdims=True)


def measure(predicted, actual):
    p, y = np.asarray(predicted, float), np.asarray(actual, float)
    if p.shape != y.shape or p.ndim < 2 or p.shape[-1] != effects.ACTIONS or not p.size or not np.isfinite(p + y).all():
        raise ValueError("Each question needs seven finite matched predictions and outcomes")
    a, b = np.triu_indices(y.shape[-1], 1)
    gap = y[..., a] - y[..., b]
    accuracy = 0.5 + 0.5 * np.sign(gap) * np.sign(p[..., a] - p[..., b])

    def correct(weights):
        return float(np.average(accuracy, weights=weights)) if weights.sum() else None

    best = y.max(-1)
    missed = (_pairs(p, a, b) * (best[..., None] - np.maximum(y[..., a], y[..., b]))).sum(-1)
    top = p == p.max(-1, keepdims=True)
    regret = ((best[..., None] - y) * top).sum(-1) / top.sum(-1)
    direct_random = (best[..., None] - np.maximum(y[..., :1], y[..., 1:])).mean(-1)
    final = regret - missed
    if np.minimum(missed, final).min() < -1e-12:
        raise ValueError("A shortlist cannot outperform the best action or lose to its own first choice")
    # Positive differences smaller than the roundoff limit still count in ordering.
    original = effects.choice(p, y)
    np.testing.assert_allclose((missed + final).mean(), original["missed"], rtol=0, atol=1e-12)
    return {
        "all": correct(abs(gap)),
        "top": correct(abs(gap) * _pairs(y, a, b)),
        "shortlist": float(missed.mean()),
        "final": float(final.mean()),
        "normalized": float((missed / np.maximum(np.ptp(y, axis=-1), 1e-8)).mean()),
        "advantage": float((direct_random - missed).mean()),
        "gain": original["gain"],
        "best": original["possible"],
    }


def block(data):
    score = data["trace"].mean(-1)
    return {
        str(k): {
            scope: [measure(data[field][i, :, j], score[actor, :, j]) for j in range(len(archive.DELAYS))]
            for scope, field, actor in (("actor", "forecast", i), ("parent", "common", 0))
        }
        for i, k in enumerate(data["models"])
    }


def summarize(rows):
    if len(rows) != len(cohort.FITS) or any(set(x) != set(rows[0]) for x in rows):
        raise ValueError("Include every live arm on the same twelve blocks")

    def fit(case, scope):
        lags = [consequence.means(list(seq)) for seq in zip(*(r[case][scope] for r in rows), strict=True)]
        stats = {}
        for key in ("advantage", "gain", "shortlist", "final"):
            values = np.array([[a[key] for a in b[case][scope]] for b in rows])
            stats[key] = statistics.effect(values, np.zeros_like(values))
        return {"lags": lags, "contrasts": stats}

    return {k: {s: fit(k, s) for s in ("actor", "parent")} for k in rows[0]}


def summary(checked):
    studies = {}
    for name, spec in consequence.SERIES.items():
        rows = summarize([block(consequence.read(spec, i, "native")) for i in cohort.FITS])
        for method, row in rows.items():
            prior = checked[name]["records"][method]
            for scope, key in (("actor", "own_gain"), ("parent", "gain")):
                np.testing.assert_allclose(row[scope]["contrasts"]["gain"]["gain"], prior[key], rtol=0, atol=1e-12)
            for lag, v in zip(archive.DELAYS, row["parent"]["lags"], strict=True):
                np.testing.assert_allclose(v["all"], prior["lags"][str(lag)]["order"], rtol=0, atol=1e-12)
        studies[name] = rows
    return studies


def results(studies):
    from .tables import estimate, label, number, table

    text = [
        "# What goes wrong near the best command?",
        "[Protocol and interpretation](shortlist-design.md) · [Control and action order](consequences.md) · [More alternatives](breadth.md)",
        "The controller acts immediately. These offline tests ask what would happen if we trusted its forecasts instead. All commands except the first follow the same controller. Gains and losses use the next 160 ms. We compare all seven commands, including the first one.",
        "**Shortlist loss** is the gap between the actual best action and the best of the two highest forecasts. **Final loss** is the extra cost of following the highest forecast without knowing which of those two is better. Their sum is the missed reward. A small first loss means the forecasts usually kept a promising action. The best of two uses outcome information unavailable to the controller.",
        "**Pair advantage** compares the best outcome in that pair against the best of the direct command and one random alternative. **Forecast gain** compares following just the highest forecast with keeping the direct command, without any extra time cost. Each interval resamples twelve paired training blocks.",
    ]
    for key, records in studies.items():
        text.append(
            "## " + {"first": "Consequences", "combined": "Combined practice", "scaled": "Longer practice"}[key]
        )
        for scope, title in (
            ("actor", "Each actor on its own visits"),
            ("parent", "All readers on the same Parent visits"),
        ):
            text.extend(
                [
                    "### " + title,
                    table(
                        "Method|Shortlist loss|Final loss|Pair advantage|Forecast gain",
                        (
                            (
                                label(k),
                                *(
                                    estimate(v[scope]["contrasts"][m], 6)
                                    for m in ("shortlist", "final", "advantage", "gain")
                                ),
                            )
                            for k, v in records.items()
                        ),
                    ),
                    "Top two accuracy counts only the actual best and next best. Both accuracy columns weight by the true reward gap. Normalized divides each shortlist loss by the full range of outcomes on that question. Best gain uses the best of all seven outcomes.",
                    table(
                        "Method|Lag (ms)|All pairs|Top two|Normalized|Shortlist loss|Final loss|Best gain|Forecast gain",
                        (
                            (
                                label(k),
                                lag,
                                *(
                                    number(row[f], 6) if row[f] is not None else "Tied"
                                    for f in ("all", "top", "normalized", "shortlist", "final", "best", "gain")
                                ),
                            )
                            for k, v in records.items()
                            for lag, row in zip(archive.DELAYS, v[scope]["lags"], strict=True)
                        ),
                    ),
                ]
            )
    return "\n\n".join(text) + "\n"
