"""Account for the target of an uncertainty estimate and who contributes to action ordering."""

import numpy as np

from . import archive, cohort, consequence, effects, statistics, streaming
from .config import INTERVENTIONS


def error_size(predicted, actual):
    """Absolute misses on visits indexed by body, start and age, for one motor delay."""
    predicted, actual = np.asarray(predicted, float), np.asarray(actual, float)
    if (
        predicted.shape != actual.shape
        or actual.ndim != 3
        or actual.shape[1] < 2
        or not actual.size
        or not np.isfinite(predicted + actual).all()
        or np.minimum(predicted, actual).min() < 0
    ):
        raise ValueError("Expected finite nonnegative estimates and misses on paired starts")
    # Estimate a body constant without labels from the start we are trying to predict.
    other = actual.mean(2)
    exclude = (other.sum(1, keepdims=True) - other) / (other.shape[1] - 1)
    left = predicted - predicted.mean(1, keepdims=True)
    right = actual - actual.mean(1, keepdims=True)
    return {
        "expected": float(predicted.mean()),
        "miss": float(actual.mean()),
        "mse": float(np.square(predicted - actual).mean()),
        "constant": float(np.square(exclude[..., None] - actual).mean()),
        "reassign": float(2 * (left * right).mean()),
    }


def ordering(outcomes, predictions):
    """Preserve the pooled absolute-gap score and show equal body weight as a sensitivity check."""
    if outcomes.shape != predictions.shape or outcomes.ndim != 4 or outcomes.shape[-1] != effects.ACTIONS:
        raise ValueError("Expected one forecast for every action")
    a, b = np.triu_indices(effects.ACTIONS, 1)
    actual = outcomes[..., a] - outcomes[..., b]
    forecast = predictions[..., a] - predictions[..., b]
    weight = abs(actual)
    score = 0.5 + 0.5 * np.sign(actual) * np.sign(forecast)
    total = weight.sum((1, 2, 3))
    right = (score * weight).sum((1, 2, 3))
    informative = total > 0
    if not informative.any():
        raise ValueError("An ordering comparison needs at least one unequal pair")
    return {
        "pooled": float(right.sum() / total.sum()),
        "equal": float((right[informative] / total[informative]).mean()),
        "mass": (total / total.sum()).tolist(),
        "within": [float(x / y) if y else None for x, y in zip(right, total, strict=True)],
    }


def block(data):
    """Reconstruct the original forecast question from its archived training clock."""
    own = data["trace"]
    reference = own[0].mean(-1)
    rows = {}
    for i, (name, clock) in enumerate(zip(data["models"], data["clocks"], strict=True)):
        if clock not in ("online", "motor_only", *INTERVENTIONS):
            raise ValueError("Unregistered uncertainty target")
        horizon, centered = INTERVENTIONS.get(clock, (1, False))
        record = {"ms": 40 * horizon, "stale": clock == "motor_only", "centered": centered, "lags": {}}
        for j, lag in enumerate(archive.DELAYS):
            belief = data["belief"][i, :, j]
            forecasts = data["forecast"][i, :, j]
            scores = own[i, :, j, ..., :horizon].mean(-1)
            p = effects.metrics(belief, forecasts, scores)
            baseline = scores[..., -3:].mean(-1) if centered else belief[..., 2]
            miss = abs(forecasts[..., 0] - (scores[..., 0] - baseline))
            record["lags"][str(lag)] = {
                "probability": {key: p[key] for key in ("p", "win", "brier", "body_brier", "shuffle")},
                "error": error_size(belief[..., 3], miss),
                "order": ordering(reference[:, j], data["common"][i, :, j]),
            }
        rows[str(name)] = record
    return rows


def summarize(rows):
    if len(rows) != len(cohort.FITS) or any(set(row) != set(rows[0]) for row in rows):
        raise ValueError("Expected all paired runs and methods")
    results = {}
    for name in rows[0]:
        conditions = [{k: v for k, v in row[name].items() if k != "lags"} for row in rows]
        if any(c != conditions[0] for c in conditions):
            raise ValueError("The forecast target must stay fixed across training runs")
        result = {**conditions[0], "lags": {}}
        for lag in map(str, archive.DELAYS):
            raw = [row[name]["lags"][lag] for row in rows]
            order = [r["order"] for r in raw]
            detail = consequence.means([{k: v[k] for k in ("equal", "pooled")} for v in order])
            detail.update(
                {
                    k: consequence.means([dict(zip(streaming.MAIN, v[k], strict=True)) for v in order])
                    for k in ("within", "mass")
                }
            )
            result["lags"][lag] = {
                **{k: consequence.means([r[k] for r in raw]) for k in ("error", "probability")},
                "order": detail,
            }

        def values(group, key, name=name):
            return np.array([[r[group][key] for r in row[name]["lags"].values()] for row in rows])

        for label, group, measure, baseline in (
            ("probability_vs_constant", "probability", "body_brier", "brier"),
            ("error_vs_constant", "error", "constant", "mse"),
            ("probability_vs_reassigned", "probability", "shuffle", None),
            ("error_vs_reassigned", "error", "reassign", None),
            ("equal_minus_pooled", "order", "equal", "pooled"),
        ):
            a = values(group, measure)
            result[label] = statistics.effect(a, values(group, baseline) if baseline else np.zeros_like(a))
        results[name] = result
    return results


def summary(checked):
    studies = {}
    for name, spec in consequence.SERIES.items():
        rows = summarize([block(consequence.read(spec, i, "native")) for i in cohort.FITS])
        # These historical comparisons use identical histories, outcomes and controller files.
        for method, row in rows.items():
            previous = checked[name]["records"][method]
            for lag, v in row["lags"].items():
                prior = previous["lags"][lag]
                np.testing.assert_allclose(v["order"]["pooled"], prior["order"], rtol=0, atol=1e-12)
                if row["ms"] == 160:
                    np.testing.assert_allclose(v["probability"]["brier"], prior["brier"], rtol=0, atol=1e-12)
        studies[name] = rows
    return studies


def results(studies):
    from .tables import estimate, label, number, table

    text = [
        "# Can the controller recognize its own mistakes?",
        "[Questions and references](assessment-design.md) · [Decision tests](consequences.md) · [Trying more actions](breadth.md)",
        "The first two tables in each study use each actor’s own histories at its training horizon. A stale output was inherited by a continuation trained only on steering. We retain it as a control. At 40 ms with 40 ms motor lag, the first rewards must tie.",
        "Brier measures squared error in the probability of beating a random command. Error size measures the absolute miss on the forecast of the issued command, in reward units. Its squared error uses squared reward units. Levels can look correct on average while individual estimates are poor.",
        "The constant uses labels from the other starts of the same body. Reassignment shuffles estimates among starts of the same body at the same age. Both keep motor delay and training run fixed. Positive advantages mean the estimate made a smaller squared error. The intervals resample all twelve training blocks after averaging the two delays.",
    ]
    for key, records in studies.items():

        def rows(records=records):
            for method, r in records.items():
                target = "Stale" if r["stale"] else ("Relative" if r["centered"] else "Outcome")
                for lag, values in r["lags"].items():
                    yield (label(method), target, r["ms"], lag), values

        text.extend(
            [
                "## " + {"first": "Consequences", "combined": "Combined practice", "scaled": "Longer practice"}[key],
                "### Probability of beating a random command",
                table(
                    "Method|Target|Horizon (ms)|Lag (ms)|Predicted|Observed|Brier|Body constant|Reassignment cost",
                    (
                        (
                            *ids,
                            *(number(v["probability"][k], 6) for k in ("p", "win", "brier", "body_brier", "shuffle")),
                        )
                        for ids, v in rows()
                    ),
                ),
                "### How large is the forecast error?",
                table(
                    "Method|Target|Horizon (ms)|Lag (ms)|Estimated miss|Actual miss|Squared error|Body constant|Reassignment cost",
                    (
                        (*ids, *(number(v["error"][k], 8) for k in ("expected", "miss", "mse", "constant", "reassign")))
                        for ids, v in rows()
                    ),
                ),
                "### Advantages over each reference",
                table(
                    "Method|Probability vs constant|Probability vs reassigned|Error size vs constant|Error size vs reassigned",
                    (
                        (
                            label(k),
                            *(
                                estimate(v[f"{kind}_vs_{ref}"], 8)
                                for kind in ("probability", "error")
                                for ref in ("constant", "reassigned")
                            ),
                        )
                        for k, v in records.items()
                    ),
                ),
                "### Whose actions determine the order score?",
                "At 160 ms, all models compare the same alternatives on the Parent’s histories. The weight rows give each body's share of the total absolute reward difference. Other rows show the accuracy within each body. Equal weights average informative bodies after weighting action pairs within them. The original pooled result retains its planned interpretation.",
                table(
                    "Measure|Lag (ms)|Pooled|Equal weights|" + "|".join(label(b) for b in streaming.MAIN),
                    [
                        ("Weight", lag, "", "", *(number(x, 5) for x in v["order"]["mass"].values()))
                        for lag, v in records["parent"]["lags"].items()
                    ]
                    + [
                        (
                            ids[0],
                            ids[3],
                            number(v["order"]["pooled"], 5),
                            number(v["order"]["equal"], 5),
                            *(number(x, 5) if x is not None else "Tied" for x in v["order"]["within"].values()),
                        )
                        for ids, v in rows()
                    ],
                ),
                table(
                    "Method|Equal weights minus pooled order",
                    ((label(k), estimate(v["equal_minus_pooled"], 6)) for k, v in records.items()),
                ),
            ]
        )
    return "\n\n".join(text) + "\n"
