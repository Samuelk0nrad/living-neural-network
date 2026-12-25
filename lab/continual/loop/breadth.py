"""What would changing the number of examined actions buy on the same recorded questions?"""

from itertools import combinations

import numpy as np

from . import archive, cohort, consequence, effects, statistics


def curve(predictions, outcomes):
    """Average over subsets, always including action zero. Preserve every question."""
    prediction = np.asarray(predictions, float)
    score = np.asarray(outcomes, float)
    if (
        prediction.shape != score.shape
        or not prediction.size
        or prediction.ndim < 2
        or prediction.shape[-1] != effects.ACTIONS
        or not np.isfinite(prediction).all()
        or not np.isfinite(score).all()
    ):
        raise ValueError("Expected seven finite actions on each question")
    a = prediction - prediction[..., :1]
    b = score - score[..., :1]
    out = {k: np.zeros_like(a) for k in ("predicted", "realized", "possible")}
    for count in range(1, effects.ACTIONS):
        groups = list(combinations(range(1, effects.ACTIONS), count))
        for group in groups:
            selection = [0, *group]
            proposed, actual = a[..., selection], b[..., selection]
            highest = proposed.max(-1)
            ties = proposed == highest[..., None]
            out["predicted"][..., count] += highest
            out["realized"][..., count] += (actual * ties).sum(-1) / ties.sum(-1)
            out["possible"][..., count] += actual.max(-1)
        for series in out.values():
            series[..., count] /= len(groups)
    out["optimism"] = out["predicted"] - out["realized"]
    return out


def allocate(probability):
    """Split half the searches across starts, holding body, delay and age fixed."""
    p = np.asarray(probability, float)
    if p.ndim != 3 or not p.size or p.shape[1] % 2 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected probabilities for an even number of starts for each body and age")
    n = p.shape[1] // 2
    midpoint = np.partition(p, n - 1, axis=1)[:, n - 1 : n]
    lower = p < midpoint
    boundary = p == midpoint
    share = (n - lower.sum(axis=1, keepdims=True)) / boundary.sum(axis=1, keepdims=True)
    return lower + share * boundary


def measure(forecast, score, p):
    result = curve(forecast, score)
    if result["realized"].shape[:-1] != p.shape:
        raise ValueError("Start axes differ")
    curves = {k: v.mean((0, 1, 2)) for k, v in result.items()}
    old = effects.choice(forecast, score)
    for k, expected in {
        "predicted": old["predicted_gain"],
        "realized": old["gain"],
        "possible": old["possible"],
    }.items():
        np.testing.assert_allclose(curves[k][-1], expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(curves["realized"][1], old["challengers"]["single_gain"], atol=1e-10, rtol=0)
    mass = allocate(p)
    advantage = mass - 0.5
    for k in ("realized", "possible"):
        curves["targeted_" + k] = float((result[k][..., -1] * advantage).mean())
    # The unsearched half always keeps the command. An improvement over
    # assigning searches at random can still be a loss against doing none.
    gain = result["realized"][..., -1]
    curves["random_vs_direct"] = float(0.5 * gain.mean())
    curves["targeted_vs_direct"] = float((mass * gain).mean())
    return curves


def block(series, i):
    data = consequence.read(series, i, "native")
    practice = consequence.read(series, i, "practice")
    scores = data["trace"].mean(-1)
    results = {}
    for j, method in enumerate(series.cases):
        lags = []
        for d in range(len(archive.DELAYS)):
            own = measure(data["forecast"][j, :, d], scores[j, :, d], data["belief"][j, :, d, ..., 0])
            common = curve(data["common"][j, :, d], scores[0, :, d])
            own["common"] = common["realized"].mean((0, 1, 2))
            lags.append(own)
        results[method] = {k: np.stack([r[k] for r in lags]) for k in lags[0]}
        # Practice draws a motor delay per life. Pool these delays across
        # the eight layouts, starts and ages on each actor's own visits.
        generated = curve(practice["forecast"][0, j], practice["trace"][0, j].mean(-1, dtype=float))
        for field in ("realized", "predicted", "possible"):
            results[method]["practice_" + field] = generated[field].mean((0, 1, 2))
    return results


def describe(rows):
    if len(rows) != len(cohort.FITS):
        raise ValueError("Expected a complete set of training blocks")
    stacked = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    out = {k: v.mean(0).tolist() for k, v in stacked.items()}
    for k in ("realized", "common", "practice_realized"):
        out[k + "_change"] = statistics.effect(stacked[k][..., -1], stacked[k][..., 1])
    for k in ("targeted_realized", "targeted_possible", "random_vs_direct", "targeted_vs_direct"):
        out[k + "_change"] = statistics.effect(stacked[k], np.zeros_like(stacked[k]))
    return out


def summary():
    out = {}
    for name, spec in consequence.SERIES.items():
        rows = [block(spec, i) for i in cohort.FITS]
        out[name] = {k: describe([r[k] for r in rows]) for k in spec.cases}
    return out


def results(studies):
    from .tables import estimate, label, number, table

    text = [
        "# What if the model considered more actions?",
        "[Protocol and interpretation](breadth-design.md) · [Real control and probabilities](consequences.md) · [Overview](README.md)",
        "An immediate motor command costs no extra search. We ask how the same forecast would compare that command with one through six random alternatives. We average all subsets of each size. Each question starts on the network's real trajectory. The best actual outcome is known only after the experiment. Scores are changes in mean reward over the next 160 ms, including the first 40 ms of motor lag when present. Simulation and forecast time are free in this diagnostic.",
        "Each study compares six alternatives against one, then repeats the comparison on new practice worlds. The third table tests where to allocate a limited number of searches. The fourth separates the full curves by motor delay and controller. All intervals are descriptive 95% resamples of twelve paired training blocks.",
    ]
    for name, rows in studies.items():
        text.extend(
            [
                "## "
                + {
                    "first": "Action effects",
                    "combined": "Changing goals and action effects",
                    "scaled": "Longer practice",
                }[name],
                "### Do another five alternatives improve the choice?",
                "Each change subtracts the result with a single challenger. Own uses the candidate's trajectories. Parent uses the same fixed controller for all histories and subsequent actions. Positive counts training blocks where trying more actions helped on the candidate's trajectories.",
                table(
                    "Method|Own, one|Own, six|Own change|Positive|Parent change",
                    (
                        (
                            label(k),
                            number(np.mean(row["realized"], axis=0)[1], 6),
                            number(np.mean(row["realized"], axis=0)[-1], 6),
                            estimate(row["realized_change"], 6),
                            row["realized_change"]["positive"],
                            estimate(row["common_change"], 6),
                        )
                        for k, row in rows.items()
                    ),
                ),
                "### Does the result differ in fresh practice worlds?",
                "Use the same controller on new lives from its training simulator. Compare each forecast on that controller’s own histories. These eight layouts have their own dynamics and scoring scale. This comparison pools the motor delays sampled for individual lives.",
                table(
                    "Method|Realized, one|Realized, six|Change|Predicted, six|Possible, six",
                    (
                        (
                            label(k),
                            number(row["practice_realized"][1], 6),
                            number(row["practice_realized"][6], 6),
                            estimate(row["practice_realized_change"], 6),
                            number(row["practice_predicted"][6], 6),
                            number(row["practice_possible"][6], 6),
                        )
                        for k, row in rows.items()
                    ),
                ),
                "### Could the model tell when to spend more?",
                "At each measurement time, try six alternatives on half the starts, either at random or on those with the lowest confidence. Match body, delay, time and model. Direct always keeps its command. All gains include the unsearched half. A positive targeted minus random difference can mean fewer bad choices even when both searches lose to Direct. Possible uses the true best outcome on each searched start. These comparisons use information across lives for analysis only.",
                table(
                    "Method|Random − direct|Targeted − direct|Targeted − random|Positive vs direct|Possible gain, targeted − random",
                    (
                        (
                            label(k),
                            estimate(row["random_vs_direct_change"], 6),
                            estimate(row["targeted_vs_direct_change"], 6),
                            estimate(row["targeted_realized_change"], 6),
                            row["targeted_vs_direct_change"]["positive"],
                            estimate(row["targeted_possible_change"], 6),
                        )
                        for k, row in rows.items()
                    ),
                ),
                "### Forecasts and measured outcomes",
                "The zero-alternative column always keeps the command. Predicted is the claimed improvement, realized is its measured value, possible is the gain from knowing the best outcome and optimism is predicted minus realized. Parent uses the same reference history and command across all rows in the series.",
                table(
                    "Method|Lag|Gain|0|1|2|3|4|5|6",
                    (
                        (
                            label(k),
                            lag,
                            "Parent" if field == "common" else label(field),
                            *(number(v, 6) for v in row[field][d]),
                        )
                        for k, row in rows.items()
                        for d, lag in enumerate(archive.DELAYS)
                        for field in ("predicted", "realized", "possible", "optimism", "common")
                    ),
                ),
            ]
        )
    return "\n\n".join(text) + "\n"
