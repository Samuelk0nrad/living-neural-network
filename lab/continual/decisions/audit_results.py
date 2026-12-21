"""Validate the exact driving trajectories and measure the cost of each counterfactual choice."""

import json
from itertools import product

import numpy as np

from .. import transfer_results
from ..attention.scale_choice import table
from . import audit, confirm, data, selection, study

EXTRA = {"fixed8": "Fixed 8 (CPU)", "adaptive": "Adaptive 8/16 (CPU)"}
LABELS = {**study.NAMES, **EXTRA}
LABELS["zero"] = "Same menus vs zero"


def references(archive, protocol):
    """Match the driver, every observer and all visits against the independent control results."""
    if protocol is None:
        selection.validate(archive)
        main = selection.original_runs()
        records = [*main, *archive["runs"]]
        files = {(r["case"], r["init"]): r["sha256"] for r in records}
        drivers = {(r["case"].removeprefix("original-"), r["init"]): r for r in main}
    else:
        confirm.summarize(archive, protocol)
        method, model = study.CASES[protocol.chosen]
        roles = {"control": "original", "candidate": method, "zero": "zero", "fixed8": "fixed8", "adaptive": "adaptive"}
        files = {
            (roles[r["case"]] + "-" + model, r["init"]): r["sha256"] for r in archive["runs"] if r["case"] in roles
        }
        drivers = {(model, r["init"]): r for r in archive["runs"] if r["case"] == "control"}
    return files, drivers


def _check(values, n):
    if any(not np.isfinite(array).all() for array in values.values()):
        raise ValueError("Nonfinite decision measurements")
    for field in ("best_rate", "zero_rate", "flat", "failure"):
        rates = values[field]
        if np.any((rates < 0) | (rates > 1) | (rates * n % 1 != 0)):
            raise ValueError("Invalid choice or failure frequencies")
    if np.any((values["rank"] < 0) | (values["rank"] > 1)):
        raise ValueError("Invalid rank")
    if np.any(values["best_rate"] < values["flat"][..., None]):
        raise ValueError("An all-tied set must give every observer a best choice")
    for field in ("menu_regret", "random_regret", "zero_regret", "no_failure_regret", "endpoint_regret"):
        if np.any((values[field] < 0) | (values[field] > 2)):
            raise ValueError("Invalid cost")
    if any((values[k] < 0).any() for k in ("motion_mse", "reward_mse")):
        raise ValueError("Invalid forecast error")
    if np.any(values["no_failure_regret"] > values["menu_regret"] + 1e-14):
        raise ValueError("Wrong failure-free subset")
    if not np.allclose(values["menu_regret"] + values["realized"], values["best"][..., None], atol=1e-14, rtol=0):
        raise ValueError("Observers disagree on the actual best available return")


def summarize(raw, archive, protocol=None):
    """Recover model, initialization, body, delay, decision and observer axes."""
    cfg = audit.settings("development" if protocol is None else "fresh", protocol)
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(cfg)).items()):
        raise ValueError("Unexpected headings, observers or decision schedule")
    files, drivers = references(archive, protocol)
    return measurements(raw, cfg, files, drivers)


def measurements(raw, cfg, files, drivers):
    """Apply identical checks to each observer, including the physics-only checkpoint."""
    shared, observations = [], []
    for (model, i, body), run in zip(audit.keys(cfg), raw["runs"], strict=True):
        expected = {k: files[k + "-" + model, i] for k in cfg["observers"]}
        if (run["phase"], run["model"], run["init"], run["body"], run["sha256"], run["seeds"]) != (
            cfg["phase"],
            model,
            i,
            body,
            expected,
            cfg["seeds"][cfg["inits"].index(i)],
        ):
            raise ValueError("Different driver, observer or initial conditions")
        for timing, (digest, common, scores) in zip(("trials", "delayed"), run["rows"], strict=True):
            visits = [v for v in drivers[model, i][timing] if v["body"] == body]
            if digest != audit.fingerprint(visits):
                raise ValueError("Inspecting alternatives changed the driving visit")
            shared.append(common)
            observations.append(scores)
    shape = tuple(len(cfg[k]) for k in ("models", "inits", "bodies", "delays"))
    values = {}
    for records, fields, extra in ((shared, audit.COMMON, ()), (observations, audit.SCORES, (len(cfg["observers"]),))):
        x = np.asarray(records, dtype=float)
        if x.shape != (np.prod(shape), len(audit.CHECKS), *extra, len(fields)):
            raise ValueError("Missing or repeated decision measurements")
        values.update(
            zip(fields, np.moveaxis(x.reshape(*shape, len(audit.CHECKS), *extra, len(fields)), -1, 0), strict=True)
        )
    _check(values, len(cfg["seeds"][0]))
    return cfg, values


def by_fit(summary, metric, observer=None, *, body=None, model=None, delay=None, width=None):
    """One equally weighted value per independent training seed."""
    cfg, values = summary
    if (metric in audit.SCORES) != (observer is not None):
        raise ValueError("Observer must match the measure")
    x = values[metric]
    if observer is not None:
        x = x[..., cfg["observers"].index(observer)]
    for axis, entry, labels in ((0, model, cfg["models"]), (2, body, cfg["bodies"]), (3, delay, cfg["delays"])):
        if entry is not None:
            x = x.take([labels.index(entry)], axis=axis)
    if width is not None:
        if width not in (19, 21):
            raise ValueError("Unexpected number of actions")
        x = x.take([j for j, t in enumerate(cfg["checks"]) if 19 + 2 * (t % 2) == width], axis=4)
    if metric == "no_failure_regret":
        cost = by_fit(summary, "failure", body=body, model=model, delay=delay, width=width)
        if np.any(cost == 1):
            raise ValueError("Empty subset with no failures")
        return x.mean(axis=(0, 2, 3, 4)) / (1 - cost)
    return x.mean(axis=(0, 2, 3, 4))


def interval(summary, method, ref, **filters):
    diff = by_fit(summary, "menu_regret", method, **filters) - by_fit(summary, "menu_regret", ref, **filters)
    draws = np.random.default_rng(8118).integers(len(diff), size=(20000, len(diff)))
    low, high = np.percentile(diff[draws].mean(1), [2.5, 97.5])
    return {"gain": float(diff.mean()), "low": float(low), "high": float(high), "wins": int(sum(diff < 0))}


def best_when_different(best, flat):
    """Pool equal-sized sets of decisions before removing those where all actions tie."""
    return (best - flat) / (1 - flat) if flat < 1 else None


def endpoint_test(summary):
    """Keep the original goal estimate but give it both measured sensor vectors per action."""
    cfg, values = summary
    (method,) = [m for m in cfg["observers"] if m in data.METHODS[1:]]
    observer = cfg["observers"].index(method)
    lines = [
        "## Where would perfect movement forecasts help?",
        "",
        f"For {LABELS[method]}, replace the predicted readings with the actual",
        "readings at 80 and 160 ms. Keep the reward estimator and its history",
        "fixed. No true rewards are supplied until after the choice. This",
        "offline comparison cannot separate uncertainty about the goal from",
        "reward information missing in the sensors, such as a crash between",
        "readings. A negative change in regret favors measured readings.",
        "",
        "The last two columns show how often at least one alternative caused",
        "a fall or crash and what fraction of all missed reward came from",
        "those sets under the original predictions. A risky alternative can",
        "be present even if the chosen command was safe. All starts count.",
        "",
        table("Body", "Regret", "Measured readings", "Change", "Lower fits", "Risky sets", "Share of regret"),
        table("---", *(["---:"] * 6)),
    ]
    for body in (*cfg["bodies"], None):
        prediction = by_fit(summary, "menu_regret", method, body=body)
        measured = by_fit(summary, "endpoint_regret", method, body=body)
        # This archive field includes a zero for each risky set. Use its unconditional
        # mean here, unlike the conditional cost returned by by_fit for that field.
        subset = slice(None) if body is None else cfg["bodies"].index(body)
        safe = values["no_failure_regret"][:, :, subset, ..., observer].mean()
        share = max(0, 1 - safe / prediction.mean()) if prediction.mean() else None
        lines.append(
            table(
                transfer_results.NAMES[body] if body else "All seven",
                f"{prediction.mean():.6f}",
                f"{measured.mean():.6f}",
                f"{(measured - prediction).mean():+.6f}",
                f"{sum(measured < prediction)}/{len(prediction)}",
                f"{by_fit(summary, 'failure', body=body).mean():.2%}",
                "—" if share is None else f"{share:.2%}",
            )
        )
    return lines


def report(summary):
    cfg, v = summary
    n = len(cfg["inits"])
    methods = cfg["observers"]
    phase = cfg["phase"]
    total = v["best"].size * len(cfg["seeds"][0])
    lines = [
        "# What did the model leave on the table? · " + ("Development" if phase == "development" else "Fresh runs"),
        "",
        f"**{total:,} identical decision points per observer.** The original GPU",
        "model drove each matching body. Observers received the same real",
        "history and candidates. They had to choose before we tried each one",
        "twice on an independent copy. The driver completed the original visit",
        "with its recorded scores, crash count and proposal budget unchanged.",
        "",
        "Regret is the 160 ms mean reward lost against the best command in",
        "that set. Lower is better. Full visits allow replanning every 80 ms.",
        "On development data the nine architectures each have their own driver.",
        "A model only competes against others on the same recorded histories.",
        "",
        f"Random choice costs {v['random_regret'].mean():.6f} reward on average. Zero drive costs",
        f"{v['zero_regret'].mean():.6f}. All actions tie in {v['flat'].mean():.2%} of sets. At least one",
        f"branch crashes or falls in {v['failure'].mean():.2%} of sets. All sets count.",
        "",
        "## Choice and forecast quality",
        "",
        "Best includes true ties. Best when different excludes decisions",
        "where every command tied. If some commands tie for the highest",
        "reward, any of those counts. Rank gives half credit to ties and compares",
        "every pair. Errors are root mean squared errors in movement and reward",
        "relative to zero drive. The perfect-endpoint check scores the measured",
        "positions after prediction. This diagnostic is unavailable during control.",
        "",
        table(
            "Observer",
            "Regret",
            "Best",
            "Best when different",
            "Rank",
            "Movement error",
            "Reward gap error",
            "Perfect endpoints",
            "No failures",
        ),
        table("---", *(["---:"] * 8)),
    ]
    for m in methods:
        means = {k: by_fit(summary, k, m).mean() for k in audit.SCORES}
        conditional = best_when_different(means["best_rate"], v["flat"].mean())
        lines.append(
            table(
                LABELS[m],
                f"{means['menu_regret']:.6f}",
                f"{means['best_rate']:.2%}",
                "—" if conditional is None else f"{conditional:.2%}",
                f"{means['rank']:.2%}",
                f"{np.sqrt(means['motion_mse']):.5f}",
                f"{np.sqrt(means['reward_mse']):.5f}",
                f"{means['endpoint_regret']:.6f}",
                f"{means['no_failure_regret']:.6f}",
            )
        )
    lines += [
        "",
        "## How much did the choice cost change?",
        "",
        "Negative means lower regret. Resample whole training seeds 20,000",
        "times after averaging all starts, timings, bodies and architectures",
        "within each seed. Intervals are descriptive and unadjusted for",
        "the number of tests. The 19-action decisions fall at different times",
        "than the 21-action decisions. Their difference cannot isolate set size.",
        "",
        table(
            "Observer",
            "Against",
            "Change",
            "95% interval",
            "Lower fits",
            "Ordinary",
            "40 ms",
            "19 actions",
            "21 actions",
        ),
        table("---", "---", *(["---:"] * 7)),
    ]
    for m, ref in product(methods, ("original", "zero")):
        if m == "original" or (ref == "zero" and m == "zero"):
            continue
        d = interval(summary, m, ref)
        changes = [
            interval(summary, m, ref, **condition)["gain"]
            for condition in ({"delay": 0}, {"delay": 40}, {"width": 19}, {"width": 21})
        ]
        lines.append(
            table(
                LABELS[m],
                LABELS[ref],
                f"{d['gain']:+.6f}",
                f"[{d['low']:+.6f}, {d['high']:+.6f}]",
                f"{d['wins']}/{n}",
                *[f"{v:+.6f}" for v in changes],
            )
        )
    for axis, label, keys in (("body", "Body", cfg["bodies"]), ("model", "Predictor", cfg["models"])):
        if len(keys) == 1:
            continue
        lines += [
            "",
            "## Regret by " + label.lower(),
            "",
            table(label, *[LABELS[m] for m in methods]),
            table("---", *(["---:"] * len(methods))),
        ]
        for val in keys:
            averages = [by_fit(summary, "menu_regret", m, **{axis: val}).mean() for m in methods]
            lines.append(
                table(
                    transfer_results.NAMES.get(val, val.replace("-", " ").capitalize()), *[f"{a:.6f}" for a in averages]
                )
            )
    if phase == "fresh":
        lines += ["", *endpoint_test(summary)]
    lines += [
        "",
        f"[Full visits]({phase}.md) · [Measured choices](data/{phase}-decisions.json) · [Protocol](protocol.md)",
    ]
    return "\n".join(lines) + "\n"
