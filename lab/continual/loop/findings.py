"""Derive the public Round 12 evidence from portable arrays, without a training runtime."""

import json

import numpy as np

from . import (
    archive,
    assess,
    confidence,
    development,
    effects,
    exercises,
    interrupt,
    joint,
    lookahead,
    opportunities,
    packets,
    preference,
    reconsider,
    rejoin,
    retention,
    scale,
    slopes,
    statistics,
    streaming,
    suffix,
    timing,
    wiring,
)


def write_json(path, x, *, check):
    text = json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if check:
        if path.read_text() != text:
            raise ValueError(f"{path} is out of date")
    else:
        path.write_text(text)


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def pairs(a, b):
    return {str(k): float(v) for k, v in zip(a, b, strict=True)}


def calibration(records, alternatives):
    """Report each decision at its actual horizon, including ties and the cold start."""
    result = []
    for d, lag in enumerate(archive.DELAYS):
        metrics = assess.metrics(records[:, :, d], alternatives[:, :, d])

        def summarize(select, metrics=metrics):
            return {k: mean(x[..., select]) for k, x in metrics.items()}

        costs = metrics["brier"]
        advantages = {k: statistics.effect(metrics[k + "_brier"], costs) for k in ("rate", "body", "chance")}
        advantages["within"] = statistics.effect(metrics["shuffle_cost"], np.zeros_like(costs))
        # Compare absolute error estimates to a constant learned on all other fits.
        errors = metrics["miss"]
        rates = errors.mean((1, 2, 3))
        rates = (rates.sum() - rates) / (len(rates) - 1)
        advantages["miss"] = statistics.effect((rates[:, None, None, None] - errors) ** 2, metrics["error_mse"])
        bins = [0.25, 0.4, 0.5, 0.6, 0.75]
        result.append(
            {
                "delay": lag,
                "first": summarize(0),
                "later": summarize(slice(1, None)),
                "all": summarize(slice(None)),
                "effects": advantages,
                "bins": bins,
                "reliability": confidence.reliability(metrics["p"], metrics["wins"], bins),
            }
        )
    return result


def confirmed_retention():
    cue, free, predicted = retention.read()
    rows = {}
    for i, case in enumerate(retention.CASES):
        row = []
        for j, gap in enumerate(retention.GAPS):
            c = cue[i, :, j]
            x = free[i, :, j]

            def score(arm, phase=0, x=x):
                return x[:, interrupt.ARMS.index(arm), :, phase, 0]

            tests = {
                arm: statistics.effect(score("free"), score(arm)) for arm in ("opposite", "blind", "coast", "replay")
            }
            row.append(
                {
                    "gap": gap,
                    "cue": statistics.effect(c[..., 0], c[..., 1]),
                    "neutral": statistics.effect(c[..., 0], c[..., 2]),
                    "active": mean(score("free")),
                    "recovery": mean(score("free", 1)),
                    "effects": tests,
                    "free": pairs(interrupt.ARMS, x[..., 0, 0].mean((0, 2))),
                    "recovered": pairs(interrupt.ARMS, x[..., 1, 0].mean((0, 2))),
                }
            )
        rows[case] = row
    stages = []
    for i, step in enumerate(retention.PREDICTORS):
        a = predicted[:, i]
        tail = a[:, 2]
        stages.append(
            {
                "step": step,
                "first": pairs(retention.PRED_FIELDS, a[:, 0].mean((0, 1))),
                "late": pairs(retention.PRED_FIELDS, tail.mean((0, 1))),
                "over_stationary": statistics.effect(tail[..., 1], tail[..., 0]),
                "over_prior": statistics.effect(tail[..., 4], tail[..., 3]),
                "motion_change": statistics.effect(tail[..., 0], predicted[:, 0, 2, ..., 0]),
            }
        )
    return {"control": rows, "prediction": stages}


def repeated():
    return {
        "primary": statistics.primary(),
        "stages": statistics.stages(),
        "post": statistics.online(),
        "calibration": {k: calibration(*assess.read(study=k)) for k in assess.STUDIES},
        "retention": confirmed_retention(),
    }


def measurement(name, root=development.ROOT):
    with np.load(root / "trials" / (name + ".npz"), allow_pickle=False) as raw:
        return {k: raw[k] for k in raw}


def measured_price(key, root):
    fixed = measurement(key + "3072-reprice", root)
    fresh = measurement(key + "3072-opportunities", root)
    if not all(np.array_equal(fixed[k], fresh[k]) for k in ("source", "prices", "seeds", "bodies", "delays", "checks")):
        raise ValueError("Different time, prices or bodies in repricing comparison")
    result = []
    for j, cost in enumerate(opportunities.PRICES):
        valuations = fresh["values"][j]
        x = fresh["control"][j]
        low, high = opportunities.by_request(valuations)
        if not np.allclose(x[..., 0, 5, None], x[..., 1:3, 5], atol=1e-8, rtol=0.0):
            raise ValueError("Unmatched clock allocations")
        result.append(
            {
                "price": cost,
                "probability": mean(fixed["values"][..., j, 0]),
                "actual_probability": mean(x[..., 0, 6]),
                "used": mean(x[..., 0, 5]) - 1,
                "motor_change": mean(fixed["values"][..., j, 2]),
                "effect": mean(valuations[..., 4]),
                "low": float(low),
                "high": float(high),
                "score": pairs(fresh["methods"], x[..., 0].mean((0, 1, 2))),
                "net": pairs(
                    fresh["methods"], (x[..., 0] - (x[..., 5] - 1) * float(fresh["cost"]) * cost).mean((0, 1, 2))
                ),
            }
        )
    return result


def by_age(key, root):
    """Compare calls at the same body, lag and check time. Count the decision before observing the branch."""
    at = opportunities.PRICES.index(0.25)
    trial = measurement(key + "3072-opportunities", root)
    fixed = measurement(key + "3072-reprice", root)
    x = trial["values"][at]
    same = fixed["values"][..., at, :]
    if not np.allclose(x[..., 0], same[..., 0], atol=1.0e-7, rtol=0.0):
        raise ValueError("Repricing did not reproduce the original history")
    out = {}
    for label, mask in (("early", trial["checks"] < 32), ("late", trial["checks"] >= 32)):
        selected = x[:, :, :, mask]
        # by_request flattens the final start/check pair. Move checks up
        # and add a singleton so a comparison cannot cross check times.
        low, high = opportunities.by_request(selected.swapaxes(-2, -3)[..., None, :])
        estimated = 0.025 * mean(same[:, :, :, mask, 1]) if key in ("ae", "aq", "bf", "bg", "bj", "bk", "bl") else None
        out[label] = {
            "predicted": estimated,
            "measured": mean(selected[..., 4]),
            "low": float(low),
            "high": float(high),
        }
    return out


def comparison(data):
    """How often the controller could use competing, causally informative observations."""
    checks, budget = data["probes"], data["budget"]
    report = []
    for d, lag in enumerate(data["delays"]):
        depth = 1 + int(lag > 0)
        if checks.shape[4] <= depth:
            raise ValueError("No informative probe")
        if np.any(np.ptp(checks[:, d, :, :, :depth, :, 1], axis=-1) != 0):
            raise ValueError("Common motor history had inconsistent physical outcomes")
        x = checks[:, d, :, :, depth]
        costs = budget[:, d]
        reached = (costs > depth).sum(-1) >= 2
        report.append(
            dict(
                delay=int(lag),
                depth=depth + 1,
                compared=mean(reached),
                windows=int(reached.size),
                used=int(reached.sum()),
                predicted_range=mean(np.ptp(x[..., 0], axis=-1)),
                miss=mean(abs(x[..., 0] - x[..., 1])),
                **suffix.compare(x[..., 0], x[..., 1]),
            )
        )
    return report


def directions(data):
    if not np.array_equal(data["fields"], lookahead.FIELDS) or not np.array_equal(data["modes"], lookahead.MODES):
        raise ValueError("Unrecognized direction test")
    out = {}
    for mode, x in zip(lookahead.MODES, data["values"], strict=True):
        compared = x[..., 0] >= 2
        distinct = x[..., 1] > 0
        if np.any(distinct & ~compared) or np.any(x[..., 9]) or not np.allclose(x[..., 10], x[..., 6] - x[..., 7]):
            raise ValueError("Inconsistent direction or sham control")
        out[mode] = {
            "total": int(compared.size),
            "usable": int(compared.sum()),
            "different": int(distinct.sum()),
            "eligible": pairs(lookahead.FIELDS, x[distinct].mean(0)) if distinct.any() else None,
            "all": pairs(lookahead.FIELDS, x.reshape(-1, len(lookahead.FIELDS)).mean(0)),
        }
    return out


def methods(name, data):
    fields = list(data["fields"])
    x = data["values"]
    if name.endswith(("-static", "-wait")) or development.plan()[name].program == "streaming":
        x = np.moveaxis(x, 2, 0)
    if x.shape[1] != len(streaming.MAIN) or x.shape[-1] != len(fields) or x.shape[0] != len(data["methods"]):
        raise ValueError(f"Unexpected axes in {name}")
    score = {}
    for method, a in zip(data["methods"], x, strict=True):
        row = pairs(fields, a.mean((0, 1, 2)))
        row["bodies"] = pairs(streaming.MAIN, a[..., 0].mean((1, 2)))
        row["margins"] = a[..., 0].mean((0, 2)).tolist()
        row["mean"] = row.get("reward", row.get("mean"))
        score[str(method)] = row
    return score


def packet_summary(samples):
    """Keep clock, delay and arrival group separate from the training seed."""
    answer = {}
    for j, key in enumerate(packets.CLOCKS):
        x = samples[:, :, j]
        score = x[..., 0].mean((2, 4))
        tapes = score.mean(-1)
        answer[key] = {
            "scores": {m: pairs(packets.FIELDS, x[:, i].mean((0, 1, 2, 3))) for i, m in enumerate(packets.METHODS)},
            "timings": {m: score[:, i].mean(0).tolist() for i, m in enumerate(packets.METHODS)},
            "groups": {m: tapes[:, i].tolist() for i, m in enumerate(packets.METHODS)},
            "wins": {m: int((tapes[:, 0] > tapes[:, i]).sum()) for i, m in enumerate(packets.METHODS) if i},
        }
    return answer


def pilot_summary(meta, root=development.ROOT):
    overview, results, orders, altered, suffixes = {}, {}, {}, {}, {}
    for key in ["reference", *development.DIRECT]:
        d = measurement(key, root)
        names = d["cases"] if key == "reference" else development.plan()[key].models
        for method, x in zip(names, d["values"], strict=True):
            main = x[: len(streaming.MAIN)]
            row = {
                "mean": mean(main[..., 0]),
                "margins": main[..., 0].mean((0, 2)).tolist(),
                "bodies": pairs(archive.BODIES, x[..., 0].mean((1, 2))),
                "early": mean(main[..., 1]),
                "late": mean(main[..., 2]),
            }
            if method in overview and overview[method] != row:
                raise ValueError("Disagreement on a repeated development point")
            overview[str(method)] = row
    for name, e in development.plan().items():
        if e.program in ("streaming", "compute", "path_check", "future_check"):
            d = measurement(name, root)
            results[name] = methods(name, d)
            if name.endswith("-depth") and e.models[0] not in suffix.FOLLOWUP:
                orders[name] = comparison(d)
        if e.program == "lookahead":
            altered[name] = directions(measurement(name, root))
        if e.program == "suffix":
            key = e.models[0]
            suffixes[key] = suffix.summary(root / "trials" / f"{name}.npz", key, meta["pilots"][key]["sha256"])
    sizing = measurement("scale", root)
    curves = {
        case: a[..., 0].mean((0, 2, 3, 4)).tolist() for case, a in zip(scale.CASES, sizing["values"], strict=True)
    }
    drift = measurement("shift-metric", root)
    shifts = {
        key: pairs(drift["cases"], x[..., 0].mean(1))
        for key, x in zip(development.plan()["shift-metric"].models, drift["values"], strict=True)
    }
    rehearsed = measurement("forecast", root)
    forecasts = {
        key: pairs(retention.PRED_FIELDS, x[:, 2].mean((0, 1)))
        for key, x in zip(exercises.REHEARSAL, rehearsed["values"], strict=True)
    }
    recall = measurement("recall", root)
    memory_rows = {}
    for i, key in enumerate(exercises.RECALL):
        memory_rows[key] = {
            "cue": recall["memory"][i, ..., 3].mean((0, 2)).tolist(),
            "moving": [pairs(interrupt.ARMS, x[..., 0, 0].mean(1)) for x in recall["interrupt"][i].mean(0)],
        }
    confidence_rows = {}
    for k in ("l", "n"):
        raw = measurement("conf-" + k, root)
        values = confidence.metrics(raw["data"], raw["options"])
        confidence_rows[k] = {field: mean(a) for field, a in values.items()}
    interrupted = root / "trials" / "rejoin.npz"
    events = {}
    for letter in development.PACKET_PILOTS:
        d = measurement(letter + "-packets", root)
        packets.validate(d)
        events[letter] = {
            clock: {
                method: pairs(packets.FIELDS, row.mean((0, 1, 2)))
                for method, row in zip(packets.METHODS, d["values"][:, j], strict=True)
            }
            for j, clock in enumerate(packets.CLOCKS)
        }
    repeats = {}
    for letter in ("ba", "bb"):
        samples = []
        for group in packets.REPEATS:
            name = f"{letter}-tape-{group}"
            if name in development.plan():
                d = measurement(name, root)
                packets.validate(d, group)
                if d["source"] != archive.digest(exercises.checkpoint(letter + "3072", root)):
                    raise ValueError("The arrival repeat changed the checkpoint")
                samples.append(d["values"])
        if len(samples) == len(packets.REPEATS):
            repeats[letter] = packet_summary(np.stack(samples))
    goals = preference.summarize(measurement("preference", root), root) if "preference" in development.plan() else None
    impact_study = (
        effects.summarize(measurement("effects", root), effects.pilots(root))
        if "effects" in development.plan()
        else None
    )
    no_packet = measurement("reconsider", root) if "reconsider" in development.plan() else None
    paired = measurement("joint", root) if "joint" in development.plan() else None
    motors = None
    if "wiring" in development.plan():
        data = measurement("wiring", root)
        wiring.validate(data, {k: exercises.model(k, root)[0] for k in wiring.PILOTS}, wiring.STARTS)
        motors = wiring.summary(data, wiring.STARTS)
    return {
        "wiring": motors,
        "direct": overview,
        "methods": results,
        "comparison": orders,
        "interventions": altered,
        "suffix": suffixes,
        "events": events,
        "arrival_repeats": repeats,
        "preference": goals,
        "effects": impact_study,
        "slopes": slopes.summarize(measurement("slopes", root), slopes.pilots(root))
        if "slopes" in development.plan()
        else None,
        "joint": joint.summarize(paired, joint.pilots(root)) if paired is not None else None,
        "joint_examples": joint.examples(paired) if paired is not None else None,
        "credit": joint.summarize(measurement("credit", root), joint.memory_pilots(root), own=joint.MEMORY_OWN)
        if "credit" in development.plan()
        else None,
        "order": joint.summarize(measurement("order", root), joint.order_pilots(root), own=joint.ORDER_OWN)
        if "order" in development.plan()
        else None,
        "screen": effects.summarize(measurement("screen", root), joint.screen_pilots(root))
        if "screen" in development.plan()
        else None,
        "correction": joint.summarize(
            measurement("correction", root), joint.correction_pilots(root), own=joint.CORRECTION_OWN
        )
        if "correction" in development.plan()
        else None,
        "private": reconsider.summarize(no_packet, root) if no_packet is not None else None,
        "opportunity": reconsider.diagnostics(no_packet) if no_packet is not None else None,
        "scale": curves,
        "shift": shifts,
        "forecast": forecasts,
        "recall": memory_rows,
        "confidence": confidence_rows,
        "rejoin": rejoin.summary(interrupted),
        "impact": rejoin.projection_effect(interrupted),
        "by_age": {k: by_age(k, root) for k in development.PRICE},
        "timing": {k: measured_price(k, root) for k in development.PRICE},
    }


def latencies():
    data = timing.model_latency.read(timing.SAMPLES)
    timing.validate(data, development.ROOT)
    return {k: timing.summary(data, k) for k in timing.CASES}
