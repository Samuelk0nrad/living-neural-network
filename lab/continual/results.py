"""Derive the public dashboard and report summaries from complete paired trials."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

FOLDER = Path(__file__).resolve().parents[2] / "research" / "round-5"
DATA = FOLDER / "data"
STATIC = FOLDER.parents[1] / "lab" / "watch" / "static" / "study.json"
SCREENS = ("rules", "rates", "retention", "recurrent", "gated", "extra", "switch-returns")
OUTCOMES = ("early", "mean", "late", "crashes")


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def unique(pairs):
    """Build a trial index without silently discarding duplicate measurements."""
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate measurement for {key}")
        out[key] = value
    return out


def fields(rows, names=OUTCOMES):
    return {key: fmean(r[key] for r in rows) for key in names}


def paired(pairs):
    """[(training seed, life seed, actual, alternative)] with one record per life."""
    if len({(i, s) for i, s, _, _ in pairs}) != len(pairs):
        raise ValueError("A paired life was counted more than once")
    by_seed = group(pairs, lambda x: x[0])
    diff = [actual - alternative for _, _, actual, alternative in pairs]
    return {
        "n": len(pairs),
        "difference": fmean(diff),
        "wins": sum(d > 0 for d in diff),
        "ties": sum(d == 0 for d in diff),
        "by_init": {str(init): fmean(a - b for _, _, a, b in rows) for init, rows in by_seed.items()},
    }


def returning(visits, key="early"):
    return fmean(v[key] for v in visits if v["no_gap"] is not None)


def methods(runs):
    rows = defaultdict(list)
    for run in runs:
        for life in run["lives"]:
            method = "slow" if life["method"] == "gru_slow" else life["method"]
            rows[f"{run['model']}/{method}"].append((run, life))
    return rows


def memory(runs):
    results = {}
    for key, rows in methods(runs).items():
        visits = [r["visits"] for _, r in rows]
        pairs = [(r["init"], t["seed"], returning(t["visits"]), returning(t["visits"], "no_gap")) for r, t in rows]
        summary = []
        for same in zip(*visits, strict=True):
            metrics = fields(same)
            if same[0]["no_gap"] is not None:
                metrics["no_gap"] = fmean(x["no_gap"] for x in same)
            summary.append(metrics)
        results[key] = {
            "parameters": rows[0][0]["parameters"],
            "visits": summary,
            "return": fmean(x[2] for x in pairs),
            "gap": paired(pairs),
            "source": fmean(r["before"] for r, _ in rows),
            "after": fmean(t["after"] for _, t in rows),
        }
    return results


def progression(runs):
    results = {}
    for key, rows in methods(runs).items():
        pairs = []
        for r, t in rows:
            visits = t["visits"]
            if visits[0]["carried"] != visits[0]["fresh"]:
                raise ValueError("Unmatched starts in the arrival study")
            early = [fmean(v[k]["early"] for v in visits[1:]) for k in ("carried", "fresh")]
            pairs.append((r["init"], t["seed"], *early))
        positions = [
            {k: fmean(v[k]["early"] for v in column) for k in ("carried", "fresh")}
            for column in zip(*(t["visits"] for _, t in rows), strict=True)
        ]
        results[key] = {"visits": positions, **paired(pairs)}
    return results


def control(initial, objective):
    base = unique(((t["name"], t["seed"]), (r["init"], t)) for r in initial["runs"] for t in r["trials"])
    additions = defaultdict(dict)
    for run in objective["runs"]:
        for t in run["trials"]:
            key = t["name"], t["seed"]
            if key not in base or run["init"] != base[key][0]:
                raise ValueError("Unpaired objective test")
            prefix = "motion" if run["motion"] else "absolute"
            if prefix in additions[key]:
                raise ValueError("Repeated reward forecast")
            additions[key][prefix] = t["slow"]
            additions[key][prefix + "_frozen"] = t["frozen"]
    results = {}
    for name, rows in group(base.values(), lambda x: x[1]["name"]).items():
        methods_here = defaultdict(list)
        for init, t in rows:
            more = additions[name, t["seed"]]
            if len(more) != 4:
                raise ValueError("Missing or repeated reward forecast")
            for method, result in {**t["control"], **more}.items():
                methods_here[method].append((init, t["seed"], result, t["control"]["neutral"]))
        scores = {}
        for method, values in methods_here.items():
            pairs = [(i, s, a["mean"], b["mean"]) for i, s, a, b in values]
            scores[method] = {
                **fields([a for _, _, a, _ in values]),
                **paired(pairs),
                "trials": [[s, x] for _, s, x, _ in pairs],
            }
        results[name] = {
            "sensors": rows[0][1]["sensors"],
            "motors": rows[0][1]["motors"],
            **fields([t for _, t in rows], ("reading", "persistence", "reward", "stable_reward")),
            "methods": scores,
        }
    return results


def switches(initial):
    lives = [life for r in initial["runs"] for life in r["lifetimes"]]
    result = {}
    for method in lives[0]["visits"]:
        visits = [life["visits"][method] for life in lives]
        result[method] = [
            {
                **fields(rows),
                "gap": None if rows[0]["no_gap"] is None else fmean(v["early"] - v["no_gap"] for v in rows),
            }
            for rows in zip(*visits, strict=True)
        ]
    return result


def scale(raw):
    results = {}
    for key, runs in group(raw["runs"], lambda run: run["condition"]).items():
        trials = [t for r in runs for t in r["trials"]]
        groups = group(trials, lambda t: t["body"])
        results[key] = {
            **raw["settings"][key],
            "parameters": runs[0]["parameters"],
            "unique": runs[0]["unique"],
            "updates": runs[0]["updates"],
            "source": fmean(s["rmse"] for r in runs for s in r["source"].values()),
            "bodies": {
                name: {
                    **fields(
                        rows,
                        OUTCOMES
                        if "rmse" not in rows[0]
                        else (*OUTCOMES, "rmse", "persistence", "effect_rmse", "no_effect"),
                    ),
                    "n": len(rows),
                }
                for name, rows in groups.items()
            },
        }
    return results


def objectives(raw):
    scores = defaultdict(list)
    for r in raw["runs"]:
        key = ("temporary" if r["temporary"] else "fixed") + ("_varied" if r["varied"] else "")
        for t in r["trials"]:
            scores[key, t["method"], t["name"], t["task"]].append(t)
    return [
        {
            "model": model,
            "method": method,
            "body": name,
            "task": task,
            **fields(rows, (*OUTCOMES, "quarter3", "quarter4")),
        }
        for (model, method, name, task), rows in scores.items()
    ]


def contrast(values, reference):
    """Match paired rows by initialization and body seed, independent of file order."""
    if values.keys() != reference.keys():
        raise ValueError("Mismatched paired trials")
    return paired([(i, s, values[i, s], reference[i, s]) for i, s in sorted(values)])


def confirm_memory(raw):
    results = {}
    for route in ("original", "cable"):
        runs = [{**r, "lives": [t for t in r["lives"] if t["route"] == route]} for r in raw["runs"]]
        summary = memory(runs)
        returns = {
            k: {(r["init"], t["seed"]): returning(t["visits"]) for r, t in rows} for k, rows in methods(runs).items()
        }
        for k, record in summary.items():
            record["vs_frozen"] = contrast(returns[k], returns["base/frozen"])
        summary["switch_gru/slow"]["vs_gru"] = contrast(returns["switch_gru/slow"], returns["gated/slow"])
        results[route] = summary
    return results


def confirm_control(raw):
    grouped = group(raw["runs"], lambda run: run["method"])
    scores, matches, reversals = {}, defaultdict(dict), {}
    for method, runs in grouped.items():
        lives = [(r["init"], t) for r in runs for t in r["lives"]]
        if not lives:
            continue
        scores[method] = {}
        for i, name in enumerate(raw["bodies"]):
            rows = [(j, t["seed"], [v for v in t["visits"] if v["body"] == i]) for j, t in lives]
            matches[name][method] = unique(((j, s), fmean(v["mean"] for v in visits)) for j, s, visits in rows)
            visits = [v for _, _, rows_in_life in rows for v in rows_in_life]
            returns = [v["early"] - v["no_gap"] for v in visits if v["no_gap"] is not None]
            scores[method][name] = {**fields(visits), "gap": fmean(returns) if returns else None}
    for method, bodies in scores.items():
        for name, result in bodies.items():
            test = matches[name]
            result["comparison"] = contrast(test[method], test["neutral"])
            result["vs_frozen"] = contrast(test[method], test["motion_frozen"])
    for sensors, motors in raw["reversal_layouts"]:
        values = {}
        summary = {}
        for method in ("temporary", "fixed"):
            rows = [
                (r["init"], t)
                for r in grouped[method + "_varied"]
                for t in r["reversals"]
                if (t["sensors"], t["motors"]) == (sensors, motors)
            ]
            values[method] = unique(((j, t["seed"]), t["late"]) for j, t in rows)
            summary[method] = fmean(values[method].values())
            summary[method + "_quarters"] = fields([t for _, t in rows], ("quarter3", "quarter4"))
        summary["comparison"] = contrast(values["temporary"], values["fixed"])
        reversals[f"{sensors}/{motors}"] = summary
    return scores, reversals


def confirm_scale(raw):
    results = scale(raw)
    early = {
        k: unique(((r["init"], t["seed"]), t["early"]) for r in runs for t in r["trials"])
        for k, runs in group(raw["runs"], lambda r: r["condition"]).items()
    }
    for k, record in results.items():
        record["comparison"] = contrast(early[k], early["anchor"])
    return results


def matched_channels(raw, variant):
    values = defaultdict(dict)
    for r in raw["runs"]:
        for t in r["trials"]:
            key = t["body"], t["sensors"], t["motors"], r[variant]
            if (r["init"], t["seed"]) in values[key]:
                raise ValueError("Repeated channel comparison")
            values[key][r["init"], t["seed"]] = t["late"]
    rows, differences = [], {}
    for body in raw["families"]:
        for sensors, motors in sorted(raw["layouts"]):
            baseline = values[body, sensors, motors, False]
            test = values[body, sensors, motors, True]
            rows.append(
                {
                    "body": body,
                    "sensors": sensors,
                    "motors": motors,
                    "baseline": fmean(baseline.values()),
                    "test": fmean(test.values()),
                    "comparison": contrast(test, baseline),
                }
            )
            differences[body, sensors, motors] = {seed: test[seed] - baseline[seed] for seed in test}
    effects = {}
    if variant == "temporary":
        for body in raw["families"]:
            for m in (2, 3):
                effects[f"{body} · 5 vs 2 readings at {m} motors"] = contrast(
                    differences[body, 5, m], differences[body, 2, m]
                )
            for s in (2, 5):
                effects[f"{body} · 3 vs 2 motors at {s} readings"] = contrast(
                    differences[body, s, 3], differences[body, s, 2]
                )
    else:
        for s in (2, 5):
            panels = [v for (_, sensors, _), v in differences.items() if sensors == s]
            effects[f"{s} readings"] = paired([(i, j, v, 0) for (i, j), v in average_panels(panels).items()])
    return rows, effects


def average_panels(panels):
    if not panels or any(panel.keys() != panels[0].keys() for panel in panels):
        raise ValueError("Mismatched panels")
    return {k: fmean(panel[k] for panel in panels) for k in sorted(panels[0])}


def alignment(raw):
    by_condition = group(
        [(r["init"], t) for r in raw["runs"] for t in r["trials"]],
        lambda x: (x[1]["scale"], x[1]["mode"], x[1]["body"]),
    )
    results = []
    for scale in raw["units"]:
        methods = {}
        for mode in raw["modes"]:
            panels = [
                unique(((init, t["seed"]), t["late"]) for init, t in by_condition[scale, mode, body])
                for body in raw["families"]
            ]
            methods[mode] = average_panels(panels)
        results.append(
            {
                "scale": scale,
                "scores": {k: fmean(scores.values()) for k, scores in methods.items()},
                "comparisons": {
                    k: contrast(methods["aligned"], scores) for k, scores in methods.items() if k != "aligned"
                },
            }
        )
    return results


def units(raw):
    results = {"generated": {}, "native": {}}
    runs = group(raw["runs"], lambda run: run["varied"])
    for test in raw["tests"]:
        methods = {}
        for varied, batch in runs.items():
            rows = group(
                [(r["init"], t) for r in batch for t in r["trials"] if t["test"] == test],
                lambda x: x[1]["body"],
            )
            methods[varied] = average_panels(
                [unique(((init, t["seed"]), t["late"]) for init, t in rows[body]) for body in raw["families"]]
            )
        results["generated"][test] = {
            "original": fmean(methods[False].values()),
            "varied": fmean(methods[True].values()),
            "comparison": contrast(methods[True], methods[False]),
        }
    for body in raw["public"]:
        scores, controls = {}, {}
        for varied, batch in runs.items():
            rows = [(r["init"], t) for r in batch for t in r["native"] if t["body"] == body]
            scores[varied] = unique(((i, t["seed"]), t["mean"]) for i, t in rows)
            controls[varied] = unique(((i, t["seed"]), t["neutral"]["mean"]) for i, t in rows)
        if controls[True] != controls[False]:
            raise ValueError("Mismatched neutral controls")
        results["native"][body] = {
            "original": fmean(scores[False].values()),
            "varied": fmean(scores[True].values()),
            "neutral": fmean(controls[False].values()),
            "comparison": contrast(scores[True], scores[False]),
            "vs_neutral": contrast(scores[True], controls[True]),
        }
    return results


def mixed_training(raw):
    measurements = defaultdict(dict)
    for r in raw["runs"]:
        for t in r["lives"]:
            key = t["route"] + " / " + t["method"]
            if (r["init"], t["seed"]) in measurements[key, r["mixed"]]:
                raise ValueError("Repeated mixed training comparison")
            measurements[key, r["mixed"]][r["init"], t["seed"]] = t["visits"]
    result = {}
    for key in sorted({k for k, _ in measurements}):
        trajectories = measurements[key, True]
        baseline = {i: returning(v) for i, v in measurements[key, False].items()}
        test = {i: returning(v) for i, v in trajectories.items()}
        result[key] = {
            "ordinary": fmean(baseline.values()),
            "mixed": fmean(test.values()),
            "comparison": contrast(test, baseline),
            "visits": [fields(row) for row in zip(*trajectories.values(), strict=True)],
            "gap": fmean(test[i] - returning(v, "no_gap") for i, v in trajectories.items()),
            "crashes": fmean(sum(t["crashes"] for t in visits) for visits in trajectories.values()),
        }
    return result


def joint(raw):
    """Keep routes, online update rules and memory variants distinct."""
    groups = defaultdict(list)
    for run in raw["runs"]:
        variant = "learned" if run["learned"] else "fixed"
        variant += "_switch" if run["switched"] else ""
        for life in run["lives"]:
            key = life["route"], life["method"], variant if life["method"] != "neutral" else "neutral"
            groups[key].append((run["init"], life, run["parameters"]))
    result = {}
    for route in raw["routes"]:
        result[route] = {}
        for method in ("slow", "frozen"):
            records, scores = {}, {}
            for name in ("fixed", "fixed_switch", "learned", "learned_switch", "neutral"):
                key = route, method if name != "neutral" else name, name
                rows = groups[key]
                visits = [life["visits"] for _, life, _ in rows]
                scores[name] = unique(((i, t["seed"]), returning(t["visits"])) for i, t, _ in rows)
                copies = unique(((i, t["seed"]), returning(t["visits"], "no_gap")) for i, t, _ in rows)
                records[name] = {
                    "parameters": 0 if name == "neutral" else rows[0][2],
                    "return": fmean(scores[name].values()),
                    "gap": contrast(scores[name], copies),
                    "visits": [fields(col) for col in zip(*visits, strict=True)],
                    "crashes": fmean(sum(v["crashes"] for v in life) for life in visits),
                }
            comparisons = {
                name: contrast(scores["learned_switch"], baseline)
                for name, baseline in scores.items()
                if name != "learned_switch"
            }
            result[route][method] = {"models": records, "comparisons": comparisons}
    return result


def compact(data):
    """Keep enough precision to recompute displayed comparisons without large JSON floats."""
    if isinstance(data, dict):
        return {key: compact(v) for key, v in data.items()}
    if isinstance(data, list):
        return [compact(v) for v in data]
    return round(data, 8) if isinstance(data, float) else data


def aggregate():
    initial = read("generalize")
    controls, reversals = confirm_control(read("confirm-control"))
    channels, effects = matched_channels(read("channels"), "temporary")
    relevance, gain_effects = matched_channels(read("relevance"), "weighted")
    return {
        "version": 1,
        "memory": memory([r for filename in SCREENS for r in read(filename)["runs"]]),
        "progression": progression(read("progression")["runs"] + read("switch-arrivals")["runs"]),
        "control": control(initial, read("objective")),
        "switches": switches(initial),
        "objectives": objectives(read("condition")),
        "scale": scale(read("scale")),
        "decision": read("decision"),
        "wire_decision": read("wire-decision"),
        "joint": joint(read("joint")),
        "channels": channels,
        "effects": effects,
        "relevance": relevance,
        "gain_effects": gain_effects,
        "alignment": alignment(read("alignment")),
        "units": units(read("units")),
        "mixed": mixed_training(read("mixed")),
        "confirm": {
            "memory": confirm_memory(read("confirm-memory")),
            "control": controls,
            "reversals": reversals,
            "scale": confirm_scale(read("confirm-scale")),
        },
    }


def serialize(data):
    return json.dumps(compact(data), separators=(",", ":"), allow_nan=False) + "\n"
