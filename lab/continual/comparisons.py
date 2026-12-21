"""Report new interventions as paired comparisons, always grouped by training seed."""

from collections import Counter
from math import isfinite
from statistics import fmean

from .paired import average_panels, contrast, returning, unique

BODIES = {"arm": "Ordinary arm", "delayed_arm": "Delayed arm", "raw_drone": "Planar drone"}
MEMORY = {"ordinary": "No switch", "single": "One possible switch", "multiple": "Three switches"}
SOURCES = {
    "repeat": "Replay",
    "longer": "Extra replay",
    "learned_1": "Learned · 1 step",
    "physics_1": "Simulator · 1 step",
    "learned_4": "Learned · 4 steps",
    "physics_4": "Simulator · 4 steps",
    "fresh": "New bodies",
}
GAINS = {"motion": "Motion", "reward": "Reward history", "reversed": "Reversed rewards", "magnitude": "Motion size"}
META = {
    "ordinary": "All steps",
    "sham": "Later steps only",
    "meta_001": "Inner rate 0.001",
    "meta_01": "Inner rate 0.01",
}


def panel(title, metric, samples, reference, focus, *, lower=False):
    """Report changes in their natural units. Positive gain always favors the test model."""
    rows = {}
    base = samples[reference]
    counts = Counter(i for i, _ in base)
    if len(counts) != 6 or len(base) not in (6, 24, 48) or len(set(counts.values())) != 1:
        raise ValueError(f"{title} needs six equally sized replications")
    for name, scores in samples.items():
        if not all(map(isfinite, scores.values())):
            raise ValueError(f"Nonfinite measurement for {name} in {title}")
        comparison = contrast(base, scores) if lower else contrast(scores, base)
        changes = comparison["by_init"]
        rows[name] = {
            "mean": fmean(scores.values()),
            "gain": comparison["difference"],
            "wins": comparison["wins"],
            "ties": comparison["ties"],
            "n": comparison["n"],
            "by_init": changes,
        }
    if focus not in rows:
        raise ValueError(f"Unknown comparison for {title}")
    return {"title": title, "metric": metric, "lower": lower, "base": reference, "focus": focus, "rows": rows}


def at_seeds(runs, getter):
    """A quantity measured once per trained network, never once per test life."""
    return unique(((run["init"], 0), getter(run)) for run in runs)


def per_life(runs, key, getter, *, method=None):
    return unique(
        ((run["init"], life["seed"]), getter(life))
        for run in runs
        for life in run[key]
        if method is None or life["method"] == method
    )


def life_metrics(runs, method=None):
    def measure(key, get):
        return per_life(runs, key, get, method=method)

    def new_arms(learner, field):
        return measure("arrivals", lambda t: fmean(v[learner][field] for v in t["visits"][1:]))

    birth = new_arms("fresh", "early")
    carried = new_arms("carried", "early")
    before = unique((r["init"], r["before"]) for r in runs)
    after = measure("returns", lambda t: t["after"])
    return {
        "returns": measure("returns", lambda t: returning(t["visits"])),
        "gap": measure("returns", lambda t: returning(t["visits"]) - returning(t["visits"], "no_gap")),
        "arrivals": {k: carried[k] - birth[k] for k in birth},
        "carried": carried,
        "fresh": birth,
        "whole": measure("returns", lambda t: returning(t["visits"], "mean")),
        "carried_full": new_arms("carried", "mean"),
        "fresh_full": new_arms("fresh", "mean"),
        "crashes": measure("returns", lambda t: sum(v["crashes"] for v in t["visits"])),
        "loss": {k: after[k] - before[k[0]] for k in after},
    }


def lifetime_panels(values, base, test, suffix=""):
    for key, title, metric in (
        ("returns", "Returning bodies", "Early reward"),
        ("arrivals", "Learning on new arms", "Carried minus fresh reward"),
        ("gap", "Remembering a paused body", "Return minus paused reward"),
        ("carry", "Carrying short-term memory", "Carried minus cleared reward"),
        ("carried", "New arms with experience", "Early reward"),
        ("fresh", "New arms from birth", "Early reward"),
        ("crashes", "Drone crashes", "Crashes per life"),
        ("loss", "Change in source error", "Change in prediction RMSE"),
        ("whole", "Full return visits", "Reward"),
        ("carried_full", "Full new visits with experience", "Reward"),
        ("fresh_full", "Full new visits from birth", "Reward"),
    ):
        if key in values[base]:
            yield panel(
                title + suffix,
                metric,
                {label: r[key] for label, r in values.items()},
                base,
                test,
                lower=key in ("crashes", "loss"),
            )


def memory_probe(raw):
    return recurrent_panels(raw, MEMORY, "timescale", "single", "multiple")


def recurrent_panels(raw, labels, condition, base, test):
    panels = []
    for method, suffix in (("slow", " · slow updates"), ("frozen", " · frozen")):
        values = {}
        for case, label in labels.items():
            runs = [r for r in raw["runs"] if r[condition] == case]
            metrics = life_metrics(runs, method)
            metrics["carry"] = per_life(
                runs,
                "returns",
                lambda t: fmean(
                    p["carried_state_effect"] for p in t["state_probe"] if p["carried_state_effect"] is not None
                ),
                method=method,
            )
            values[label] = metrics
        panels.extend(lifetime_panels(values, labels[base], labels[test], suffix))
        if labels is not MEMORY:
            continue
        returns = {label: row["returns"] for label, row in values.items()}
        panels.append(
            panel(
                "Recheck the original comparison" + suffix,
                "Early reward",
                returns,
                MEMORY["ordinary"],
                MEMORY["single"],
            )
        )
    return panels


def wire_probe(raw):
    panels = []
    tests = {"quarter": "Smaller extra readings", "original": "Original units", "random": "Random units"}
    by_mode = {k: [r for r in raw["runs"] if r["mode"] == k] for k in GAINS}
    for test, title in tests.items():
        values = {}
        for mode, label in GAINS.items():
            bodies = [
                unique(
                    ((r["init"], t["seed"]), t["late"])
                    for r in by_mode[mode]
                    for t in r["trials"]
                    if t["test"] == test and t["body"] == body
                )
                for body in raw["families"]
            ]
            values[label] = average_panels(bodies)
        panels.append(panel(title, "Reward after goal change", values, GAINS["motion"], GAINS["reward"]))
        panels.append(
            panel(title + " · reward order", "Reward after goal change", values, GAINS["reversed"], GAINS["reward"])
        )
        panels.append(
            panel(title + " · motion size", "Reward after goal change", values, GAINS["magnitude"], GAINS["motion"])
        )
    for body, title in (("arm", "Robot arm"), ("tracker", "Tracker")):
        values = {
            GAINS[mode]: unique(
                ((r["init"], t["seed"]), t["mean"]) for r in runs for t in r["native"] if t["body"] == body
            )
            for mode, runs in by_mode.items()
        }
        values["No motor input"] = unique(
            ((r["init"], t["seed"]), t["neutral"]["mean"])
            for r in by_mode["motion"]
            for t in r["native"]
            if t["body"] == body
        )
        panels.append(panel(title, "Whole-visit reward", values, GAINS["motion"], GAINS["reward"]))
    return panels


def policy_panel(raw, cases, base, focus, body, title, metric, getter, lower=False):
    values = {
        name: unique(
            ((r["init"], t["seed"]), getter(t))
            for r in raw["runs"]
            for t in r["cases"][key]["trials"]
            if t["body"] == body
        )
        for key, name in cases.items()
    }
    return panel(title, metric, values, cases[base], cases[focus], lower=lower)


def control_panels(raw, cases, base, focus, *, whole_first=False):
    measures = [
        ("early", "first five seconds", "Early reward", False),
        ("mean", "full visit", "Reward", False),
        ("effect_rmse", "action effect", "Action-effect RMSE", True),
        ("rmse", "motion", "Prediction RMSE", True),
    ]
    if whole_first:
        measures[0], measures[1] = measures[1], measures[0]
    for key, what, metric, lower in measures:
        for body, title in BODIES.items():
            yield policy_panel(
                raw, cases, base, focus, body, title + " · " + what, metric, lambda t, k=key: t[k], lower
            )
    yield policy_panel(
        raw, cases, base, focus, "raw_drone", "Drone crashes", "Crashes in 20 seconds", lambda t: t["crashes"], True
    )
    values = {
        name: at_seeds(raw["runs"], lambda r, c=key: fmean(d["rmse"] for d in r["cases"][c]["source"].values()))
        for key, name in cases.items()
    }
    yield panel("Source prediction", "Prediction RMSE", values, cases[base], cases[focus], lower=True)


def branches(raw):
    panels = list(control_panels(raw, SOURCES, "repeat", "learned_1"))
    for depth in ("1", "4"):
        for ref in ("longer", "physics_" + depth):
            for body in ("arm", "delayed_arm"):
                case = "learned_" + depth
                title = f"{BODIES[body]} · {depth} vs {SOURCES[ref].lower()}"
                panels.append(policy_panel(raw, SOURCES, ref, case, body, title, "Early reward", lambda t: t["early"]))
    for step in (1, 2, 4, 8):
        values = {
            name: at_seeds(
                raw["runs"], lambda r, depth=str(step), col=key: fmean(d[depth][col] for d in r["drift"].values())
            )
            for key, name in (("still", "No movement"), ("error", "Learned simulator"))
        }
        panels.append(
            panel(
                f"Generator drift · {step * 100} ms",
                "Cumulative change RMSE",
                values,
                "No movement",
                "Learned simulator",
                lower=True,
            )
        )
    return panels


def meta_fit(raw):
    runs = {label: [r for r in raw["runs"] if r["condition"] == method] for method, label in META.items()}
    values = {label: life_metrics(rows) for label, rows in runs.items()}
    base, test = META["ordinary"], META["meta_01"]
    panels = list(lifetime_panels(values, base, test))
    for k, title in (
        ("arrivals", "New arm gain vs. later steps only"),
        ("returns", "Return reward vs. later steps only"),
    ):
        panels.append(
            panel(
                title,
                "Early reward" if k == "returns" else "Carried minus fresh reward",
                {name: v[k] for name, v in values.items()},
                META["sham"],
                test,
            )
        )
    for rate in raw["inner_rates"].values():
        for gap, title in ((False, "After adapting"), (True, "Benefit from adapting")):

            def loss(run, size=rate, gain=gap):
                (record,) = (t for t in run["fresh_adaptation"] if t["rate"] == size)
                return record["before"] - record["after"] if gain else record["after"]

            panels.append(
                panel(
                    f"{title} · rate {rate}",
                    "Reduction in loss" if gap else "Prediction loss",
                    {name: at_seeds(rows, loss) for name, rows in runs.items()},
                    base,
                    test,
                    lower=not gap,
                )
            )
    return panels


def action_effect(raw):
    cases = {"paired": "Paired outcomes", "effect": "Effect loss"}
    panels = list(control_panels(raw, cases, "paired", "effect"))
    for body, name in BODIES.items():
        panels.append(
            policy_panel(
                raw,
                cases,
                "paired",
                "effect",
                body,
                name + " · two-step effect",
                "Action-effect RMSE",
                lambda t: t["effect_rmse_2"],
                True,
            )
        )
    return panels


def multistep(raw):
    cases = {"teacher": "Measured history", "delta": "Predict changes", "path": "Predict positions"}
    return prediction_panels(raw, cases, "path")


def prediction_panels(raw, cases, focus):
    panels = list(control_panels(raw, cases, "teacher", focus, whole_first=True))
    for body, name in BODIES.items():
        panels.append(
            policy_panel(
                raw,
                cases,
                "teacher",
                focus,
                body,
                name + " · command choice",
                "Extra squared distance",
                lambda t: t["regret"],
                True,
            )
        )
    for depth in reversed(raw["horizons"]):

        def source(r, key, step=str(depth)):
            return fmean(d[step]["error"] for d in r["cases"][key]["drift"].values())

        label = f" · {depth * 100} ms"
        values = {name: at_seeds(raw["runs"], lambda r, case=k, get=source: get(r, case)) for k, name in cases.items()}
        panels.append(
            panel(
                "Generated worlds" + label,
                "Cumulative change RMSE",
                values,
                cases["teacher"],
                cases[focus],
                lower=True,
            )
        )
        for body, name in BODIES.items():
            panels.append(
                policy_panel(
                    raw,
                    cases,
                    "teacher",
                    focus,
                    body,
                    name + label,
                    "Cumulative change RMSE",
                    lambda t, k=str(depth): t["drift"][k]["error"],
                    True,
                )
            )
    return panels


SCHEDULES = {
    "teacher": "Measured history",
    "path": "Predict positions",
    "mixed": "Even mix",
    "curriculum": "Gradual mix",
}
CADENCE = {
    "ordinary": "No switch",
    "one_fixed": "One fixed",
    "one_varied": "One varied",
    "three_fixed": "Three fixed",
    "three_varied": "Three varied",
}
STREAM = {"ordinary": "No switch", "single": "One switch", "stream": "Carry state", "both": "Carry and switch"}
BALANCE = {
    (False, "motion"): "Motion",
    (False, "reward"): "Reward",
    (False, "reversed"): "Reversed",
    (True, "motion"): "Centered motion",
    (True, "reward"): "Centered reward",
    (True, "reversed"): "Centered reversed",
}


def cadence(raw):
    panels = recurrent_panels(raw, CADENCE, "condition", "one_varied", "three_varied")
    for method, suffix in (("slow", " · slow updates"), ("frozen", " · frozen")):
        scores = {
            label: life_metrics([r for r in raw["runs"] if r["condition"] == c], method) for c, label in CADENCE.items()
        }
        for metric, title, desc in (
            ("returns", "Return", "Early reward"),
            ("gap", "Retention", "Return minus paused reward"),
        ):
            values = {label: row[metric] for label, row in scores.items()}
            for a, b, label in (
                ("one_fixed", "three_fixed", "fixed timing"),
                ("one_fixed", "one_varied", "one switch"),
                ("three_fixed", "three_varied", "three switches"),
                ("ordinary", "one_varied", "vs. intact episodes"),
            ):
                panels.append(panel(f"{title} · {label}{suffix}", desc, values, CADENCE[a], CADENCE[b]))

            def effect(timing, v=values):
                one, three = (v[CADENCE[n + "_" + timing]] for n in ("one", "three"))
                return {k: three[k] - one[k] for k in one}

            panels.append(
                panel(
                    f"{title} · effect of extra switches{suffix}",
                    "Three minus one",
                    {"Fixed timing": effect("fixed"), "Varied timing": effect("varied")},
                    "Fixed timing",
                    "Varied timing",
                )
            )
    return panels


def stream(raw):
    panels = recurrent_panels(raw, STREAM, "condition", "single", "stream")
    for method, suffix in (("slow", " · slow updates"), ("frozen", " · frozen")):
        scores = {
            label: life_metrics([r for r in raw["runs"] if r["condition"] == c], method) for c, label in STREAM.items()
        }
        for metric, title, desc in (
            ("returns", "Returns", "Early reward"),
            ("arrivals", "Learning", "Carried minus fresh reward"),
        ):
            values = {label: row[metric] for label, row in scores.items()}
            for a, b, label in (("ordinary", "stream", "carry alone"), ("single", "both", "carry with switches")):
                panels.append(panel(f"{title} · {label}{suffix}", desc, values, STREAM[a], STREAM[b]))
    return panels


def balanced(raw):
    return sensor_panels(raw, confirm=False)


def sensor_panels(raw, *, confirm):
    groups = {
        label: [r for r in raw["runs"] if (r["centered"], r["mode"]) == key]
        for key, label in BALANCE.items()
        if not confirm or key[1] == "motion"
    }
    panels = []
    neutral = []
    tests = {
        "quarter": "Smaller extra readings",
        "original": "Original units",
        "random": "Random units",
        "arm": "Robot arm",
        "tracker": "Tracker",
    }
    if confirm:
        tests.update(
            reassigned="Reassigned reward", raw_drone="Planar drone", cartpole="Cart and pole", quad="Quadcopter"
        )
    for test, title in tests.items():
        native = test in raw["public"]

        def collect(runs, getter, key=test, single=native):
            if single:
                return unique(
                    ((r["init"], t["seed"]), getter(t)) for r in runs for t in r["native"] if t["body"] == key
                )
            return average_panels(
                [
                    unique(
                        ((r["init"], t["seed"]), getter(t))
                        for r in runs
                        for t in r["trials"]
                        if t["test"] == key and t["body"] == body
                    )
                    for body in raw["families"]
                ]
            )

        metric = "Whole-visit reward" if native else "Reward after goal change"
        scores = {
            label: collect(runs, lambda t, field="mean" if native else "late": t[field])
            for label, runs in groups.items()
        }
        if native:
            scores["No motor input"] = collect(groups["Motion"], lambda t: t["neutral"]["mean"])
        if confirm:
            panels.append(panel(title, metric, scores, "Motion", "Centered motion"))
            if native:
                neutral.append(
                    {
                        **panel(title + " · vs. no motor input", metric, scores, "No motor input", "Centered motion"),
                        "body": test,
                        "live": {"body": test, "model": "centered", "seed": 27100},
                    }
                )
                events = {label: collect(runs, lambda t: t["crashes"]) for label, runs in groups.items()}
                events["No motor input"] = collect(groups["Motion"], lambda t: t["neutral"]["crashes"])
                if any(any(c.values()) for c in events.values()):
                    panels.append(
                        panel(
                            title + " · crashes or falls",
                            "Events in 20 seconds",
                            events,
                            "Motion",
                            "Centered motion",
                            lower=True,
                        )
                    )
            values = {label: collect(runs, lambda t: t["gain"]["near_limit"]) for label, runs in groups.items()}
            panels.append(
                panel(title + " · saturation", "Fraction near a limit", values, "Motion", "Centered motion", lower=True)
            )
            continue
        if test == "quarter":
            panels.append(panel(title + " · centering", metric, scores, "Reward", "Centered reward"))
        panels.append(panel(title + " · motion reference", metric, scores, "Motion", "Centered reward"))
        panels.append(panel(title + " · reward order", metric, scores, "Centered reversed", "Centered reward"))
        panels.append(panel(title + " · centered input", metric, scores, "Centered motion", "Centered reward"))
        values = {label: collect(runs, lambda t: t["gain"]["near_limit"]) for label, runs in groups.items()}
        panels.append(
            panel(title + " · saturation", "Fraction near a limit", values, "Reward", "Centered reward", lower=True)
        )
    return panels + neutral


def schedule_diagnostics(raw):
    """Report the predeclared selection and drift for each individual mechanism."""
    from .mixed_horizon import relative_error, selection

    drift = {}
    for case, name in SCHEDULES.items():
        panels = [r["cases"][case] for r in raw["runs"]]
        for body in [*raw["families"], *BODIES]:
            if body in BODIES:
                measured = [t["drift"] for p in panels for t in p["trials"] if t["body"] == body]
            else:
                measured = [p["drift"][body] for p in panels]
            drift.setdefault(BODIES.get(body, body.capitalize()), {})[name] = {
                str(h): relative_error(measured, h) for h in raw["horizons"]
            }
    return {"selection": selection(raw), "relative": drift}


def mixed_horizon(raw):
    panels = prediction_panels(raw, SCHEDULES, "mixed")
    for body, name in BODIES.items():
        panels.append(
            policy_panel(
                raw,
                SCHEDULES,
                "path",
                "mixed",
                body,
                name + " · versus position training",
                "Reward",
                lambda t: t["mean"],
            )
        )
    for base in ("teacher", "path"):
        values = {
            name: average_panels(
                [
                    unique(
                        ((r["init"], t["seed"]), t["mean"])
                        for r in raw["runs"]
                        for t in r["cases"][case]["trials"]
                        if t["body"] == body
                    )
                    for body in ("arm", "delayed_arm")
                ]
            )
            for case, name in SCHEDULES.items()
        }
        panels.append(
            panel("Both arms · vs. " + SCHEDULES[base].lower(), "Reward", values, SCHEDULES[base], SCHEDULES["mixed"])
        )
    return panels


def center_check(raw):
    return sensor_panels(raw, confirm=True)


def wire_path(raw):
    panels = []
    for route, route_title in (("lab", "Lab"), ("generated", "Generated")):
        for method in ("slow", "frozen"):
            names = {
                "teacher": "Measured history",
                "mixed": "Even mix",
                "path": "Forecasts only",
                "neutral": "No motor input",
            }
            if "path" not in raw["cases"]:
                names.pop("path")
            trials = {
                name: unique(
                    ((r["init"], t["seed"]), t["visits"])
                    for r in raw["runs"]
                    if r["case"] == ("teacher" if case == "neutral" else case)
                    for t in r["lives"]
                    if t["route"] == route and t["method"] == ("neutral" if case == "neutral" else method)
                )
                for case, name in names.items()
            }
            for item in return_panels(
                trials, f"{route_title} · {method}", "Measured history", "Even mix", crashes=route == "lab"
            ):
                if route == "lab" and "path" not in raw["cases"]:
                    item["live"] = {"body": "lab", "model": "mixed", "method": method, "seed": 30000}
                panels.append(item)
    return panels


def return_panels(trials, label, base, test, *, crashes=False):
    for name, metric, getter in (
        ("Returns", "Early reward", returning),
        ("Retention", "Return minus paused reward", lambda v: returning(v) - returning(v, "no_gap")),
        ("Full returns", "Reward", lambda v: returning(v, "mean")),
        ("First encounters", "Early reward", lambda v: fmean(i["early"] for i in v if i["no_gap"] is None)),
        ("Crashes", "Crashes per life", lambda v: sum(i["crashes"] for i in v)),
    ):
        if name == "Crashes" and not crashes:
            continue
        scores = {model: {k: getter(visits) for k, visits in group.items()} for model, group in trials.items()}
        yield panel(f"{label} · {name}", metric, scores, base, test, lower=name == "Crashes")


def fresh(raw):
    panels = []
    controls = {"neutral": "No motor input", "random": "Random commands"}
    for program, names, title in (
        ("memory", {"ordinary": "No switch", "single": "One possible switch"}, "Known goal"),
        ("joint", {"fixed": "Fixed history", "learned": "Learned memory"}, "Learned reward"),
    ):
        runs = [r for r in raw["runs"] if r["program"] == program]
        base, test = names.values()
        for method in ("slow", "frozen"):
            labels = {k + "_" + method: label for k, label in names.items()} | controls
            trials = {
                label: unique(((r["init"], t["seed"]), t["visits"]) for r in runs for t in r["cases"][case]["trials"])
                for case, label in labels.items()
            }
            for item in return_panels(trials, f"{title} · {method}", base, test):
                if program == "joint":
                    item["live"] = {
                        "body": "rovers",
                        "model": "learned",
                        "reference": "fixed",
                        "method": method,
                        "seed": 24000,
                    }
                panels.append(item)
    for program, names, title, focus in (
        ("horizon", SCHEDULES, "Horizon", "path"),
        ("data", SOURCES, "Data", "learned_1"),
    ):
        runs = [r for r in raw["runs"] if r["program"] == program]
        fields = ["mean", "early"] if program == "horizon" else ["early", "mean"]
        for field in fields:
            measure = "Reward" if field == "mean" else "Early reward"
            both = []
            for queue, label in ((True, "Delayed"), (False, "Ordinary")):
                values = {
                    name: unique(
                        ((r["init"], t["seed"]), t[field])
                        for r in runs
                        for t in r["cases"][case]["trials"]
                        if t["delayed"] == queue
                    )
                    for case, name in (names | controls).items()
                }
                both.append(values)
                panels.append(
                    panel(
                        f"{title} · {label} · {measure.lower()}",
                        measure,
                        values,
                        next(iter(names.values())),
                        names[focus],
                    )
                )
                if program == "data":
                    panels.append(
                        panel(
                            f"Extra practice · {label} · {measure.lower()}",
                            measure,
                            values,
                            names["longer"],
                            names[focus],
                        )
                    )
            if program == "horizon":
                values = {label: average_panels([v[label] for v in both]) for label in both[0]}
                for ref in ("teacher", "path"):
                    panels.append(
                        panel(
                            f"Both rovers vs. {names[ref].lower()} · {measure.lower()}",
                            measure,
                            values,
                            names[ref],
                            names["mixed"],
                        )
                    )
    # Secondary checks separate online updates from updating the hidden state.
    for program, key, label in (("memory", "single", "Known goal"), ("joint", "learned", "Learned reward")):
        runs = [r for r in raw["runs"] if r["program"] == program]
        trials = {
            name: unique(
                ((r["init"], t["seed"]), t["visits"]) for r in runs for t in r["cases"][key + "_" + method]["trials"]
            )
            for name, method in (("Frozen", "frozen"), ("Slow updates", "slow"))
        }
        for item in return_panels(trials, label + " · extra updates", "Frozen", "Slow updates"):
            if program == "joint":
                item["live"] = {
                    "body": "rovers",
                    "model": "learned",
                    "reference": "frozen",
                    "method": "slow",
                    "seed": 24000,
                }
            panels.append(item)
    return panels


def delay_check(raw):
    panels = []
    for matched in (False, True):
        for body, title in (
            ("delayed_arm", "Delayed arm"),
            ("arm", "Ordinary arm"),
            ("gap", "Difference between arms"),
        ):

            def collect(case, key, controlled=matched, kind=body):
                return unique(
                    ((r["init"], t["seed"]), (t["matched"] if controlled else t)[kind][key])
                    for r in raw["runs"]
                    for t in r["cases"][case]["trials"]
                )

            controls = {"No difference" if body == "gap" else "No effect": collect("fixed", "none")}
            for case, name in (("fixed", "Fixed"), ("varied", "Varied")):
                for key in ("8",) if body == "gap" else ("0", "2", "4", "8", "swapped"):
                    label = "swapped" if key == "swapped" else f"{int(key) * 100} ms"
                    controls[name + " · " + label] = collect(case, key)
            refs = (
                ["No difference"]
                if body == "gap"
                else ["Varied · swapped", "Varied · 0 ms", "Fixed · 800 ms", "No effect"]
            )
            for ref in refs:
                label = "Matched pose" if matched else "Free motion"
                panels.append(
                    panel(
                        f"{label} · {title} vs. {ref.lower()}",
                        "Action-effect RMSE",
                        controls,
                        ref,
                        "Varied · 800 ms",
                        lower=True,
                    )
                )
    return panels


def delay_path(raw):
    cases = {"teacher": "Measured history", "mixed": "Even mix", "path": "Forecasts only"}
    panels = []
    for body, label in (("delayed_arm", "Delayed arm"), ("arm", "Ordinary arm")):
        for field, title in (("mean", "whole visit"), ("early", "first five seconds")):
            values = {
                name: unique(
                    ((r["init"], t["seed"]), t["control"][body][field])
                    for r in raw["runs"]
                    for t in r["cases"][case]["trials"]
                )
                for case, name in cases.items()
            }
            panels.append(panel(f"{label} · {title}", "Reward", values, cases["teacher"], cases["path"]))
    for matched in (True, False):
        for body, title in (
            ("delayed_arm", "Delayed arm"),
            ("arm", "Ordinary arm"),
            ("gap", "Difference between arms"),
        ):

            def collect(case, key, controlled=matched, kind=body):
                return unique(
                    ((r["init"], t["seed"]), (t["matched"] if controlled else t)[kind][key])
                    for r in raw["runs"]
                    for t in r["cases"][case]["trials"]
                )

            label = ("Matched pose" if matched else "Free motion") + " · " + title
            probes = {name: collect(case, "8") for case, name in cases.items()}
            panels.append(
                panel(
                    label + " · all training methods",
                    "Action-effect RMSE",
                    probes,
                    cases["teacher"],
                    cases["path"],
                    lower=True,
                )
            )
            if body != "gap":
                effects = {
                    name: {k: v - probes[name][k] for k, v in collect(case, "swapped").items()}
                    for case, name in cases.items()
                }
                panels.append(
                    panel(
                        label + " · cost of swapping",
                        "Swapped minus correct error",
                        effects,
                        cases["teacher"],
                        cases["path"],
                    )
                )
            for case, name in cases.items():
                reference = "No difference" if body == "gap" else "Swapped"
                all_values = {"No difference" if body == "gap" else "No effect": collect(case, "none")}
                if body != "gap":
                    all_values[reference] = collect(case, "swapped")
                    all_values.update({str(k * 100) + " ms": collect(case, str(k)) for k in (0, 2, 4)})
                all_values["800 ms"] = probes[name]
                panels.append(
                    panel(label + " · " + name, "Action-effect RMSE", all_values, reference, "800 ms", lower=True)
                )
    return panels


RING = {
    ("centered", "frozen"): "Centered motion",
    ("motion", "frozen"): "Motion",
    ("mixed", "slow"): "Mixed · slow",
    ("teacher", "slow"): "Measured · slow",
    ("mixed", "frozen"): "Mixed · frozen",
    ("teacher", "frozen"): "Measured · frozen",
}


REPLAY = {
    "frozen": "Weights frozen",
    "slow": "Recent only",
    "uniform": "Uniform replay",
    "diverse": "Diverse replay",
}


def episode_replay(raw):
    values = {}
    for case, label in REPLAY.items():
        runs = [r for r in raw["runs"] if r["method"] == case]
        row = life_metrics(runs)
        for body in ("arm", "delayed_arm"):
            row[body] = per_life(
                runs,
                "arrivals",
                lambda t, target=body: fmean(
                    v["carried"]["early"] - v["fresh"]["early"] for v in t["visits"][1:] if v["body"] == target
                ),
            )
        row["before"] = at_seeds(runs, lambda r: r["before"])
        row["after"] = per_life(runs, "returns", lambda t: t["after"])
        values[label] = row
    panels = list(lifetime_panels(values, REPLAY["slow"], REPLAY["uniform"]))
    for key, title, metric in (
        ("returns", "Returns", "Early reward"),
        ("arrivals", "Learning on new arms", "Carried minus fresh reward"),
        ("gap", "Retention", "Return minus paused reward"),
        ("arm", "New ordinary arms", "Carried minus fresh reward"),
        ("delayed_arm", "New delayed arms", "Carried minus fresh reward"),
        ("before", "Source at birth", "Prediction RMSE"),
        ("after", "Source after a life", "Prediction RMSE"),
    ):
        scores = {label: row[key] for label, row in values.items()}
        for base in ("slow", "uniform") if key in ("arm", "delayed_arm") else ("uniform",):
            panels.append(
                panel(
                    title + " vs. " + REPLAY[base].lower(),
                    metric,
                    scores,
                    REPLAY[base],
                    REPLAY["diverse"],
                    lower=key in ("before", "after"),
                )
            )
    return panels


def feedback_panels(raw, conditions):
    def scores(runs, key, get):
        return average_panels(
            [
                unique(((r["init"], t["seed"]), get(t)) for r in runs for t in r[key] if t["body"] == body)
                for body in raw["families"]
            ]
        )

    controls = [r for r in raw["runs"] if "controls" in r]
    panels = []
    for name, runs in conditions.items():
        for target, other in (("ring", "center"), ("center", "ring")):
            for field, period in (("late", "last 10 seconds"), ("mean", "full visit")):
                options = {
                    k.title() + " feedback": scores(runs, "trials", lambda t, tgt=target, f=field, k=k: t[k][tgt][f])
                    for k in ("ring", "center")
                }
                for k, trial in (("neutral", "No motor input"), ("random", "Random commands")):
                    options[trial] = scores(controls, "controls", lambda t, tgt=target, f=field, k=k: t[k][tgt][f])
                title = f"{name} · {target} · {period}"
                test = target.title() + " feedback"
                refs = [other.title() + " feedback"]
                if target == "ring" and field == "late":
                    refs += ["No motor input", "Random commands"]
                for ref in refs:
                    panels.append(panel(title + " vs. " + ref.lower(), target.title() + " score", options, ref, test))
    return panels


def ring(raw):
    return feedback_panels(
        raw, {name: [r for r in raw["runs"] if (r["case"], r["method"]) == pair] for pair, name in RING.items()}
    )


REWARDS = {"baseline": "Original rewards", "diverse": "Diverse rewards"}


def reward_space(raw):
    """Compare reward predictions on the same recorded motion separately from action choice."""
    labels = list(REWARDS.values())
    groups = {name: [r for r in raw["runs"] if r["case"] == key] for key, name in REWARDS.items()}

    def collect(runs, get, body=None, *, pooled=False):
        families = [body] if body else raw["families"]
        base = [
            unique(((r["init"], t["seed"]), get(t)) for r in runs for t in r["trials"] if t["body"] == family)
            for family in families
        ]
        if pooled:
            # Every panel has 192 queries. Pool squared errors across bodies
            # within the trial before taking the square root.
            squared = average_panels([{k: v * v for k, v in m.items()} for m in base])
            return {k: x**0.5 for k, x in squared.items()}
        return average_panels(base)

    panels = []
    for target, other in (("ring", "center"), ("center", "ring")):
        absolute = {name: collect(runs, lambda t, k=target: t[k][k]["late"]) for name, runs in groups.items()}
        response = {
            name: collect(runs, lambda t, k=target, o=other: t[k][k]["late"] - t[o][k]["late"])
            for name, runs in groups.items()
        }
        panels.append(panel(target.capitalize() + " · absolute control", "Last ten seconds", absolute, *labels))
        panels.append(panel(target.capitalize() + " · response to feedback", "Change in reward", response, *labels))
    panels.extend(feedback_panels(raw, groups))
    for target in ("ring", "center"):
        for body in (None, *raw["families"]):
            title = target.capitalize() + " · " + (body or "all families")
            measurements = {}
            for case, name in groups.items():
                for context in ("warm", "cold"):
                    label = case + (" · 8 outcomes" if context == "warm" else " · empty")
                    measurements[label] = collect(
                        name, lambda t, k=target, mode=context: t["prediction"][k][mode + "_rmse"], body, pooled=True
                    )
            test = labels[1] + " · 8 outcomes"
            for ref in (labels[0] + " · 8 outcomes", labels[1] + " · empty", labels[0] + " · empty"):
                focus = test if ref != labels[0] + " · empty" else labels[0] + " · 8 outcomes"
                panels.append(panel(title + " vs. " + ref.lower(), "Reward RMSE", measurements, ref, focus, lower=True))
    return panels


def counts_for_study(raw, key):
    """Unpaired diagnostics, kept out of the comparison and win counts."""
    if key == "episode-replay":
        headers = ["Memory", "Updates", "Replayed blocks", "Admissions", "Rejections"]
        rows = []
        for method, name in REPLAY.items():
            lives = [life for r in raw["runs"] if r["method"] == method for life in r["returns"]]
            rows.append(
                [name, *(fmean(t[k] for t in lives) for k in ("updates", "replayed", "admissions", "rejections"))]
            )
        return {
            "description": "Averages per continuing return life. The paused copy has its own update history.",
            "headers": headers,
            "rows": rows,
        }
    if key in ("reward-space", "ring"):
        headers = ["Model", "Visits", "Any change", "Plans", "Changed plans", "First change"]
        rows = []
        for case, name in (RING if key == "ring" else REWARDS).items():
            trials = [
                t
                for r in raw["runs"]
                if ((r["case"], r["method"]) if key == "ring" else r["case"]) == case
                for t in r["trials"]
            ]
            starts = [t["first_change"] for t in trials if t["changed"]]
            rows.append(
                [
                    name,
                    len(trials),
                    len(starts),
                    sum(t["plans"] for t in trials),
                    sum(t["changed"] for t in trials),
                    fmean(starts) if starts else "—",
                ]
            )
        return {
            "description": "Counts across individual paired body visits. First change is the average decision number among visits that diverged. The comparison tables below first average the four families per seed.",
            "headers": headers,
            "rows": rows,
        }
    if key == "signal-scale":
        records = raw["runs"][0]["trials"]
        return {
            "description": "Counts are properties of the recordings and stay the same across training runs. Clipped changes exceed the original model’s input limit.",
            "headers": ["Record", "Forecast starts", "Changes", "Clipped", "Fraction clipped"],
            "rows": [
                [r["record"], r["starts"], r["changes"], r["clipped"], r["clipped"] / r["changes"]] for r in records
            ],
        }
    if key == "assignment":
        trials = raw["archive"]["trials"]
        labels = ["aligned", "rotated", "mean", "first"]
        row = ["Tracker", len(trials), *(fmean(t["cases"][mode]["mean"] for t in trials) for mode in labels)]
        return {
            "description": "Illustration only. These original eight tracker visits with archived weights from seed 200 are excluded from the new comparison.",
            "headers": ["Body", "Visits", "Aligned", "Rotated", "Mean", "First"],
            "rows": [row],
        }
    return None


def assignment(raw):
    """Treat the original eight visits as a separate illustration, never a seventh fit."""
    panels = []
    for body in raw["public"]:
        title = body.capitalize()
        names = {"aligned": "Aligned", "rotated": "Rotated", "mean": "Mean", "first": "First plan"}

        def collect(getter, name=body):
            return unique(
                ((r["init"], t["seed"]), getter(t["cases"]))
                for r in raw["runs"]
                for t in r["trials"]
                if t["body"] == name
            )

        for field, part in (("mean", "full visit"), ("early", "first five seconds"), ("late", "last ten seconds")):
            values = {name: collect(lambda c, k=case, f=field: c[k][f]) for case, name in names.items()}
            for base in ("Rotated", "Mean", "First plan"):
                panels.append(panel(f"{title} · {part} vs. {base.lower()}", "Reward", values, base, "Aligned"))
        offset = collect(lambda c: c["aligned"]["groups"]["offset"])
        other = collect(lambda c: c["aligned"]["groups"]["other"])
        both = collect(lambda c: c["aligned"]["groups"]["both"])
        chance = 1 / (6 if body == "tracker" else 28)
        panels.append(
            panel(
                title + " · mean weight per wire",
                "Weight",
                {"Other readings": other, "Offsets": offset},
                "Other readings",
                "Offsets",
            )
        )
        panels.append(
            panel(
                title + " · both offsets ranked first",
                "Fraction of plans",
                {"Random pair": dict.fromkeys(both, chance), "Offsets": both},
                "Random pair",
                "Offsets",
            )
        )
    return panels


DRIVE_MODELS = {
    "scratch": "Scratch",
    "online": "Simulation + updates",
    "frozen": "Simulation frozen",
    "scratch_slow": "Scratch · slow",
    "slow": "Simulation · slow",
    "persistence": "Last speed",
    "linear": "Linear fit",
}


def drives(raw):
    """Average forecasts within each recording and compare six fits of one physical rig."""
    labels = [r for names in raw["records"].values() for r in names]
    panels = []
    for interval in raw["intervals"]:
        for horizon in raw["horizons"]:
            label = f"{horizon} ms ahead · {interval} ms sampling"
            for period, window in (("all", "All starts"), ("early", "2–4.9 s"), ("late", "5–9.5 s")):
                scores = {}
                for method, name in DRIVE_MODELS.items():

                    def by_record(row, key=method, h=str(horizon), k=period, step=interval):
                        values = unique(
                            (t["record"], t["methods"][key][k][h]) for t in row["trials"] if t["interval_ms"] == step
                        )
                        if set(values) != set(labels):
                            raise ValueError(f"Incomplete motor records for {row['init']}")
                        return values

                    scores[name] = unique(((r["init"], 0), by_record(r)) for r in raw["runs"])
                pooled = {
                    name: {k: fmean(records.values()) for k, records in runs.items()} for name, runs in scores.items()
                }
                against = (
                    ["scratch", "frozen", "persistence", "linear", "scratch_slow"] if period == "all" else ["scratch"]
                )
                for ref in against:
                    focus = "slow" if ref == "scratch_slow" else "online"
                    panels.append(
                        panel(
                            f"{label} · {window} vs. {DRIVE_MODELS[ref].lower()}",
                            "Speed RMSE",
                            pooled,
                            DRIVE_MODELS[ref],
                            DRIVE_MODELS[focus],
                            lower=True,
                        )
                    )
                if period == "all":
                    for record in labels:
                        values = {name: {k: r[record] for k, r in rows.items()} for name, rows in scores.items()}
                        panels.append(
                            panel(
                                f"{label} · record {record}",
                                "Speed RMSE",
                                values,
                                DRIVE_MODELS["scratch"],
                                DRIVE_MODELS["online"],
                                lower=True,
                            )
                        )
    return panels


SIGNAL_UNITS = {
    "original": "Original units",
    "deployment": "Change at deployment",
    "local": "Train and deploy",
    "scratch": "Scratch",
    "frozen": "Local frozen",
    "persistence": "Last value",
    "linear": "Linear fit",
}


def signal_scale(raw):
    panels = []
    for steps in raw["horizons"]:
        for name, ids in (("Motor", ["1", "2", "3", "11", "12"]), ("Tanks", ["tanks"])):
            values = {}
            for case, label in SIGNAL_UNITS.items():
                scores = [
                    unique(
                        ((r["init"], 0), t["methods"][case][str(steps)])
                        for r in raw["runs"]
                        for t in r["trials"]
                        if t["record"] == record
                    )
                    for record in ids
                ]
                values[label] = average_panels(scores)
            span = f"{100 * steps} ms" if name == "Motor" else f"{4 * steps} s"
            for ref in ("original", "deployment", "scratch", "persistence", "frozen", "linear"):
                panels.append(
                    panel(
                        f"{name} · {span} vs. {SIGNAL_UNITS[ref].lower()}",
                        "Speed RMSE" if name == "Motor" else "Water level RMSE",
                        values,
                        SIGNAL_UNITS[ref],
                        SIGNAL_UNITS["local"],
                        lower=True,
                    )
                )
    for record in ("1", "2", "3", "11", "12"):
        for steps in raw["horizons"]:
            values = {
                label: unique(
                    ((r["init"], 0), t["methods"][case][str(steps)])
                    for r in raw["runs"]
                    for t in r["trials"]
                    if t["record"] == record
                )
                for case, label in SIGNAL_UNITS.items()
            }
            panels.append(
                panel(
                    f"Motor · record {record} · {100 * steps} ms",
                    "Speed RMSE",
                    values,
                    SIGNAL_UNITS["original"],
                    SIGNAL_UNITS["local"],
                    lower=True,
                )
            )
    return panels


LIVE_BODIES = {
    "polar": "Telescoping arm",
    "arm": "Reaching arm",
    "tracker": "Tracker",
    "raw_drone": "Planar drone",
    "cartpole": "Cart and pole",
    "quad": "Quadcopter",
    "rover": "Rover",
}


def center_path(raw):
    methods = {"teacher": "One step", "path": "Two steps", "neutral": "No motor input", "random": "Random commands"}
    panels = []
    for metric, window in (
        ("mean", "Full visit"),
        ("early", "First five seconds"),
        ("late", "Last ten seconds"),
        ("crashes", "Crashes or falls"),
    ):
        for body in raw["bodies"]:
            if metric == "crashes" and body not in ("raw_drone", "cartpole", "quad"):
                continue
            values = {
                name: unique(
                    ((r["init"], t["seed"]), t[key][metric])
                    for r in raw["runs"]
                    for t in r["trials"]
                    if t["body"] == body
                )
                for key, name in methods.items()
            }
            unit = "Crashes or falls" if metric == "crashes" else "Mean reward"
            panels.append(
                panel(
                    f"{LIVE_BODIES[body]} · {window}",
                    unit,
                    values,
                    methods["teacher"],
                    methods["path"],
                    lower=metric == "crashes",
                )
            )
            live = {"body": body, "model": "path", "reference": "teacher", "seed": 42000, "stop": 1}
            panels[-1]["live"] = live
            if metric == "mean" and body == "polar":
                for control in ("neutral", "random"):
                    panels.append(
                        panel(
                            f"Telescoping arm · Full visit vs. {methods[control].lower()}",
                            unit,
                            values,
                            methods[control],
                            methods["path"],
                        )
                    )
                    panels[-1]["live"] = {**live, "reference": control}
    return panels


def motor_switch(raw):
    methods = {"baseline": "Steady wiring", "silent_reversal": "Switch training"}
    tests = (
        ("midpoint", "post20", "First 2 s after reversal"),
        ("midpoint", "post80", "Next 8 s after reversal"),
        ("midpoint", "full", "Reversed halfway · full visit"),
        ("unchanged", "full", "Unchanged · full visit"),
        ("reversed_start", "full", "Reversed from start · full visit"),
        ("midpoint", "cost_vs_unchanged", "Effect of reversal halfway"),
        ("reversed_start", "cost_vs_unchanged", "Effect of reversing at start"),
        ("midpoint", "recovery_command", "Reached recovery threshold"),
    )
    panels = []
    for group in (None, *raw["bodies"]):
        label = "Three bodies" if group is None else LIVE_BODIES[group]
        for wiring, metric, window in tests:
            values = {}
            recovery = metric == "recovery_command"
            for key, name in methods.items():
                samples = [
                    unique(
                        ((r["init"], t["seed"]), int(t[metric] is not None) if recovery else t[metric])
                        for r in raw["runs"]
                        if r["condition"] == key
                        for t in r["trials"]
                        if t["body"] == body and t["wiring"] == wiring
                    )
                    for body in (raw["bodies"] if group is None else [group])
                ]
                values[name] = average_panels(samples)
            unit = (
                "Recovery fraction"
                if recovery
                else "Reward change vs. unchanged"
                if metric == "cost_vs_unchanged"
                else "Mean reward"
            )
            panels.append(panel(f"{label} · {window}", unit, values, methods["baseline"], methods["silent_reversal"]))
            live = {"body": group or "tracker", "model": "switched", "reference": "steady", "seed": 40000, "stop": 1}
            if wiring != "unchanged":
                live["reverseAt"] = 101 if wiring == "midpoint" else 1
            panels[-1]["live"] = live
    return panels


def candidates(raw):
    labels = {
        "chosen": "Model choice",
        "random": "Random nonzero",
        "zero": "Zero command",
        "best": "Best in hindsight",
        "measured": "With true readings",
    }
    panels = []
    for subset, window in (("all", "All starts"), ("active", "Active starts")):
        for body in raw["public"]:
            values = {
                title: unique(
                    ((r["init"], t["seed"]), t[subset][key])
                    for r in raw["runs"]
                    for t in r["trials"]
                    if t["body"] == body and t[subset] is not None
                )
                for key, title in labels.items()
            }
            for base, focus in (("random", "chosen"), ("chosen", "best"), ("zero", "best")):
                panels.append(
                    panel(
                        f"{LIVE_BODIES[body]} · {window} vs. {labels[base].lower()}",
                        "Mean reward over 200 ms",
                        values,
                        labels[base],
                        labels[focus],
                    )
                )
                panels[-1]["live"] = {"body": body, "model": "ranking", "seed": 41000, "stop": 1}
    return panels


def studies(read):
    """Describe the interventions independently of the numerical panel builders."""
    catalog = [
        (
            "center-path",
            center_path,
            "Does predicting two steps help on a new arm?",
            "Two-step training improved control of the new sliding arm in all six fits. The average reward remained negative and the quadcopter crashed slightly more often, so the original model remains the default.",
            "Two versions of the same network saw the same pairs of commands. One trained on measured history before each step. The other had to predict the second outcome using its own first forecast. Both used the same two-step planner during evaluation.",
        ),
        (
            "motor-switch",
            motor_switch,
            "Can the model recover from reversed motors?",
            "Training on unexpected reversals helped in the first two seconds in four of six fits. That missed the five-fit threshold. Over the next eight seconds the average advantage disappeared.",
            "Half the training episodes had a silent change of motor signs. Each trained model drove an arm, a tracker and a rover with fixed weights. Paired copies kept the original wiring or started with reversed signs. The primary comparison averages the three bodies per trial.",
        ),
        (
            "candidates",
            candidates,
            "Did the model overlook a better command?",
            "The model ranked proposals better than a random nonzero choice on the arm and tracker in every fit. On the cart it did worse in every fit. Neither drone showed a consistent direction.",
            "At twelve planned decisions per visit we forked the simulator and held each command twice. The learner never saw these outcomes. The best realized choice is an upper bound for these proposals over 200 ms. True readings show what the same reward estimate would choose with perfect sensor forecasts.",
        ),
        (
            "ring",
            ring,
            "Can feedback teach a new goal?",
            "Centered motion learned to stay closer to a new ring using only feedback. It improved the last ten seconds in 22 of 24 pairs against center feedback and beat both simple controls in every pair.",
            "Two copies began on identical bodies. One received feedback for approaching the center and the other for staying a fixed distance away. Both trajectories were scored on both goals. The networks never saw this new reward function during pretraining. Each pair averages four familiar simulator families.",
        ),
        (
            "signal-scale",
            signal_scale,
            "Can the model learn local sensor units?",
            "Scaling each reading by its recent motion made the next prediction worse than the original units or training from scratch on both devices, in all six fits.",
            "Six pairs of networks predicted motor speed and tank level from recorded commands and past readings. We changed units during training and deployment, at deployment only, or neither. There are five motor recordings and one tank record. Repeating the fit does not add devices.",
        ),
        (
            "reward-space",
            reward_space,
            "Can varied rewards teach a new objective?",
            "More varied training reduced reward prediction error on the new ring goal in all six fits. It did not consistently improve the chosen actions and cost reward on the original goal.",
            "The same 4,058 weights saw identical simulated motion. In one condition half the trajectories got new rewards from random smooth functions. Both versions first saw the ring goal at evaluation. To separate inference from action selection we also scored identical exploratory readings with eight or zero labeled outcomes.",
        ),
        (
            "drives",
            drives,
            "Does simulation help predict a real motor?",
            "The primary test failed. With updates every 100 ms the pretrained model missed the next speed by slightly more than a model trained from scratch or a forecast of no change.",
            "At each start the model knows the planned voltages and past sensor changes. It predicts upcoming speed, then learns from the next measurement. Each fit reuses five recordings of one pulley, including three inputs with the same switching pattern. These are offline predictions. No motor was controlled.",
        ),
        (
            "episode-replay",
            episode_replay,
            "Does replaying earlier experiences help?",
            "Neither replay rule improved average early returns or learning on new arms over using recent experience alone. Keeping diverse examples protected prediction accuracy a little better than random replay.",
            "Each learner gets a single life. Both replay rules store up to 16 blocks of 16 real commands and responses. One samples uniformly over the lifetime. The other favors blocks with different directions of weight change. Both replay the same number of examples at the same update rate.",
        ),
        (
            "wire-confirm",
            wire_path,
            "Did longer forecasts help a second time?",
            "The mix improved full visits on both routes. Early return control improved in six of six training runs on generated bodies and four on lab bodies. The joint test needed five on each.",
            "Six new fits each ran eight new lives on both routes. We varied only the training schedule. The combined model still had 4,002 weights. Drone crashes also had to stay level or fall with slow updates. Zero motor input still crashed less often.",
        ),
        (
            "assignment",
            assignment,
            "Do the right signals get the weight?",
            "Both target readings ranked first on 97.4% of tracker plans. Moving the weights one place hurt all 48 tracker visits and 44 of 48 arm visits. The arm rarely put both target readings first.",
            "All copies use the same trained weights. We changed how each gain is applied, keeping the total with a rotation or the mean. A fourth copy kept the first plan’s gains. The evaluator identified target wires only after each visit. The original demonstration is excluded from all six new fits.",
        ),
        (
            "delay-path",
            delay_path,
            "Do longer forecasts reveal a motor delay?",
            "Four-step training helped the delayed arm use its own history. It hurt the ordinary arm, where swapping in the wrong history improved predictions in all 48 trials.",
            "Both arms have the same physics, starts and wiring. One delays commands by 100 ms. We measured the effects of opposite commands from matched poses, then tested control in separate visits. The same training data include several other delays.",
        ),
        (
            "wire-path",
            wire_path,
            "Do longer forecasts help the combined model?",
            "Mixing one-step and four-step updates improved return control on both routes. The model still lost ground to its paused copy.",
            "The same 4,002 weights predict motion and reward, and update the memory of each wire. A forecast block uses four recorded commands and its own predictions. We changed only the loss schedule. A forward pass through imagined states requires more work.",
        ),
        (
            "delay-check",
            delay_check,
            "Can it infer a hidden motor delay?",
            "Training with delays helped the delayed arm. When we matched both arms at rest, giving the model the wrong history improved its delayed-arm predictions in every trial.",
            "We held opposite commands for 200 ms and compared their measured effects. Fixed training used no added delay. Varied training included several delays but never 100 ms. Swapped histories come from the other arm under exactly the same commands.",
        ),
        (
            "center-check",
            center_check,
            "Do relative sensor weights help again?",
            "The change helped all five planned tests with fresh training runs. It also helped with reassigned goals. The three balancing and flight tasks still trailed zero commands.",
            "One network scores each sensor from its past motion. The other subtracts the mean score across sensors before weighting them. Both use the same eight recent rewards. Each generated trial averages four physical families. The native bodies are scored separately.",
        ),
        (
            "fresh",
            fresh,
            "Which gains transferred to a two-wheel rover?",
            "Training through switches and learning a memory per wire improved return control. Longer forecasts helped the delayed rover and hurt the ordinary one. Generated examples had no clear advantage.",
            "Six new sets of weights each faced eight matched lives on a mechanism excluded from training. The model saw two offsets and controlled two anonymous motors. The heading and extra delay were hidden. Compare within each panel because the known-goal and learned-reward models have different inputs and budgets.",
        ),
        (
            "stream",
            stream,
            "Should memory stay active across training batches?",
            "Keeping memory through unrelated batches hurt return control in all six runs compared with one switch and a fresh start per batch.",
            "Instead of starting with zero memory every 32 steps, the same network kept each state across shuffled training sequences and passes. Gradients stopped at each boundary. We tested this with and without a switch inside each sequence.",
        ),
        (
            "balanced",
            balanced,
            "Can we stop all sensors getting the same weight?",
            "Centering the scores made reward timing matter again. The stronger result came from centering motion scores, which helped in all five settings.",
            "Subtract the average sensor score before turning scores into weights. Keep the 4,058 parameters and all training examples. The reward-order control reverses past rewards only for this calculation. A saturated weight is within 0.01 of its upper or lower limit.",
        ),
        (
            "mixed-horizon",
            mixed_horizon,
            "Can one training schedule serve both arms?",
            "An even mix raised average reward across the two arms. The ordinary arm still started more slowly. The mix earned a test on the new rover.",
            "For half the updates we learned to predict four successive positions from a measured starting point. For the other half we learned one change at a time. The gradual mix varied the proportion over training. All four models got the same 4,096 updates.",
        ),
        (
            "cadence",
            cadence,
            "Does the timing of body changes matter?",
            "Three changes at fixed intervals hurt early returns compared with one. When the timing varied, three changes roughly matched one with slow online updates.",
            "Each training batch used the same sequences and donor bodies. We varied where the body changed, with one or three changes in 32 steps. The effect of extra switches compares those two counts with each timing rule.",
        ),
        (
            "memory-probe",
            memory_probe,
            "How often should the body change?",
            "One possible change beat three fixed changes with slow updates. The original comparison also changed the timing.",
            "The same recurrent model learned from intact episodes, one randomly placed switch or three switches at eight-step intervals. On returns we also ran two frozen copies, carrying or clearing only the recurrent state.",
        ),
        (
            "multistep",
            multistep,
            "Can the model learn to look further ahead?",
            "Four-step training improved control of the delayed arm but hurt the ordinary arm. Longer forecasts were often more accurate.",
            "Each training block contains four recorded commands. The baseline uses measured history. The alternatives use their own forecasts and learn either each change or the cumulative change. The controller still plans two steps ahead.",
        ),
        (
            "branches",
            branches,
            "Can a model generate useful experience?",
            "One-step imagined examples helped the delayed arm more than the ordinary arm. Prediction errors accumulated along longer branches.",
            "A second predictor supplied labels for alternative commands using only the recorded prefix. Compare replay with twice the practice, fresh physical episodes and identical commands run through the simulator. The teacher used another 4,096 updates.",
        ),
        (
            "wire-probe",
            wire_probe,
            "Which readings predict reward?",
            "Using reward history for signal weights failed on the tracker. Reversing the reward order left every selected action unchanged in a detailed check of one model.",
            "We changed only the evidence used to weight readings. The reversal and motion-size checks alter that evidence on frozen networks. Each simulated comparison averages four physical families within a trial.",
        ),
        (
            "meta-fit",
            meta_fit,
            "Can the starting weights make learning faster?",
            "Training for a bigger benefit from one update left higher prediction error afterward. Carrying experience still hurt on new arms.",
            "Each model saw the same episodes. We updated every starting weight using later predictions after one temporary gradient step. The two rates apply to that step. All deployed models used the same slow learning rule.",
        ),
        (
            "action-effect",
            action_effect,
            "Does learning the effect of an action help?",
            "Emphasizing the difference between opposite actions had mixed results. The delayed arm cannot respond to a new command immediately.",
            "From each simulated state we tried a command and its opposite on separate copies. Both models saw both outcomes. One put extra weight on predicting the difference. Only the original command advanced the training episode.",
        ),
    ]
    out = {}
    for name, build, title, finding, method in catalog:
        raw = read(name)
        entry = {"title": title, "finding": finding, "method": method, "panels": build(raw)}
        if counts := counts_for_study(raw, name):
            entry["diagnostics"] = counts
        if name == "mixed-horizon":
            entry.update(schedule_diagnostics(raw))
        out[name] = entry
    return out
