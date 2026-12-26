"""Rebuild the Round 12 reports and dashboard from the recorded arrays and model files."""

import argparse

from . import (
    actor_credit,
    allocation,
    archive,
    assessment,
    batch_scale,
    batching_results,
    between,
    blind_panel,
    blind_results,
    breadth,
    cadence,
    capacity,
    change_starts,
    changing_results,
    cohort,
    consequence,
    continuity,
    coverage,
    coverage_curves,
    coverage_eval,
    coverage_results,
    coverage_transfer,
    crossed,
    demo_results,
    depth_audit,
    depth_return,
    development,
    device_effects,
    domain,
    duration,
    duration_fixed,
    duration_transfer,
    endurance,
    equal,
    exchange,
    exposure,
    external,
    fall_audit,
    findings,
    flight,
    flight_budget,
    flight_budget_eval,
    flight_budget_results,
    flight_results,
    followthrough,
    frequency_fixed,
    frozen_probe,
    gradient_share,
    history_probe,
    hover_panel,
    installed,
    interference,
    joint,
    lasting,
    later_readings,
    lifetime_eval,
    lifetime_transfer,
    long_wiring,
    long_wiring_results,
    lookback,
    motor_memory,
    motor_noise,
    motor_strength,
    numerics,
    opportunity,
    pair_probe,
    physical_fixed,
    post,
    practice_length,
    practice_order,
    pretrain_probe,
    pretrain_scale,
    pretrain_scale_results,
    pretraining,
    private_timing,
    purposes,
    reach_probe,
    reach_switch,
    recovery_results,
    refinement_results,
    refit,
    request_value,
    response_learning,
    response_scale,
    rover_history,
    screen_results,
    shortlist,
    silent_value,
    spare_exchange,
    stability,
    state_distance,
    streaming,
    tables,
    teaching,
    temporal,
    time_credit,
    timing,
    unseen,
    utility,
    volatility,
    warm_eval,
    warm_transfer,
    warmup,
    wire_trace,
    wiring_reset,
)


def manifest():
    """Track every measurement and checkpoint used by the report. Validate their provenance separately."""
    checkpoints = set()
    for i in cohort.FITS:
        allocation.check(allocation.path(i), i)
        checkpoints.add(allocation.path(i))
        for case in cohort.STEPS:
            archive.checkpoint(case, i)
            checkpoints.add(archive.location(case, i))
        for step in pretraining.STEPS:
            pretraining.read(i, step)
            checkpoints.add(pretraining.files(i, step))
        for case in post.CASES:
            post.check(post.path(case, i), case, i)
            checkpoints.add(post.path(case, i))
    for i in utility.FITS:
        for step in pretraining.STEPS:
            pretraining.read(i, step)
            checkpoints.add(pretraining.files(i, step))
        for case in utility.LEARNED:
            utility.model(case, i)
            checkpoints.add(utility.path(case, i))
    if checkpoints != set(cohort.MODELS.glob("*.npz")):
        raise ValueError("Check the complete inventory of Round 12 models")
    sources = {cohort.DATA / name for name in archive.trials()}
    if sources != set(cohort.DATA.glob("*.npz")):
        raise ValueError("Check the inventory of Round 12 trials")
    interference.validate()
    sources.add(request_value.FILE)
    sources.update([timing.SAMPLES, archive.MANIFEST, development.ROOT / "index.json", interference.FILE, domain.FILE])
    identities = {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(sources | checkpoints)}
    identities.update(capacity.validate())
    identities.update(pretrain_scale.validate())
    identities.update(pretrain_probe.validate())
    identities.update(pair_probe.validate())
    hover_panel.validate()
    for name in hover_panel.PANELS:
        path = hover_panel.RECORDS / f"{name}.json.gz"
        identities[str(path.relative_to(cohort.FOLDER))] = archive.digest(path)
    identities.update(reach_switch.validate())
    identities.update(reach_probe.validate())
    identities.update(frozen_probe.validate())
    for file in sorted((cohort.FOLDER / "local-study").rglob("*")):
        if file.is_file():
            identities[str(file.relative_to(cohort.FOLDER))] = archive.digest(file)
    identities.update(cadence.validate())
    identities.update(refit.study.validate())
    identities.update(exposure.study.validate())
    identities.update(practice_length.validate())
    identities.update(later_readings.validate())
    identities.update(lifetime_eval.validate())
    identities.update(lifetime_transfer.validate())
    identities.update(history_probe.validate())
    identities.update(volatility.validate())
    identities.update(consequence.validate())
    identities.update(installed.validate())
    identities.update(endurance.validate())
    identities.update(motor_strength.validate())
    identities.update(coverage.validate())
    identities.update(coverage.retired_files())
    identities.update(coverage.validate(matched=True))
    identities.update(device_effects.validate())
    identities.update(batch_scale.validate())
    identities.update(flight_budget.validate())
    identities.update(flight_budget_eval.validate())
    identities.update(long_wiring.validate())
    identities.update(gradient_share.validate())
    identities.update(lookback.validate())
    identities.update(coverage_eval.validate())
    identities.update(coverage_transfer.validate())
    identities.update(flight.validate())
    identities.update(coverage.validate(followup=True))
    identities.update(coverage_eval.validate(plan=coverage_eval.REFINEMENT))
    identities.update(coverage_transfer.validate(refinement=True))
    identities.update(flight.validate(plan=coverage_eval.REFINEMENT))
    identities.update(coverage_curves.validate())
    identities.update(rover_history.validate())
    identities.update(wiring_reset.validate())
    identities.update(state_distance.validate())
    identities.update(practice_order.validate())
    identities.update(fall_audit.validate())
    identities.update(coverage.validate(recovery=True))
    identities.update(coverage_eval.validate(plan=coverage_eval.RECOVERY))
    identities.update(flight.validate(plan=coverage_eval.RECOVERY))
    identities.update(coverage.validate(batching=True))
    identities.update(coverage_eval.validate(plan=coverage_eval.BATCHING))
    identities.update(flight.validate(plan=coverage_eval.BATCHING))
    identities.update(coverage.validate(changing=True))
    identities.update(coverage_eval.validate(plan=coverage_eval.CHANGING))
    identities.update(flight.validate(plan=coverage_eval.CHANGING))
    identities.update(change_starts.validate())
    identities.update(blind_panel.validate())
    identities.update(demo_results.validate())
    identities.update(followthrough.validate())
    identities.update(between.validate())
    identities.update(external.validate())
    identities.update(response_scale.validate())
    identities.update(crossed.validate())
    identities.update(equal.validate())
    identities.update(opportunity.validate())
    identities.update(spare_exchange.validate())
    identities.update(private_timing.validate())
    identities.update(motor_noise.validate())
    identities.update(numerics.validate())
    identities.update(response_learning.validate())
    identities.update(unseen.validate())
    identities.update(purposes.validate())
    identities.update(teaching.validate())
    identities.update(actor_credit.validate())
    identities.update(silent_value.validate())
    identities.update(time_credit.validate())
    identities.update(lasting.validate())
    identities.update(depth_audit.validate())
    identities.update(depth_return.validate())
    identities.update(temporal.validate())
    identities.update(duration.validate())
    identities.update(duration_transfer.validate())
    identities.update(duration_fixed.validate())
    identities.update(duration.validate(duration.FOLLOWUP))
    identities.update(duration_transfer.validate(frequency=True))
    identities.update(frequency_fixed.validate())
    identities.update(physical_fixed.validate())
    identities.update(warmup.validate())
    identities.update(warm_eval.validate())
    identities.update(warm_transfer.validate())
    return identities


def notes():
    return ["round-12/" + p.name for p in sorted(cohort.FOLDER.glob("*.md"))]


def horizon_chart(practice, physical):
    """Keep the original forecast, short hindsight and long hindsight aligned at every horizon."""
    return {
        group: {
            horizon: {k: row[k]["gain"]["gain"] for k in ("forecast", "best4", "best8", "best16", "best32")}
            for horizon, row in spec["horizons"].items()
        }
        for group, spec in (("practice", practice), *physical.items())
    }


def depth_chart(audit, study):
    return {
        "decisions": audit["histories"],
        "estimates": {
            key: {k: row[k]["gain"] for k in ("agreement", "smaller", "cosine")}
            for key, row in audit["paid"]["sampled"].items()
        },
        "rows": {
            key: {
                name: {f: row["main"][f] for f in ("mean", "net", "calls")} | {"transfer": row["transfer"]["net"]}
                for name, row in series["records"].items()
            }
            for key, series in study["cases"].items()
        },
        "tests": study["tests"],
    }


def warm_chart(study, transfer):
    """Keep the forecast, action and control metrics on distinct scales."""
    data = {}
    for stage in warmup.STAGES[1:]:
        data[stage] = {}
        for case in warmup.CASES:
            src = study["records" if stage == "online" else stage][case]
            key = case + "-" + stage
            forecast = study["prediction"][key]
            actions = study["interventions"][key]["0"]["160"]
            data[stage][case] = {
                "main": src["mean"],
                "additional": src["transfer"],
                "motion": forecast["motion"],
                "reward": forecast["miss"],
                "order": actions["ordering"]["weighted"],
                "choice": actions["choice"]["gain"],
                "failures": sum(sum(src[k].values()) for k in ("ordinary", "delayed_failures")),
            }
    return {
        "labels": warmup.LABELS,
        "stages": data,
        "physics": {key: study["prediction"]["physics"][k] for key, k in (("motion", "motion"), ("reward", "miss"))},
        "tests": study["tests"],
        "transfer": {k: {s: transfer[s]["records"][k]["mean"] for s in transfer} for k in warmup.CASES},
    }


def subset(tests):
    return {k: {f: v for f, v in t.items() if f != "blocks"} for k, t in tests.items()}


def lifetime_chart(study, transfers):
    return {
        "seconds": study["seconds"],
        "tests": subset(study["tests"]["primary"]),
        "names": lifetime_eval.study.LABELS,
        "records": {
            k: {
                "groups": {
                    group: {m: data[m] for m in ("reward", "calls", "crashes", "late")}
                    for group, data in {"main": row["main"], "extra": row["extra"], **row["body"]}.items()
                },
                "transfer": {s: transfer["records"][k]["mean"] for s, transfer in transfers.items()},
            }
            for k, row in study["records"].items()
        },
    }


def history_chart(study):
    return {
        "age": study["age"],
        "records": {
            k: {
                group: {
                    arm: {f: a[f] for f in ("prefix", "mean", "late", "requests", "crashes")} for arm, a in r.items()
                }
                for group, r in parts.items()
            }
            for k, parts in study["records"].items()
        },
    }


def continuity_chart(study):
    return {
        "labels": continuity.LABELS,
        "comparisons": continuity.PRIMARY,
        "tests": subset(study["tests"]["primary"]),
        "scores": {
            k: {
                "mean": v["main"]["reward"][-1],
                "early": v["main"]["reward"][2],
                "late": v["main"]["late"],
                "extra": v["extra"]["reward"][-1],
            }
            for k, v in study["records"].items()
        },
    }


def physical_files_chart(study):
    return {
        "candidate": study["candidate"],
        "passed": study["passed"],
        "files": {
            k: {
                "model": study["identities"][k]["model"],
                "mean": row["mean"],
                "reversal": study["means"][k]["reversal"],
                "flight": {field: study["flight"][k][field] for field in ("mean", "clear")},
                "both": study["both"].get(k),
            }
            for k, row in study["records"].items()
        },
        "tests": study["tests"],
        "decisions": {k: v["decision"] for k, v in study["guards"].items()},
    }


def dashboard(r, x, times, metadata):
    """Supply only fields used by the dashboard. Keep every block in the research files."""

    def view(study):
        rows = study["records"]
        fields = ("mean", "early", "late", "margins", "bodies", "ordinary", "delayed_failures", "transfer", "calls")
        out = {
            "records": {k: {f: t[f] for f in fields if f in t} for k, t in rows.items()},
            "tests": subset(study["tests"]),
        }
        if "guards" in study:
            out.update(
                timing=subset(study.get("timing", {})),
                guards={
                    k: {
                        "decision": t["decision"],
                        "means": t["means"],
                        "changes": {m: v["gain"] for m, v in t["changes"].items()},
                    }
                    for k, t in study["guards"].items()
                },
            )
        return out

    def methods(name):
        return {k: v["mean"] for k, v in x["methods"][name].items()}

    report = {k: view(r[k]) for k in ("primary", "stages", "post", "allocation")}
    if "warmup" in r:
        report["warmup"] = warm_chart(r["warmup"], r["warm_transfer"])
    if "stability" in r:
        report["stability"] = {
            key: {
                "records": study["records"],
                "changes": {k: {"total": t["events"], "primary": t["primary"]} for k, t in study["changes"].items()},
            }
            for key, study in r["stability"].items()
        }
    for experiment in ("duration", "frequency"):
        if experiment not in r:
            continue
        study, transfer, fixed = (r[experiment + suffix] for suffix in ("", "_transfer", "_fixed"))
        report[experiment] = {
            "tests": subset(study["tests"]),
            "records": {
                k: {
                    "ordinary": v["mean"],
                    "reversal": study["goals"][k]["actual"],
                    "additional": v["transfer"],
                    "previous": study["goals"][k]["previous"],
                    **{suite: source["records"][k]["mean"] for suite, source in transfer.items() if k != "rank"},
                }
                for k, v in study["records"].items()
            },
            "installed": {
                k: {"ordinary": row["mean"], "reversal": fixed["means"][k]["reversal"]}
                for k, row in fixed["records"].items()
            },
            "fixedPass": fixed["passed"],
            "acrossRuns": study["guards"][fixed["candidate"]]["decision"]["against_rank"]
            and study["tests"]["versus_rank"]["passed"],
        }
    if "depth_return" in r:
        report["depth"] = depth_chart(r["depth_audit"], r["depth_return"])
    if "lasting" in r:
        report["horizons"] = horizon_chart(r["time_credit"], r["lasting"])
    if "temporal" in r:
        study = r["temporal"]
        report["temporal"] = {
            "terms": study["terms"],
            "records": {
                k: {field: row[field] for field in ("mean", "transfer")} for k, row in study["records"].items()
            },
            "tests": study["tests"],
        }
    if "external" in r:
        benchmark = r["external"]
        report["external"] = {
            **benchmark,
            "records": {k: benchmark["records"][k] for k in external.MAIN},
            "response": r.get("response"),
            "crossed": r.get("crossed"),
            "equal": r.get("equal"),
            "messages": r.get("messages"),
            "unseen": r.get("unseen"),
        }
    if "between" in r:
        report["between"] = {
            key: {
                "rewards": [row["rates"][k]["mean"] for k in between.SCHEDULES],
                "truth": row["truth"]["gain"],
                "skip": row["skip"]["gain"],
            }
            for key, row in r["between"].items()
        }
    if "spare" in r:
        report["spare"] = {
            key: {name: {f: row[f] for f in ("mean", "transfer", "extra")} for name, row in v.items()}
            for key, v in r["spare"].items()
        }
    if "spare_exchange" in r:
        report["spare_exchange"] = {
            key: {group: {field: row[field] for field in ("gain", "changed")} for group, row in v.items()}
            for key, v in r["spare_exchange"].items()
        }
    if "silent_value" in r:
        report["silent_value"] = {
            group: {
                ms: {k: v["gain"] for k, v in row["net"]["tests"].items()} for ms, row in record["horizons"].items()
            }
            for group, record in r["silent_value"].items()
        }
    if "actor" in r:
        report["actor"] = {
            group: {
                k: {
                    "command": q["forecast"]["command"]["cosine"],
                    "parameters": q["forecast"]["parameters"]["cosine"],
                    **{t: q[t]["fresh"]["positive"]["gain"] for t in actor_credit.TEACHERS},
                }
                for k, q in cases.items()
            }
            for group, cases in r["actor"].items()
        }
    if "private_timing" in r:
        study = r["private_timing"]
        report["private_timing"] = {
            "records": {
                key: {
                    group: {field: row[group][field] for field in ("mean", "calls", "net")}
                    for group in ("main", "transfer")
                }
                for key, row in study["records"].items()
            },
            "tests": subset(study["tests"]),
        }
    if "motor_noise" in r:
        report["motor_noise"] = {
            key: {method: val["main"]["mean"] for method, val in records.items()}
            for key, records in r["motor_noise"].items()
        }
    if "capacity" in r:
        c = r["capacity"]
        report["capacity"] = {
            **view(c),
            "fits": len(c["fits"]),
            "parameters": c["parameters"],
            "interactions": subset(c["interactions"]),
            "training": {
                k: {
                    "goals": c["goals"][k]["mean"],
                    "physics_error": c["prediction"][k]["physics"]["motion"],
                    "goal_error": c["prediction"][k]["goals"]["motion"],
                    "ordering": [
                        v["tests"][ms]["common"]["ordering"]["weighted"]
                        for v in (c["interventions"][k]["0"], c["interventions"][k]["40"])
                        for ms in ("40", "160")
                    ],
                }
                for k in c["records"]
            },
        }
    if "practice_length" in r:
        report["practiceLength"] = {
            k: {
                g: {m: {p: row[g][m][p] for p in practice_length.PERIODS} for m in practice_length.FIELDS}
                for g in practice_length.GROUPS
            }
            for k, row in r["practice_length"].items()
        }
    if "later_readings" in r:
        late = r["later_readings"]
        report["laterReadings"] = {
            g: {
                "idle": late["idle"][g]["late"],
                **{k: {s: v[g]["late"] for s, v in late[k].items()} for k in later_readings.CASES},
            }
            for g in practice_length.GROUPS
        }
    if "lifetime" in r:
        report["lifetime"] = lifetime_chart(r["lifetime"], r["lifetime_transfer"])
    if "history_probe" in r:
        report["historyProbe"] = history_chart(r["history_probe"])
    if "continuity" in r:
        report["continuity"] = continuity_chart(r["continuity"])
    for experiment in ("cadence", "refit", "exposure"):
        if experiment not in r:
            continue
        study = r[experiment]
        report[experiment] = {
            "tests": subset(study["tests"]),
            "traded": study["traded"],
            "timeline": {k: list(row["requested"]["by_age"].values()) for k, row in study["records"].items()},
            "records": {
                k: {
                    a: {metric: v[metric] for metric in ("mean", "transfer", "calls", "extra_calls")}
                    for a, v in row.items()
                }
                for k, row in study["records"].items()
            },
        }
    if "utility" in r:
        u = r["utility"]
        report["utility"] = dict(
            **view(u),
            ordinary=subset(u["ordinary"]),
            reversal=u["reversal"],
            cable=u["cable"],
            goals=u["goals"],
            example=u["example"],
            parent=subset(u["parent"]),
            visible=subset(u["visible"]),
        )
    if "followthrough" in r:
        report["followthrough"] = {
            key: {
                name: {
                    **{a: row[a]["mean"] for a in ("once", "private", "fresh")},
                    "response": row["cable"]["gap"]["response"]["gain"],
                    "recovery": row["cable"]["recovery"]["free"],
                }
                for name, row in series["records"].items()
            }
            for key, series in r["followthrough"].items()
        }
    if "volatility" in r:
        v = r["volatility"]
        report["volatility"] = dict(
            **view(v),
            changes=subset(v["comparisons"]),
            scores={
                k: {event: {"mean": t["mean"], "memory": t["memory"]["gain"]} for event, t in row.items()}
                for k, row in v["scores"].items()
            },
        )
    if "consequences" in r:
        report["consequences"] = {
            key: {
                "tests": subset(series["tests"]),
                "ordering": subset(series["ordering"]),
                "recovery": subset(series["recovery"]),
                "records": {
                    k: {
                        **{field: v[field] for field in ("mean", "transfer", "order", "own_gain", "memory")},
                        "practice": v["practice"]["order"],
                        "goal": v["goal"],
                        "wire": [v["lags"][str(d)]["wire_order"] for d in archive.DELAYS],
                        "motor": [v["lags"][str(d)]["motor_alignment"] for d in archive.DELAYS],
                        "benefit": [v["lags"][str(d)]["memory"] for d in archive.DELAYS],
                        "challengers": [
                            {
                                name: v["lags"][str(d)]["challenger_" + name]
                                for name in ("weighted", "keep", "upside", "downside", "single_gain")
                            }
                            for d in archive.DELAYS
                        ],
                    }
                    for k, v in series["records"].items()
                },
            }
            for key, series in r["consequences"].items()
        }
    if "breadth" in r:
        report["breadth"] = {
            key: {
                name: {
                    field: row[field]
                    for field in (
                        "realized",
                        "predicted",
                        "possible",
                        "targeted_possible",
                        "targeted_realized",
                        "random_vs_direct",
                        "targeted_vs_direct",
                    )
                }
                for name, row in series.items()
            }
            for key, series in r["breadth"].items()
        }
    if "teaching" in r:
        report["teaching"] = {
            "terms": r["teaching"]["terms"],
            "tests": {
                k: {f: {x: q[x] for x in ("gain", "low", "high", "positive")} for f, q in v.items()}
                for k, v in r["teaching"]["tests"].items()
            },
            "records": {
                k: {f: v[f] for f in ("mean", "transfer", "motion")} for k, v in r["teaching"]["records"].items()
            },
        }
    if "purposes" in r:
        report["decision"] = wire_trace.example()
        report["purposes"] = {
            "wrong": r["purposes"]["wrong"],
            "records": {k: v["matrix"] for k, v in r["purposes"]["records"].items()},
        }
    if "shortlist" in r:
        report["shortlist"] = {
            series: {
                k: [
                    {field: v[field] for field in ("all", "top", "shortlist", "final", "advantage")}
                    for v in m["actor"]["lags"]
                ]
                for k, m in records.items()
            }
            for series, records in r["shortlist"].items()
        }
    if "assessment" in r:
        report["assessment"] = {
            key: {
                name: {
                    "ms": row["ms"],
                    "stale": row["stale"],
                    "equal": sum(v["order"]["equal"] for v in row["lags"].values()) / len(archive.DELAYS),
                    **{
                        a: row[a]["gain"]
                        for a in (
                            "probability_vs_constant",
                            "probability_vs_reassigned",
                            "error_vs_constant",
                            "error_vs_reassigned",
                        )
                    },
                }
                for name, row in series.items()
            }
            for key, series in r["assessment"].items()
        }
    if "endurance" in r:
        report["endurance"] = r["endurance"]
    if "coverage" in r:
        study = r["coverage"]
        report["coverage"] = {
            **{k: study[k] for k in ("labels", "visits", "tests", "panels", "means", "goals")},
            "guards": {k: v["decision"] for k, v in study["guards"].items()},
            "memory": study["contrasts"]["continuous-clear"],
            "external": {
                suite: {k: row["mean"] for k, row in panel["records"].items()}
                for suite, panel in r["coverage_transfer"].items()
            },
        }
    if "flight" in r:
        report["flight"] = {k: r["flight"][k] for k in ("rows", "test", "retained", "bodies", "sensitivity")}
    if "refinement" in r:
        study = r["refinement"]
        report["refinement"] = {
            **{k: study[k] for k in ("labels", "tests", "panels", "means", "flight")},
            "guards": {k: v["decision"] for k, v in study["guards"].items()},
            "retained": {k: v["retained"] for k, v in study["protections"].items()},
            "external": {
                suite: {k: row["mean"] for k, row in panel["records"].items()}
                for suite, panel in r["refinement_transfer"].items()
            },
        }
    if "blind" in r:
        report["blind"] = r["blind"]
    for key in ("device_effects", "batch_scale", "flight_budget", "long_wiring", "gradient_share", "demonstration"):
        if key in r:
            report[key] = r[key]
    if "rover_history" in r:
        report["rover_history"] = r["rover_history"]
    if "motor_memory" in r:
        original = r["motor_memory"]["coverage"]
        report["motor_memory"] = {
            key: {
                "fits": row["fits"],
                "means": row["means"],
                "comparison": row["changes"]["continuous-clear"]["tracker_10-12"],
            }
            for key, row in original.items()
        }
        report["wiring_reset"] = r["wiring_reset"]
        report["state_distance"] = r["state_distance"]
    if "changing" in r:
        report["changing"] = {
            k: r["changing"][k]
            for k in ("labels", "starts", "means", "tests", "below", "sensitivity", "isolated", "interaction")
        }
    if "physical_fixed" in r:
        report["physical_fixed"] = physical_files_chart(r["physical_fixed"])
    if "batching" in r:
        study = r["batching"]
        report["batching"] = {
            k: study[k]
            for k in (
                "labels",
                "means",
                "below",
                "tests",
                "changes",
                "sensitivity",
                "restart",
                "restart_tests",
                "restart_passed",
            )
        }
    if "recovery" in r:
        study = r["recovery"]
        report["recovery"] = {
            "tests": study["tests"],
            "means": study["means"],
            "below": study["below"],
            "labels": study["labels"],
            "derivative": r["fall_audit"]["records"]["pooled"],
            "order": r["practice_order"],
            "curves": r["coverage_curves"],
        }
    if "installed" in r:
        current = r["installed"]
        report["installed"] = {
            "records": {
                k: {
                    **{field: v[field] for field in ("mean", "margins", "transfer")},
                    "reversal": current["means"][k]["reversal"],
                }
                for k, v in current["records"].items()
            },
            "both": current["both"],
            "decisions": {k: v["decision"] for k, v in current["guards"].items()},
        }
    if x.get("effects"):
        report["effects"] = {
            k: {
                lag: {field: v["160"][field] for field in ("brier", "body_brier", "ordering", "common")}
                for lag, v in row["tests"].items()
            }
            for k, row in x["effects"].items()
        }
        report["sensor"] = {
            k: {
                "control": row["control"],
                "matched": [
                    {
                        "error": item["error"],
                        "gain": item["estimated"] - x["effects"]["w3072"]["sensor"][j]["unchanged"],
                    }
                    for j, item in enumerate(row["common_sensor"])
                ],
            }
            for k, row in x["effects"].items()
        }
    if x.get("opportunity"):
        q = x["opportunity"]
        report["private_calls"] = {
            "probe": q["probes"]["bq"]["overall"],
            "sharp": q["sharp"]["requested"]["net"],
            "sharp_exchange": q["sharp"]["exchange"]["net"],
        }
    if x.get("order") and x.get("practice"):
        report["order"] = {
            k: {
                "practice": x["practice"][k]["common"]["160"]["ordering"]["weighted"],
                "fixed": [v["tests"][str(lag)]["160"]["common"]["ordering"]["weighted"] for lag in archive.DELAYS],
                "gain": [v["tests"][str(lag)]["160"]["choice"]["gain"] for lag in archive.DELAYS],
                "control": v["control"],
            }
            for k, v in x["order"].items()
        }
    if x.get("joint"):
        report["interaction_examples"] = x["joint_examples"]
        report["interactions"] = {
            k: {
                "control": v["control"],
                "transfer": v["transfer"],
                "lags": {
                    d: {
                        f: row["wide"]["160"][f]
                        for f in ("mae", "zero_mae", "flip_count", "cases", "robust_both", "predicted_flips")
                    }
                    for d, row in v["corner"].items()
                },
            }
            for k, v in x["joint"].items()
        }
    if x.get("slopes"):
        report["nudges"] = {
            k: {
                "control": v["control"],
                "transfer": v["transfer"],
                "lags": {
                    d: {
                        "weighted": t["160"]["order"]["weighted"],
                        "random": t["160"]["gain_random"],
                        "original": t["160"]["gain_w"],
                        "best": t["160"]["best_w"],
                        "neither": t["160"]["neither"],
                    }
                    for d, t in v["nudges"].items()
                },
            }
            for k, v in x["slopes"].items()
        }
    report.update(
        notes=notes(),
        fits=len(cohort.FITS),
        starts=len(cohort.FITS) * cohort.LIVES,
        parameters=101640,
        exchange=r["exchange"],
        requests=r.get("requests"),
        allocation_starts=allocation.LIVES * len(cohort.FITS),
        bodies=list(archive.BODIES),
        main=list(streaming.MAIN),
        delays=list(archive.DELAYS),
        pilots=len(metadata["pilots"]),
        calibration=[v["all"] for v in r["calibration"]["physics-full"]],
        cue=[
            {
                "gap": v["gap"],
                "change": v["cue"]["gain"],
                "free": v["active"],
                "recovery": v["recovery"],
                "response": v["effects"]["replay"]["gain"],
            }
            for v in r["retention"]["control"]["post-physics"]
        ],
        latency={k: v["synchronous_packets"] for k, v in times.items()},
        planning={
            "scores": methods("ag-depth"),
            "short": methods("av-depth"),
            "fresh": methods("av-fresh"),
            "impact": x["impact"],
            "checks": x["comparison"]["ao-depth"],
            "intervention": x["interventions"]["af3072-later"]["requested"],
            "events": x["events"],
            "repeated": {
                k: {
                    clock: {
                        m: {"score": t["scores"][m]["score"], "wins": t["wins"].get(m)}
                        for m in ("learned", "none", "shuffled")
                    }
                    for clock, t in clocks.items()
                }
                for k, clocks in x.get("arrival_repeats", {}).items()
            },
            "private": {
                k: {method: q["net"] for method, q in scores.items()} for k, scores in (x.get("private") or {}).items()
            },
        },
        preference=x["preference"],
    )
    return report


def publish(*, check):
    metadata = development.validate()
    identities = manifest()
    if check:
        findings.write_json(cohort.DATA / "manifest.json", identities, check=True)
    r = findings.repeated()
    r["allocation"] = allocation.summary()
    r["exchange"] = exchange.summary()
    r["requests"] = request_value.summary()
    r["utility"] = utility.summary()
    r["utility"]["example"] = utility.examples()
    r["capacity"] = capacity.summary()
    r["pretrain_scale"] = pretrain_scale_results.summary()
    r["pretrain_probe"] = pretrain_probe.summary()
    r["pair_probe"] = pair_probe.summary()
    r["hover_panel"] = hover_panel.summary()
    r["reach_switch"] = reach_switch.summary()
    r["reach_probe"] = reach_probe.summary()
    r["frozen_probe"] = frozen_probe.summary()
    r["screens"] = screen_results.summary()
    r["cadence"] = cadence.summary()
    r["refit"] = refit.summary()
    r["exposure"] = exposure.summary()
    r["practice_length"] = practice_length.summary()
    r["later_readings"] = later_readings.summary()
    r["lifetime"] = lifetime_eval.summary()
    r["lifetime_transfer"] = lifetime_transfer.summary()
    r["history_probe"] = history_probe.summary()
    r["continuity"] = continuity.summary(r["lifetime"])
    r["volatility"] = volatility.summary()
    r["consequences"] = consequence.summary()
    r["assessment"] = assessment.summary(r["consequences"])
    r["shortlist"] = shortlist.summary(r["consequences"])
    r["breadth"] = breadth.summary()
    r["installed"] = installed.summary()
    r["endurance"] = endurance.summary()
    r["motor_strength"] = motor_strength.summary()
    r["coverage"] = coverage_results.summary()
    r["device_effects"] = device_effects.summary()
    r["batch_scale"] = batch_scale.summary()
    r["flight_budget"] = flight_budget_results.summary()
    r["long_wiring"] = long_wiring_results.summary()
    r["gradient_share"] = gradient_share.summary()
    r["coverage_transfer"] = coverage_transfer.summary()
    r["flight"] = flight_results.summary(r["coverage"])
    r["refinement_transfer"] = coverage_transfer.summary(refinement=True)
    r["refinement"] = refinement_results.summary(r["refinement_transfer"])
    r["coverage_curves"] = coverage_curves.summary()
    r["rover_history"] = rover_history.summary()
    r["motor_memory"] = motor_memory.summary()
    r["wiring_reset"] = wiring_reset.summary()
    r["state_distance"] = state_distance.summary()
    r["changing"] = changing_results.summary()
    r["coverage_interpolation"] = coverage_curves.summary(interior=True)
    r["practice_order"] = practice_order.summary()
    r["fall_audit"] = fall_audit.summary()
    r["recovery"] = recovery_results.summary()
    r["batching"] = batching_results.summary()
    r["blind"] = blind_results.summary()
    r["demonstration"] = demo_results.summary()
    r["followthrough"] = followthrough.summary()
    r["between"] = between.summary()
    r["spare"] = opportunity.summary()
    r["spare_exchange"] = spare_exchange.summary()
    r["private_timing"] = private_timing.summary()
    r["motor_noise"] = motor_noise.summary()
    r["numerics"] = numerics.summary()
    r["external"] = external.summary()
    r["response"] = response_scale.summary()
    r["crossed"] = crossed.summary()
    r["equal"] = equal.summary()
    r["messages"] = response_learning.summary()
    r["unseen"] = unseen.summary()
    r["purposes"] = purposes.summary()
    r["teaching"] = teaching.summary()
    r["actor"] = actor_credit.summary()
    r["silent_value"] = silent_value.summary()
    r["time_credit"] = time_credit.summary()
    r["lasting"] = lasting.summary()
    r["depth_audit"] = depth_audit.summary()
    r["depth_return"] = depth_return.summary()
    r["temporal"] = temporal.summary()
    r["duration"] = duration.summary()
    r["duration_transfer"] = duration_transfer.summary()
    r["duration_fixed"] = duration_fixed.summary()
    r["frequency"] = duration.summary(duration.FOLLOWUP)
    r["frequency_transfer"] = duration_transfer.summary(frequency=True)
    r["frequency_fixed"] = frequency_fixed.summary()
    r["physical_fixed"] = physical_fixed.summary()
    r["stability"] = stability.summary()
    r["warmup"] = warm_eval.summary()
    r["warm_transfer"] = warm_transfer.summary()
    x = findings.pilot_summary(metadata)
    chosen = joint.nominations(x["screen"])
    combined, scaled = consequence.extensions(chosen["driver"], chosen["reader"])
    if consequence.SERIES.get("combined") != combined or consequence.SERIES.get("scaled") != scaled:
        raise ValueError("The continuation studies do not match the recorded nominations")
    x["practice"] = domain.read()
    times = findings.latencies()
    for file, content in (
        ("results.md", tables.checks(r)),
        ("diagnostics.md", tables.diagnostics(r, times)),
        ("measurements.md", tables.pilots(x, metadata)),
        ("scaling.md", tables.capacity_results(r["capacity"]) + tables.equal_results(r["equal"])),
        ("pretrain-scale.md", pretrain_scale_results.results(r["pretrain_scale"])),
        ("pretrain-probe.md", pretrain_probe.results(r["pretrain_probe"])),
        ("local-screens.md", screen_results.results(r["screens"])),
        ("pair-probe.md", pair_probe.results(r["pair_probe"])),
        ("hover-panel.md", hover_panel.results(r["hover_panel"])),
        ("reach-switch.md", reach_switch.results(r["reach_switch"])),
        ("reach-probe.md", reach_probe.results(r["reach_probe"])),
        ("frozen-probe.md", frozen_probe.results(r["frozen_probe"])),
        ("cadence.md", cadence.results(r["cadence"])),
        ("refit.md", refit.results(r["refit"])),
        ("exposure.md", exposure.results(r["exposure"])),
        ("practice-length.md", practice_length.results(r["practice_length"])),
        ("later-readings.md", later_readings.results(r["later_readings"])),
        ("lifetime.md", lifetime_eval.results(r["lifetime"], r["lifetime_transfer"])),
        ("history.md", history_probe.results(r["history_probe"])),
        ("continuity.md", continuity.results(r["continuity"], r["lifetime_transfer"])),
        ("decisions.md", tables.action_results(x["slopes"])),
        ("interactions.md", tables.interaction_results(x["joint"])),
        ("credit.md", tables.credit_results(x)),
        ("order.md", tables.order_results(x)),
        ("corrections.md", tables.corrections(x["correction"])),
        ("selection.md", tables.nominations(x["screen"])),
        ("installed.md", tables.installed_results(r["installed"])),
        ("endurance.md", endurance.results(r["endurance"])),
        ("motor-strength.md", motor_strength.results(r["motor_strength"])),
        ("coverage.md", coverage_results.results(r["coverage"])),
        ("device-effects.md", device_effects.results(r["device_effects"])),
        ("batch-scale.md", batch_scale.results(r["batch_scale"])),
        ("flight-budget.md", flight_budget_results.results(r["flight_budget"])),
        ("long-wiring.md", long_wiring_results.results(r["long_wiring"])),
        ("gradient-share.md", gradient_share.results(r["gradient_share"])),
        ("coverage-transfer.md", coverage_transfer.results(r["coverage_transfer"])),
        ("flight.md", flight_results.results(r["flight"])),
        ("refinement.md", refinement_results.results(r["refinement"])),
        ("refinement-transfer.md", coverage_transfer.results(r["refinement_transfer"], refinement=True)),
        ("coverage-curves.md", coverage_curves.results(r["coverage_curves"], r["coverage_interpolation"])),
        ("rover-history.md", rover_history.results(r["rover_history"])),
        ("motor-memory.md", motor_memory.results(r["motor_memory"])),
        ("wiring-reset.md", wiring_reset.results(r["wiring_reset"])),
        ("state-distance.md", state_distance.results(r["state_distance"])),
        ("changing.md", changing_results.results(r["changing"])),
        ("practice-order.md", practice_order.results(r["practice_order"])),
        ("fall-audit.md", fall_audit.results(r["fall_audit"])),
        ("recovery.md", recovery_results.results(r["recovery"])),
        ("batching.md", batching_results.results(r["batching"])),
        ("blind.md", blind_results.results(r["blind"])),
        ("demo.md", demo_results.results(r["demonstration"])),
        ("followthrough.md", tables.followthrough_results(r["followthrough"])),
        ("between.md", tables.between_results(r["between"])),
        ("spare.md", tables.spare_results(r["spare"])),
        ("spare-exchange.md", spare_exchange.results(r["spare_exchange"])),
        ("private-timing.md", private_timing.results(r["private_timing"])),
        ("motor-noise.md", motor_noise.results(r["motor_noise"])),
        ("numerics.md", numerics.results(r["numerics"])),
        ("unseen.md", unseen.results(r["unseen"])),
        ("purposes.md", purposes.results(r["purposes"])),
        ("teaching.md", teaching.results(r["teaching"])),
        ("actor.md", actor_credit.results(r["actor"])),
        ("silent-value.md", silent_value.results(r["silent_value"])),
        ("time-credit.md", time_credit.results(r["time_credit"])),
        ("lasting.md", lasting.results(r["lasting"])),
        ("depth-audit.md", depth_audit.results(r["depth_audit"])),
        ("depth-return.md", depth_return.results(r["depth_return"])),
        ("temporal.md", temporal.results(r["temporal"])),
        ("duration.md", duration.results(r["duration"])),
        ("duration-transfer.md", duration_transfer.results(r["duration_transfer"])),
        ("duration-fixed.md", duration_fixed.results(r["duration_fixed"])),
        ("frequency.md", duration.results(r["frequency"], duration.FOLLOWUP)),
        ("frequency-transfer.md", duration_transfer.results(r["frequency_transfer"], frequency=True)),
        ("frequency-fixed.md", frequency_fixed.results(r["frequency_fixed"])),
        ("physical-fixed.md", physical_fixed.results(r["physical_fixed"])),
        ("stability.md", stability.results(r["stability"])),
        ("warmup.md", warm_eval.results(r["warmup"])),
        ("warm-transfer.md", warm_transfer.results(r["warm_transfer"])),
        ("feedback.md", tables.message_results(r["messages"], r["response"], r["unseen"])),
        (
            "external.md",
            tables.external_results(r["external"])
            + tables.response_results(r["response"])
            + tables.crossed_results(r["crossed"]),
        ),
        ("volatility.md", tables.volatility_results(r["volatility"])),
        ("consequences.md", tables.consequence_results(r["consequences"])),
        ("breadth.md", breadth.results(r["breadth"])),
        ("assessment.md", assessment.results(r["assessment"])),
        ("shortlist.md", shortlist.results(r["shortlist"])),
        ("wiring.md", tables.wiring_results(x["wiring"])),
    ):
        path = cohort.FOLDER / file
        if check:
            if path.read_text() != content:
                raise ValueError(f"{path} is out of date")
        else:
            path.write_text(content)
    findings.write_json(cohort.DATA / "evidence.json", {"studies": r, "latency": times, "development": x}, check=check)
    findings.write_json(cohort.DATA / "dashboard.json", dashboard(r, x, times, metadata), check=check)
    if not check:
        findings.write_json(cohort.DATA / "manifest.json", identities, check=False)
    print(
        "Validated",
        len(identities),
        "direct sources,",
        len(metadata["pilots"]),
        "pilot files,",
        len(metadata["scale"]),
        "width snapshots and",
        len(metadata["trials"]),
        "development trials.",
    )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Replace the derived summaries and inventory")
    publish(check=not p.parse_args().write)
