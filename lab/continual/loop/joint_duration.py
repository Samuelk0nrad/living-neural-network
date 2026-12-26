"""Offline comparison of duration-conditioned and fixed private motor forecasts."""

from pathlib import Path

from . import held_results as held
from . import screen_archive as archive
from . import screen_results as screens

ROOT = held.ROOT
PANELS = {"1-1": "40/40", "8-8": "320/320", "joint": "Joint"}
TICKS = [1, 8]


def _joint_screen(doc, fixed, i, seen):
    """Match the checked 320/320 screen, which also has both five-family pulse tests."""
    manifest, report = doc["manifest"], doc["report"]
    held._match(doc["name"], f"joint-hold-{'abc'[i]}", "joint run")
    held._match(doc["replay"], held.REPLAY, "joint replay")
    design = dict(held._design("1-1", i), held_ticks=TICKS)
    if i:  # B and C record the newer, inactive history control.
        for lesson in design["lessons"]:
            lesson["wrong_history"] = 0.0
    held._match(manifest["study"], design, "joint training")
    other = fixed["manifest"]
    held._match(manifest, dict(other, study=manifest["study"], files=manifest["files"]), "joint lineage")
    act = report["control"]["act"]["raw"]
    screens._shared(seen, "no action starts", act["no_action"])
    for stage in held.STAGES:
        for lesson in held.LESSONS:
            digest = manifest["files"][f"{stage}-{lesson}.npz"]
            if stage == "physics" and lesson != "motion":
                screens._shared(seen, ("joint physics", i), digest)
            if stage == "control":
                screens._shared(seen, ("act", digest), act["by_lesson"][lesson])
            for ticks in TICKS:
                key = f"pulse{ticks}"
                for family in archive.FAMILIES:
                    row = report[stage][key]["by_family"][family][lesson]
                    screens._shared(seen, ("joint pulse", digest, key, family), row)
                    for test in archive.TESTS:
                        score = row[test]
                        label = score["count"], score["nonzero"], score["actual_rms"]
                        screens._shared(seen, ("pulse label", key, family, test), label)


def _joint_diagnostic(data, doc, stage, horizon, fixed, seen):
    """Use the verified fixed test as a template. Joint has no parent row and codes only the long query."""
    weights = {k: doc["manifest"]["files"][f"{stage}-{k}.npz"] for k in held.LESSONS}
    expected = {
        "name": doc["name"],
        "kind": "displacement",
        "stage": stage,
        "options": held.OPTIONS,
        "manifest_sha256": doc["report"]["source"],
        "weights": weights,
    }
    held._match({k: v for k, v in data.items() if k != "results"}, expected, "joint diagnostic identity")
    archive._keys(data["results"], screens.LAYOUTS, "joint layouts")
    for family, (sensors, motors, target) in screens.LAYOUTS.items():
        ref, result = fixed[family], data["results"][family]
        protocol = dict(ref["protocol"], readout=dict.fromkeys(weights, "single"))
        if horizon != 1:
            protocol["query_ticks"] = horizon
        archive._keys(result, ref, "joint results")
        held._match(result["protocol"], protocol, f"{family} joint protocol")
        archive._keys(result["by_lesson"], weights, "joint lessons")
        pairs = held.OPTIONS["batch"] * held.OPTIONS["batches"] * motors
        for lesson, rows in result["by_lesson"].items():
            archive._keys(rows, ("all", "target"), "joint channel sets")
            full = rows["all"]["totals"]
            for key, channels in (("all", sensors), ("target", target)):
                row = rows[key]
                archive._keys(row, ref["by_lesson"][lesson][key], "joint displacement fields")
                archive._keys(row["totals"], (*held.COUNTS, *held.SUMS), "joint totals")
                labels = screens._displacement_score(row, full, pairs, channels)
                screens._shared(seen, ("labels", horizon, family, key), labels)
            part = rows["target"]["totals"]
            if part["zero_pairs"] < full["zero_pairs"] or any(part[k] > full[k] for k in ("nonzero", *held.SUMS)):
                raise ValueError("Invalid joint target subset")
            # A duration input can change predictions from the very same weights.
            screens._shared(seen, ("joint weights", horizon, family, weights[lesson]), rows)


def _read(root):
    root, seen, paths = Path(root), {}, []
    records = {cell: [] for cell in PANELS}
    for i, suffix in enumerate("abc"):
        for cell in PANELS:
            joint = cell == "joint"
            name = f"joint-hold-{suffix}" if joint else f"held-{cell}-{suffix}"
            paths.append(root / "screens" / f"{name}.json.gz")
            doc = archive.load(paths[-1])
            if joint:
                fixed, reference = records["8-8"][i]
                _joint_screen(doc, fixed, i, seen)
            else:
                held._screen(doc, cell, i, seen)
            diagnostics = {}
            for stage in held.STAGES:
                diagnostics[stage] = {}
                for label, (horizon, directory) in held.LABELS.items():
                    path = root / directory / f"{name}-{stage}.json.gz"
                    paths.append(path)
                    measurement = screens._read_displacement(path)
                    try:
                        if joint:
                            _joint_diagnostic(measurement, doc, stage, horizon, reference[stage][label], seen)
                        else:
                            held._diagnostic(measurement, doc, stage, horizon, seen)
                    except (AttributeError, ArithmeticError, KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid {path.name} at {label} ({exc})") from exc
                    diagnostics[stage][label] = measurement["results"]
            records[cell].append((doc, diagnostics))
    return records, paths


def validate(root=ROOT):
    """Return file identities for the nine screens and 36 matched displacement diagnostics."""
    _, paths = _read(root)
    return {f"local-study/{p.relative_to(root).as_posix()}": archive._sha(p.read_bytes()) for p in sorted(paths)}


def summary(root=ROOT):
    """Pool scalar sums within fit, then subtract the fixed reference within each matched fit."""
    records, paths = _read(root)
    panels = {cell: held._panel(rows) for cell, rows in records.items()}
    # In joint mode horizon=refresh_horizon=1 are placeholders, not the training durations.
    panels["joint"].update(physics_ms=[40, 320], refresh_ms=[40, 320])
    count = sum(map(len, records.values()))
    return {
        "screens": count,
        "diagnostics": len(paths) - count,
        "replay": dict(held.REPLAY),
        "options": dict(held.OPTIONS),
        "panels": panels,
        "paired": {cell: held._contrast(panels["joint"], panels[cell]) for cell in held.DIAGONAL},
    }


def results(data):
    """Render from JSON alone, in a fixed order even when keys have been sorted."""
    panels, paired = data["panels"], data["paired"]
    joint = panels["joint"]
    better = [sum(paired[c][k]["act"]["overall"]["mean"] > 0 for k in held.LESSONS) for c in held.DIAGONAL]
    keep = {label: joint["control"][label]["keep"]["overall"]["target"] for label in held.LABELS}

    def forecasts(label):
        for cell, name in PANELS.items():
            for stage in held.STAGES:
                before = stage == "physics"
                for lesson in ("keep", "motion") if before else held.LESSONS:
                    scores = panels[cell][stage][label][lesson]
                    yield [
                        name,
                        lesson + (" before" if before else ""),
                        *(screens._triplet(scores["overall"][key]) for key in ("all", "target")),
                        *(f"{scores[f]['target']['skill']:.3g}" for f in screens.LAYOUTS),
                    ]

    def changes():
        for cell in held.DIAGONAL:
            for lesson in held.LESSONS:
                delta = paired[cell][lesson]["control"]
                yield [
                    PANELS[cell],
                    lesson,
                    *(
                        screens._delta(delta[label]["overall"][k]["skill"])
                        for label in held.LABELS
                        for k in ("all", "target")
                    ),
                ]

    def rewards():
        for cell in held.DIAGONAL:
            for lesson in held.LESSONS:
                act = paired[cell][lesson]["act"]
                yield [
                    PANELS[cell],
                    lesson,
                    " / ".join(f"{d:+.4f}" for d in act["overall"]["blocks"]),
                    *(screens._delta(act[f]) for f in screens.FAMILIES),
                ]

    def levels():
        for lesson in held.LESSONS:
            yield [
                lesson,
                *(f"{panels[c]['act'][lesson]['overall']['mean']:.4f}" for c in PANELS),
                *(f"{joint['act'][lesson][f]['mean']:.4f}" for f in archive.FAMILIES),
            ]

    header = "Training ms|Lesson|All sensors|Targets|Arm skill|Planar skill|Four-rotor skill"
    lines = [
        "# Does asking for both durations improve steering?",
        (
            f"Joint had higher mean steering reward than 40/40 in {better[0]} of four lessons "
            f"and higher than 320/320 in {better[1]} of four. "
            f"For keep, the changes were {screens._delta(paired['1-1']['keep']['act']['overall'])} "
            f"and {screens._delta(paired['8-8']['keep']['act']['overall'])}, respectively."
        ),
        (
            f"These {data['screens']} public development screens and {data['diagnostics']} displacement checks "
            "reuse the same three parent and fit pairs across lessons. "
            "All runs used 640 physics and 1,024 goal updates. Fixed rows give physics / refresh durations in ms. "
            "Joint weights both durations equally for the same history and commands, using private codes 0 and −0.75 "
            "for one and eight 40 ms ticks. Fixed models give one forecast for both labels. All use one readout "
            "pass. Joint changes both the training labels and the input, with extra query work."
        ),
        (
            "Plain, light and keep share physics weights and use goal refresh weights 0, 0.01 and 0.1. "
            "Motion uses 0.1 and omits the reward forecast loss. Before means after physics, before goal practice. "
            "Changes subtract the fixed reference from Joint within fits A, B and C. Parentheses count positive changes."
        ),
        "## Closed-loop reward",
        (
            "The controller acts every 40 ms without private queries. Mean physical reward covers 64 decisions "
            "and 32 matched starts in each of five families, then averages the three fits. "
            f"Zero commands averaged {joint['act']['no_action']['overall']['mean']:.4f}. "
            "The last five columns of the first table show Joint by family. The steering arm has nine sensors "
            "and three motors."
        ),
        screens._table("Lesson|40/40|320/320|Joint|Base|Mechanism|Arm|Planar|Four-rotor", levels()),
        screens._table("Reference|Lesson|Δ A / B / C|Mean Δ|Base|Mechanism|Arm|Planar|Four-rotor", rewards()),
        "## Held-command forecasts",
        (
            "After 16 random commands, the scorer compares +0.7 with −0.7 on each motor separately. "
            "The three layouts are arm 8/4, planar 8/2 and four-rotor 14/4 in sensors/motors, each with "
            "64 histories. Only the scorer knows the target channels. The separate five-family pulse screen "
            "has 32 histories per family and lacks a 320 ms test for 40/40. It contributes no rows here."
        ),
        (
            "Triples give direction / skill / gain. Direction weights signs by absolute effect with half credit "
            "for ties. Skill is 1 − squared error / squared effect, including zero-effect pairs. Gain is predicted "
            "RMS / actual RMS. Pool sums within fit before averaging ratios across fits. The last three columns "
            "give target skill. Compare rows on the same physical label."
        ),
        (
            f"After goals, Joint keep had target skill {keep['40ms']['skill']:.2f} at 40 ms "
            f"and {keep['320ms']['skill']:.4f} at 320 ms. Its corresponding gains were "
            f"{keep['40ms']['gain']:.2f} and {keep['320ms']['gain']:.3f}. "
            "Negative skill means more squared error than predicting no effect."
        ),
        "### 40 ms labels",
        screens._table(header, forecasts("40ms")),
        "### 320 ms labels",
        screens._table(header, forecasts("320ms")),
        "### Paired skill changes after goals",
        screens._table("Reference|Lesson|40 ms all|40 ms target|320 ms all|320 ms target", changes()),
        (
            "These screens cannot isolate the effect of the duration code or establish that forecast skill "
            "caused the reward changes."
        ),
    ]
    return "\n\n".join(lines) + "\n"
