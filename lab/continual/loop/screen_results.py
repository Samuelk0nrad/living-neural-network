"""Fit-level summaries of the first local development screens at e6250eb.

Only read the named measurements. The original weights, training code and
training cache are unnecessary, even for the separate target-displacement test.
"""

import gzip
import json
import math
import zlib
from pathlib import Path
from statistics import fmean

from . import screen_archive as archive

ROOT = Path(__file__).resolve().parents[3] / "research" / "round-12" / "local-study"
EFFECT = ("cold", "single", "matched", "effect", "relative", "shuffled", "together", "sensory")
RETAIN = ("single", "relative", "keep_single", "keep_weak", "keep", "keep_strong", "keep_motion", "keep_shuffled")
MAGNITUDE = ("matched", "relative", "motion", "direct", "eight", "eight_shuffled", "strong", "strong_shuffled")
PRECISION = ("relative", "keep_motion", "small", "finer", "finer_shuffled", "read", "read_finer", "weak_motion")
QUICK = ("relative", "keep_motion", "finer", "weak_motion")

# A fixed inventory, including the one-fit pilots. Never discover runs by glob.
SCRATCH = ("effect", "effect-renew", "retain")
PATTERNS = ("effect-balanced", "effect-hold", "effect-smooth")
HORIZONS = ("magnitude-1", "magnitude-2", "magnitude-4")
DEPTH = ("depth-base", "depth-wide")
PILOTS = (*PATTERNS, *HORIZONS, *DEPTH)
RATES = ("full", "low", "warm")
PREFIXES = (64, 1024)
RAMPS = tuple(f"ramp-{rate}-{steps}" for steps in PREFIXES for rate in RATES)
TRANSFER = ("transfer", "precision", *RAMPS)
PANELS = (*SCRATCH, *PILOTS, *TRANSFER)
RUNS = {p: tuple(f"{p}-{s}" for s in ("a" if p in PILOTS else "abc")) for p in PANELS}
PARENTS = (
    "bbdd36f1251dc5a0625d8154f89e9fc5ec9b25d9bf1285e37dc15158d3dc4425",
    "0918c06a9155592f004ccd6f8c9f11618869f2444f320e8e32918775678f15f2",
    "d8f4fc43ca6e030decb7631609a42b32103bcdb4cd8b62b846f8c989cbacbf6f",
)
TRAINING = [
    {"family": family, "sensors": s, "motors": m} for family, s, m in (("base", 6, 2), ("flight", 8, 2), ("arm", 8, 4))
]
# Sensors, motors and target channels. The arm is different from the steering panel.
LAYOUTS = {"arm": (8, 4, 2), "flight": (8, 2, 2), "thrust": (14, 4, 3)}
FAMILIES = ("overall", *archive.FAMILIES)
RATIOS = ("direction", "skill", "gain")


def _require(ok, label):
    if not ok:
        raise ValueError(f"Unmatched local study {label}")


def _shared(seen, key, value):
    _require(seen.setdefault(key, value) == value, key)


def _design(panel):
    """Freeze the archived training budgets without importing the evolving trainer."""
    settings = {
        "width": 64,
        "pre": 512,
        "goals": 1024,
        "batch": 16,
        "steps": 20,
        "horizon": 1,
        "shapes": TRAINING,
        "goal_shapes": [],
        "pattern": "white",
        "goal_rate": 0.003,
        "schedule": 0,
        "ramp": 0,
        "event": "none",
        "factored": False,
        "stride": 4,
        "tape_extra": 3,
        "pre_rate": 0.003,
        "bound": 4,
        "clip": 0.5,
    }
    if panel in SCRATCH + PATTERNS:
        if panel.startswith("effect-"):
            settings["pattern"] = panel.removeprefix("effect-")
        return 2260000, RETAIN if panel == "retain" else EFFECT, settings
    if panel in HORIZONS:
        settings.update(pre=2048, goals=512, batch=24, horizon=int(panel[-1]))
        return 2260200, MAGNITUDE, settings
    if panel in DEPTH:
        settings.update(pre=4096, steps=24, batch=32, horizon=2, goal_shapes=TRAINING)
        if panel == "depth-base":
            settings["shapes"] = TRAINING[:1]
        return 2260300, MAGNITUDE, settings
    settings.update(width=128, pre=0, steps=24, goal_rate=0.0014)
    if panel in RAMPS:
        _, rate, steps = panel.split("-")
        settings.update(schedule=1024, goals=int(steps), ramp=64 if rate == "warm" else 0)
        if rate == "low":
            settings["goal_rate"] = 0.00014
        return 2260100, QUICK, settings
    return 2260100, {"transfer": RETAIN, "precision": PRECISION}[panel], settings


def _screen(doc, panel, i, seen):
    """Check the pairing across files in addition to archive.load's within-file checks."""
    manifest, report = doc["manifest"], doc["report"]
    cfg = manifest["study"]
    name = RUNS[panel][i]
    seed, lessons, expected = _design(panel)
    parent = {"seed": 1240 + i, "step": 8192, "sha256": PARENTS[i]} if panel in TRANSFER else None
    _require(doc["name"] == name and cfg["seed"] == seed + i, f"run or training seed for {name}")
    _require(manifest["parent"] == parent, f"physics parent for {name}")
    batch = 48 if panel in SCRATCH + PATTERNS else 32
    replay = {"seed": 2320000, "batch": batch, "steps": 2 * batch, "history": 16, "device": "cpu", "raw": True}
    _require(doc["replay"] == replay, f"evaluation for {name}")
    settings = {"event": "none", "ramp": 0, "schedule": 0, "factored": False}
    settings.update({k: v for k, v in cfg.items() if k not in ("seed", "lessons")})
    _require(settings == expected, f"training settings for {name}")
    _require(tuple(x["name"] for x in cfg["lessons"]) == lessons, f"lessons for {name}")
    for x in cfg["lessons"]:
        _shared(seen, ("lesson", x["name"]), {"compress": 0, "read_only": False} | x)
    if panel in ("transfer", "precision"):
        # With no physics phase, single and relative both train on reward alone.
        control = report["control"]
        for lesson in ("relative", "keep_motion", "single"):
            if lesson not in lessons:
                continue
            common = "relative" if lesson == "single" else lesson
            _shared(
                seen,
                ("shared endpoint", i, common),
                (
                    manifest["files"][f"control-{lesson}.npz"],
                    control["act"]["raw"]["by_lesson"][lesson],
                    control["pulse1"]["by_lesson"][lesson],
                ),
            )
    _shared(seen, ("no action", batch), report["control"]["act"]["raw"]["no_action"])
    # Within a file, load already checked every lesson, history control and stage.
    for h in {1, cfg["horizon"]}:
        for family, rows in report["control"][f"pulse{h}"]["by_family"].items():
            for test in archive.TESTS:
                row = rows["relative"][test]
                _shared(seen, ("pulse", batch, h, family, test), (row["count"], row["nonzero"], row["actual_rms"]))
    return lessons


def _displacement_score(row, full, pairs, channels):
    """Reconstruct ratios from one fit's pooled sums, including zero-effect pairs."""
    totals = row["totals"]
    n = pairs * channels
    nonzero, zero = totals["nonzero"], totals["zero_pairs"]
    _require(all(type(totals[k]) is int for k in ("pairs", "zero_pairs", "count", "nonzero")), "integer counts")
    _require(totals["pairs"] == pairs and totals["count"] == n, "displacement denominators")
    _require(0 <= zero < pairs and pairs - zero <= nonzero <= (pairs - zero) * channels, "zero effects")
    _require(row["nonzero"] == nonzero, "nonzero count")
    weight, credit, y, p, error = (totals[k] for k in ("weight", "correct", "actual_sq", "predicted_sq", "error_sq"))
    _require(all(archive._number(v) and v >= 0 for v in (weight, credit, y, p, error)), "displacement totals")
    _require(y > 0 and 0 < weight and credit <= weight, "effect energy or weight")
    archive._score({k: row[k] for k in ("count", "finite", "nonzero", "actual_rms", "predicted_rms", *RATIOS)}, n)
    expected = {
        "direction": credit / weight,
        "skill": 1 - error / y,
        "gain": math.sqrt(p / y),
        "actual_rms": math.sqrt(y / n),
        "predicted_rms": math.sqrt(p / n),
        "power": y / n,
        "predicted_power": p / n,
        "zero_fraction": (n - nonzero) / n,
        "zero_pair_fraction": zero / pairs,
        "fraction_energy": y / full["actual_sq"],
        "fraction_weight": weight / full["weight"],
    }
    for k, value in expected.items():
        archive._close(row[k], value, f"displacement {k}")
    return nonzero, zero, weight, y


def _displacement(data, doc, panel, lessons, seen):
    name, manifest = doc["name"], doc["manifest"]
    options = {"seed": 2321000, "batch": 16, "batches": 3 if panel in RAMPS else 6}
    _require(data["kind"] == "displacement" and data["stage"] == "control" and data["name"] == name, "diagnostic run")
    _require(data["manifest_sha256"] == doc["report"]["source"], f"manifest for {name}")
    weights = {k: manifest["files"][f"control-{k}.npz"] for k in lessons}
    weights["parent"] = manifest["parent"]["sha256"]
    _require(data["weights"] == weights, f"weights for {name}")
    _require(data["options"] == options and data["results"].keys() == LAYOUTS.keys(), "displacement options or shapes")
    for j, (family, (sensors, motors, target)) in enumerate(LAYOUTS.items()):
        test = data["results"][family]
        protocol = dict(
            options,
            seed=options["seed"] + 100 * j,
            fit=manifest["study"]["seed"],
            shape={"family": family, "sensors": sensors, "motors": motors},
            history=16,
            tape_steps=112,
            step_ms=40,
            horizon=1,
            amplitude=0.7,
            pattern="white",
            device="cpu",
            dtype="torch.float32",
            readout=dict.fromkeys(weights, "single"),
        )
        _require(test["protocol"] == protocol and test["by_lesson"].keys() == weights.keys(), f"{family} protocol")
        pairs = options["batch"] * options["batches"] * motors
        for lesson, rows in test["by_lesson"].items():
            _require(rows.keys() == {"all", "target"}, f"{family} channels")
            full = rows["all"]["totals"]
            for key, channels in (("all", sensors), ("target", target)):
                measured = _displacement_score(rows[key], full, pairs, channels)
                _shared(seen, ("displacement", options["batches"], family, key), measured)
            _shared(seen, ("same weights", options["batches"], family, weights[lesson]), rows)


def _read_displacement(path):
    try:
        return json.loads(gzip.decompress(path.read_bytes()), object_pairs_hook=archive._pairs)
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"Invalid displacement archive {path.name}") from exc


def _paired(values, reference):
    changes = [x - y for x, y in zip(values, reference, strict=True)]
    return {
        "mean": fmean(changes),
        "blocks": changes,
        "positive": sum(v > 0 for v in changes),
        "negative": sum(v < 0 for v in changes),
    }


def _forecast(rows):
    """Keep the original within-fit pooling. Each fit contributes one ratio."""
    first = rows[0]
    blocks = {k: [r[k] for r in rows] for k in RATIOS}
    out = {k: first[k] for k in ("count", "nonzero", "actual_rms")}
    if "totals" in first:
        out.update({k: first["totals"][k] for k in ("pairs", "zero_pairs", "weight", "actual_sq")})
        out.update({k: first[k] for k in ("fraction_energy", "fraction_weight")})
    return dict(out, blocks=blocks, **{k: fmean(v) for k, v in blocks.items()})


def _pulse(records, lesson, family):
    rows = [r["by_lesson"][lesson] if family == "overall" else r["by_family"][family][lesson] for r in records]
    scores = {k: _forecast([r[k] for r in rows]) for k in archive.TESTS}
    scores["permuted"] = {k: _forecast([r["permuted"][k] for r in rows]) for k in archive.TESTS}
    return scores


def _control(records, lessons, batch):
    result = {k: {} for k in ("no_action", *lessons)}
    for j, family in enumerate(FAMILIES):
        part = slice(None) if not j else slice((j - 1) * batch, j * batch)
        zero = [r["raw"]["no_action"]["mean"][part] for r in records]
        same = records[0]["no_action"]
        baseline = same["overall"] if not j else same["by_family"][family]
        result["no_action"][family] = {k: baseline[k] for k in ("starts", *archive.REWARDS)}
        for lesson in lessons:
            rows = [r["by_lesson"][lesson] if not j else r["by_family"][family][lesson] for r in records]
            starts = [r["raw"]["by_lesson"][lesson]["mean"][part] for r in records]
            losses = [sum(a < b for a, b in zip(x, y, strict=True)) for x, y in zip(starts, zero, strict=True)]
            result[lesson][family] = {
                **{k: fmean(r[k] for r in rows) for k in archive.METRICS},
                "blocks": [r["mean"] for r in rows],
                "starts": baseline["starts"],
                "below_no_action": sum(losses),
                "below_no_action_by_fit": losses,
                "visits": len(rows) * baseline["starts"],
                "vs_no_action": _paired([r["mean"] for r in rows], [baseline["mean"]] * len(rows)),
            }
        for lesson in lessons:
            row = result[lesson][family]
            row["vs_relative"] = _paired(row["blocks"], result["relative"][family]["blocks"])
    return result


def _targets(diagnostics, lessons):
    scores = {}
    for lesson in ("parent", *lessons):
        scores[lesson] = {}
        for family in LAYOUTS:
            rows = [d["results"][family]["by_lesson"][lesson] for d in diagnostics]
            scores[lesson][family] = {k: _forecast([r[k] for r in rows]) for k in ("all", "target")}
            if lesson != "parent":
                target = scores[lesson][family]["target"]
                parent = scores["parent"][family]["target"]
                target["vs_parent"] = {k: _paired(target["blocks"][k], parent["blocks"][k]) for k in RATIOS}
    return {
        "options": diagnostics[0]["options"],
        "shapes": {k: r["protocol"]["shape"] for k, r in diagnostics[0]["results"].items()},
        "physics": scores.pop("parent"),
        "control": scores,
    }


def _panel(root, panel, seen):
    docs, diagnostics = [], []
    for i, name in enumerate(RUNS[panel]):
        doc = archive.load(root / "screens" / f"{name}.json.gz")
        lessons = _screen(doc, panel, i, seen)
        docs.append(doc)
        if panel in TRANSFER:
            data = _read_displacement(root / "displacement" / f"{name}-control.json.gz")
            try:
                _displacement(data, doc, panel, lessons, seen)
            except (KeyError, TypeError, AttributeError, ArithmeticError) as exc:
                raise ValueError(f"Malformed displacement evidence for {name}") from exc
            diagnostics.append(data)
    reports = [doc["report"] for doc in docs]
    study = reports[0]["study"]
    out = {
        "runs": list(RUNS[panel]),
        "fits": [r["study"]["seed"] for r in reports],
        "parents": [d["manifest"]["parent"] for d in docs if d["manifest"]["parent"]],
        "study": {k: v for k, v in study.items() if k != "seed"},
        "replay": docs[0]["replay"],
        "act": _control([r["control"]["act"] for r in reports], lessons, docs[0]["replay"]["batch"]),
    }
    for stage in ("physics", "control"):
        if stage in reports[0]:
            out[stage] = {}
            for h in sorted({1, study["horizon"]}):
                key = f"pulse{h}"
                records = [r[stage][key] for r in reports]
                out[stage][key] = {k: {f: _pulse(records, k, f) for f in FAMILIES} for k in lessons}
    if diagnostics:
        out["displacement"] = _targets(diagnostics, lessons)
    return out


def _contrast(panel, reference):
    """Compare the same lesson on matched seeds only, including fit A for pattern pilots."""
    n = len(panel["fits"])
    _require(panel["fits"] == reference["fits"][:n] and panel["parents"] == reference["parents"][:n], "paired fits")
    _require(panel["replay"] == reference["replay"], "paired evaluation")
    if "displacement" in panel:
        a, b = panel["displacement"], reference["displacement"]
        _require(a["options"] == b["options"] and a["physics"] == b["physics"], "paired displacement")
    out = {}
    for lesson in panel["control"]["pulse1"]:
        a, b = panel["act"][lesson], reference["act"][lesson]
        out[lesson] = {"reward": {f: _paired(a[f]["blocks"], b[f]["blocks"][:n]) for f in FAMILIES}}
        for stage in ("physics", "control"):
            if stage in panel:
                x, y = [p[stage]["pulse1"][lesson]["overall"]["single"]["blocks"] for p in (panel, reference)]
                out[lesson][stage] = {k: _paired(x[k], y[k][:n]) for k in RATIOS}
        if "displacement" in panel:
            x, y = panel["displacement"], reference["displacement"]
            out[lesson]["target"] = {}
            for family in LAYOUTS:
                u, v = [d["control"][lesson][family]["target"]["blocks"] for d in (x, y)]
                out[lesson]["target"][family] = {k: _paired(u[k], v[k]) for k in RATIOS}
    return out


def _precision_pairs(panel):
    """Keep the controls for training the readout, shuffling and changing the loss scale separate."""
    pairs = (("keep_motion", "read"), ("finer", "read_finer"), ("finer", "finer_shuffled"), ("finer", "keep_motion"))
    out = {}
    for a, b in pairs:
        x, y = [panel["control"]["pulse1"][k]["overall"]["single"]["blocks"] for k in (a, b)]
        out[f"{a} vs {b}"] = {
            "reward": _paired(panel["act"][a]["overall"]["blocks"], panel["act"][b]["overall"]["blocks"]),
            "single": {k: _paired(x[k], y[k]) for k in RATIOS},
        }
    return out


def summary(root=ROOT):
    """Return JSON-compatible panel means, ordered fit scores and paired differences."""
    seen = {}
    panels = {p: _panel(Path(root), p, seen) for p in PANELS}
    pairs = [
        *((p, "effect") for p in ("effect-renew", *PATTERNS)),
        *((p, "magnitude-1") for p in ("magnitude-2", "magnitude-4")),
        ("depth-wide", "depth-base"),
        *((f"ramp-warm-{n}", f"ramp-{r}-{n}") for n in PREFIXES for r in ("full", "low")),
    ]
    return {
        "screens": sum(len(p["runs"]) for p in panels.values()),
        "diagnostics": sum(len(panels[p]["runs"]) for p in TRANSFER),
        "panels": panels,
        "comparisons": {f"{a} vs {b}": _contrast(panels[a], panels[b]) for a, b in pairs},
        "precision_pairs": _precision_pairs(panels["precision"]),
    }


def _table(header, rows):
    # Keep the report independent of tables.py's training and evaluation imports.
    lines = [header, "|".join(["---"] * len(header.split("|")))]
    for row in rows:
        _require(len(row) == len(header.split("|")), "table width")
        lines.append("|".join(map(str, row)))
    return "\n".join(f"| {line.replace('|', ' | ')} |" for line in lines)


def _delta(change):
    return f"{change['mean']:+.4f} ({change['positive']}/{len(change['blocks'])})"


def _triplet(row):
    return f"{row['direction']:.3f} / {row['skill']:.3g} / {row['gain']:.3g}"


def _practice(panels, groups):
    def rows():
        for panel, names in groups:
            p = panels[panel]
            for name in names:
                forecast = p["control"]["pulse1"][name]["overall"]
                act = p["act"][name]
                score = act["overall"]
                yield [
                    name,
                    f"{forecast['change']['skill']:.3f}",
                    _triplet(forecast["single"]),
                    f"{score['mean']:.4f}",
                    _delta(score["vs_relative"]) if name != "relative" else "—",
                    f"{score['below_no_action']}/{score['visits']}",
                    *(f"{act[f]['vs_no_action']['mean']:+.4f}" for f in ("flight", "thrust")),
                ]

    return _table("Lesson|Sensor skill|Motor D / S / G|Reward|Δ vs relative|Losses|Δ planar|Δ four-rotor", rows())


def _pilots(panels):
    def span(values):
        return f"{min(values):.3f} to {max(values):.3f}"

    def rows():
        for k in PILOTS:
            p = panels[k]
            names = p["control"]["pulse1"]
            scores = [p["act"][name]["overall"] for name in names]
            yield [
                k,
                p["fits"][0],
                f"{p['study']['pre']} / {p['study']['goals']}",
                *(
                    span([r["overall"]["single"]["direction"] for r in p[t]["pulse1"].values()])
                    for t in ("physics", "control")
                ),
                span([r["mean"] for r in scores]),
                f"{sum(r['vs_no_action']['mean'] < 0 for r in scores)}/{len(scores)}",
            ]

    return _table("Screen|Seed|Updates|D after physics|D after goals|Reward|Below no action", rows())


def _schedule(data):
    def rows():
        for n in PREFIXES:
            rates = [data["panels"][f"ramp-{r}-{n}"] for r in RATES]
            for lesson in QUICK:
                yield [
                    n,
                    lesson,
                    " / ".join(f"{p['act'][lesson]['overall']['mean']:.4f}" for p in rates),
                    *(
                        _delta(data["comparisons"][f"ramp-warm-{n} vs ramp-{r}-{n}"][lesson]["reward"]["overall"])
                        for r in ("full", "low")
                    ),
                    *(
                        " / ".join(
                            f"{p['displacement']['control'][lesson][f]['target']['direction']:.3f}" for p in rates
                        )
                        for f in LAYOUTS
                    ),
                ]

    return _table("Steps|Lesson|Reward|Ramp − full|Ramp − low|Arm D|Planar D|Four-rotor D", rows())


def results(data):
    """Render the descriptive report without reading any files or selecting a model."""
    panels = data["panels"]
    effect, renew, retain = (panels[k] for k in SCRATCH)
    precision = panels["precision"]
    target = precision["displacement"]
    ramp = panels["ramp-full-64"]["displacement"]
    pilot_zero = effect["act"]["no_action"]["overall"]["mean"]
    zero = precision["act"]["no_action"]
    # Show each verified endpoint only once, including the reward-only aliases.
    groups = (("transfer", RETAIN[1:]), ("precision", [k for k in PRECISION if k not in RETAIN]))
    positive = sum(row["overall"]["single"]["skill"] > 0 for row in precision["control"]["pulse1"].values())
    target_positive = sum(r[f]["target"]["skill"] > 0 for r in target["control"].values() for f in LAYOUTS)
    paired = data["precision_pairs"]
    strong = retain["act"]["keep_strong"]["overall"]

    def direction(p, lesson):
        return " → ".join(
            f"{p[t]['pulse1'][lesson]['overall']['single']['direction']:.3f}" for t in ("physics", "control")
        )

    def displacement():
        yield ["Physics parent", *(_triplet(target["physics"][f]["target"]) for f in LAYOUTS)]
        for panel, names in groups:
            for k in names:
                measured = panels[panel]["displacement"]["control"][k]
                yield [k, *(_triplet(measured[f]["target"]) for f in LAYOUTS)]

    lines = [
        "# Which motor forecasts survive goal practice?",
        "[Physics screens](physics-sprint-design.md) · [Precision and schedules](precision-design.md)",
        (
            f"**Small target movements remained hard to predict.** After goal practice, {positive}/8 precision "
            "lessons beat a zero-effect forecast across sensors in the single-motor test. On the separate "
            f"target test, {target_positive}/{len(PRECISION) * len(LAYOUTS)} lesson and shape combinations did so. "
            "Each score averages the same three fits."
        ),
        (
            f"The {data['screens']} development screens and {data['diagnostics']} displacement checks reuse starts "
            "and parents. Fits carry equal weight. Parentheses count paired reward gains. "
            "These screens cannot confirm transfer or select a controller."
        ),
        (
            "After 16 random commands, compare ±0.7 on one motor over 40 ms. Direction (D) weights signs by "
            "absolute effect, giving ties half credit. Skill (S) = 1 − squared error / squared target. "
            "Gain (G) = predicted RMS / actual RMS. Sensor skill scores the next reading change."
        ),
        (
            "Forecast seed 2320000 and steering seed 2320001 cover base 7/3, mechanism 5/2, arm 9/3, planar "
            "flight 8/2 and four-rotor flight 14/4 (sensors/motors). Reward averages starts and 40 ms decisions. "
            "Losses count visits below the matched zero-command reward. Flight deltas subtract that baseline, "
            "which can still produce lift."
        ),
        "## Three fits from scratch",
        (
            "Seeds 2260000–2260002 used width 64, 512 physics updates and 1,024 goal updates on base 6/2, "
            "flight 8/2 and arm 8/4. Updates used 16 lives × 20 decisions. Tests used 48 starts per body × 96 "
            f"decisions. No action scored {pilot_zero:.4f}. Arrows run from physics to goals. "
            "Renew redrew balanced commands each period."
        ),
        _table(
            "Lesson|White D|Reward|Renew D|Reward|Renew − white",
            (
                [
                    k,
                    direction(effect, k),
                    f"{effect['act'][k]['overall']['mean']:.4f}",
                    direction(renew, k),
                    f"{renew['act'][k]['overall']['mean']:.4f}",
                    _delta(data["comparisons"]["effect-renew vs effect"][k]["reward"]["overall"]),
                ]
                for k in EFFECT
            ),
        ),
        (
            "Adding a strong forecast loss during goals (keep_strong) reduced reward by "
            f"{-strong['vs_relative']['mean']:.4f} against reward alone (relative) and lost to no action in "
            f"{strong['vs_no_action']['negative']}/3 fits. All three panels lost to no action on average "
            "for every lesson on both flight simulations."
        ),
        _practice(panels, (("retain", RETAIN),)),
        "## One fit per pilot",
        (
            "Ranges cover eight lessons. Updates give physics / goals. Compare only matching seeds. The pattern "
            "pilots reuse the scratch test. Magnitude varies the training horizon. Depth varies physics coverage "
            "at two steps. Both use a 40 ms test with 32 starts per body × 64 decisions. No action scored "
            f"{zero['overall']['mean']:.4f} there."
        ),
        _pilots(panels),
        "## Three transferred physics parents",
        (
            "Transfer, precision and the rate study share width-128 parents 1240–1242 after 8,192 physics updates "
            "and goal seeds 2260100–2260102. Transfer and precision used 1,024 updates of 16 lives × 24 decisions, "
            "starting at 0.0014. Transfer ends at keep_shuffled. Precision shares relative and keep_motion, shown "
            "once. Here single and relative have identical weights."
        ),
        (
            f"With 32 starts per body and 64 decisions, no action scored {zero['overall']['mean']:.4f} overall, "
            f"{zero['flight']['mean']:.4f} on the planar rig and {zero['thrust']['mean']:.4f} on four rotors. "
            "The planar rig has two drives and a tilt limit. Four rotors use a 3D box with rest and relaunch. "
            "These rewards alone cannot distinguish survival from tracking."
        ),
        _practice(panels, groups),
        (
            "Joint forecast training improved reward against training the forecast readout alone by "
            f"{_delta(paired['keep_motion vs read']['reward'])} without compression and "
            f"{_delta(paired['finer vs read_finer']['reward'])} with finer. Against shuffled targets, finer gained "
            f"{_delta(paired['finer vs finer_shuffled']['reward'])}. Against keep_motion the change was "
            f"{_delta(paired['finer vs keep_motion']['reward'])}."
        ),
        "### Target displacement after physics and after goals",
        (
            "Only the scorer knows the target wires. Six batches of 16 histories per shape start at seeds "
            "2321000, 2321100 and 2321200 in column order. The arm here is 8/4. Target wires carry "
            + ", ".join(f"{target['physics'][f]['target']['fraction_energy']:.3%}" for f in LAYOUTS)
            + " of effect energy. Both commands produced identical target readings for "
            + ", ".join(
                f"{target['physics'][f]['target']['zero_pairs']}/{target['physics'][f]['target']['pairs']}"
                for f in LAYOUTS
            )
            + " pairs. These count toward squared error and have zero direction weight. Compression changes loss scale. "
            "Readout training shares gradient clipping."
        ),
        _table("Endpoint|Arm D / S / G|Planar D / S / G|Four-rotor D / S / G", displacement()),
        "## Does the ramp preserve direction?",
        (
            "Triples give full / low / ramp. Full starts at 0.0014, low at one tenth. Ramp raises the multiplier "
            "from 0.1 to 1 over 64 steps of the same 1,024-step cosine. Each prefix uses its own controls and "
            "the first three displacement batches. Matched parent directions in column order were "
            + ", ".join(f"{ramp['physics'][f]['target']['direction']:.3f}" for f in LAYOUTS)
            + "."
        ),
        _schedule(data),
        (
            "At 64 steps the ramp beat full on arm direction for all four lessons. Every schedule lost to no "
            "action on mean reward. At 1,024 steps the ramp beat full on reward twice and lost twice. Low "
            "retained better arm direction than the ramp on all four while earning less reward. "
            "Neither flight measure showed a consistent ramp advantage."
        ),
    ]
    return "\n\n".join(lines) + "\n"
