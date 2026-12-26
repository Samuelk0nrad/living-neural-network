"""Fixed private forecast horizons in eight public local screens. No model or replay."""

import math
from pathlib import Path
from statistics import fmean

from . import screen_archive as archive
from . import screen_results as screens

ROOT = screens.ROOT
LESSONS = ("plain", "light", "keep", "motion")
STAGES = ("physics", "control")
FITS = (2400111, 2401111, 2402111)
DIAGONAL = ("1-1", "8-8")
CELLS = ("1-1", "1-8", "8-1", "8-8")
LABELS = {"40ms": (1, "displacement"), "320ms": (8, "displacement-320ms")}
BODIES = ("overall", *screens.LAYOUTS)
OPTIONS = {"batch": 16, "batches": 4, "seed": 2406100}
REPLAY = {"batch": 32, "steps": 64, "history": 16, "seed": 2320000, "device": "cpu", "raw": True}
TRAINING = [
    {"family": family, "sensors": s, "motors": m}
    for family, s, m in (
        ("base", 4, 2),
        ("arm", 8, 2),
        ("mechanism", 6, 2),
        ("thrust", 12, 4),
        ("hidden", 5, 1),
        ("mechanism", 4, 2),
        ("arm", 8, 3),
        ("flight", 8, 2),
    )
]
COUNTS = ("pairs", "zero_pairs", "count", "nonzero")
SUMS = ("weight", "correct", "actual_sq", "predicted_sq", "error_sq")


def _match(value, expected, label):
    # JSON comparison also distinguishes true from 1, and 1.0 from 1.
    if archive._original(value) != archive._original(expected):
        raise ValueError(f"Unmatched held study {label}")


def _design(cell, i):
    pre, refresh = map(int, cell.split("-"))
    lessons = [
        {
            "name": k,
            "scale": 1.0,
            "twin": 0.5,
            "effect": 1,
            "relative": 1,
            "feedback": int(k != "motion"),
            "couple": False,
            "exchange": False,
            "power": 0.0,
            "smooth": 0.0,
            "late": 0.0,
            "refresh": weight,
            "compress": 0.0,
            "read_only": False,
            "packet": 0.0,
        }
        for k, weight in zip(LESSONS, (0, 0.01, 0.1, 0.1), strict=True)
    ]
    return {
        "seed": FITS[i],
        "width": 128,
        "pre": 640,
        "goals": 1024,
        "batch": 16,
        "steps": 24,
        "stride": 4,
        "shapes": TRAINING,
        "goal_shapes": [],
        "horizon": pre,
        "refresh_horizon": refresh,
        "held_ticks": [],
        "tape_extra": 7,
        "pattern": "white",
        "pre_rate": 0.0007,
        "goal_rate": 0.0014,
        "ramp": 64,
        "schedule": 0,
        "bound": 4,
        "clip": 0.5,
        "event": "none",
        "factored": False,
        "lessons": lessons,
    }


def _screen(doc, cell, i, seen):
    """Check links across screens after archive.load has verified the raw starts and rollups."""
    manifest, report = doc["manifest"], doc["report"]
    name = f"held-{cell}-{'abc'[i]}"
    _match(doc["name"], name, "run name")
    _match(doc["replay"], REPLAY, f"replay for {name}")
    _match(manifest["parent"], {"seed": 1240 + i, "step": 8192, "sha256": screens.PARENTS[i]}, f"parent for {name}")
    # Some of these runs predate the optional list of duration inputs.
    cfg = {"held_ticks": []} | manifest["study"]
    _match(cfg, _design(cell, i), f"training for {name}")
    act = report["control"]["act"]["raw"]
    screens._shared(seen, "no action starts", act["no_action"])
    for stage in STAGES:
        for lesson in LESSONS:
            digest = manifest["files"][f"{stage}-{lesson}.npz"]
            # Future refresh cannot change physics. Three lessons share physics weights.
            if stage == "physics" or lesson == "plain":
                group = "motion" if lesson == "motion" else "plain"
                screens._shared(seen, ("endpoint", i, cfg["horizon"], stage, group), digest)
            if stage == "control":
                screens._shared(seen, ("act", digest), act["by_lesson"][lesson])
            for key, pulse in report[stage].items():
                if key == "act":
                    continue
                for family in archive.FAMILIES:
                    row = pulse["by_family"][family][lesson]
                    screens._shared(seen, ("pulse", digest, key, family), row)
                    for test in archive.TESTS:
                        score = row[test]
                        label = score["count"], score["nonzero"], score["actual_rms"]
                        screens._shared(seen, ("pulse label", key, family, test), label)
                        screens._shared(seen, ("prediction", digest, family, test), score["predicted_rms"])


def _diagnostic(data, doc, stage, horizon, seen):
    """Bind the physical labels and the unconditioned forecasts to the right endpoint."""
    manifest = doc["manifest"]
    weights = {k: manifest["files"][f"{stage}-{k}.npz"] for k in LESSONS}
    weights["parent"] = manifest["parent"]["sha256"]
    expected = {
        "name": doc["name"],
        "kind": "displacement",
        "stage": stage,
        "options": OPTIONS,
        "manifest_sha256": doc["report"]["source"],
        "weights": weights,
    }
    _match({k: v for k, v in data.items() if k != "results"}, expected, "diagnostic identity")
    archive._keys(data["results"], screens.LAYOUTS, "displacement layouts")
    for j, (family, (sensors, motors, target)) in enumerate(screens.LAYOUTS.items()):
        results = data["results"][family]
        protocol = dict(
            OPTIONS,
            seed=OPTIONS["seed"] + 100 * j,
            fit=manifest["study"]["seed"],
            shape={"family": family, "sensors": sensors, "motors": motors},
            history=16,
            tape_steps=112,
            step_ms=40,
            horizon=horizon,
            amplitude=0.7,
            pattern="white",
            device="cpu",
            dtype="torch.float32",
            readout=dict.fromkeys(weights, "single"),
        )
        archive._keys(results, ("protocol", "by_lesson"), "displacement results")
        _match(results["protocol"], protocol, f"{family} protocol")
        archive._keys(results["by_lesson"], weights, "displacement lessons")
        pairs = OPTIONS["batch"] * OPTIONS["batches"] * motors
        for lesson, rows in results["by_lesson"].items():
            digest = weights[lesson]
            archive._keys(rows, ("all", "target"), "channel sets")
            full = rows["all"]["totals"]
            for key, channels in (("all", sensors), ("target", target)):
                row = rows[key]
                totals = row["totals"]
                archive._keys(totals, (*COUNTS, *SUMS), "displacement totals")
                archive._keys(
                    row,
                    (
                        "count",
                        "nonzero",
                        "finite",
                        "actual_rms",
                        "predicted_rms",
                        *screens.RATIOS,
                        "power",
                        "predicted_power",
                        "fraction_energy",
                        "fraction_weight",
                        "zero_fraction",
                        "zero_pair_fraction",
                        "totals",
                    ),
                    "displacement fields",
                )
                labels = screens._displacement_score(row, full, pairs, channels)
                screens._shared(seen, ("labels", horizon, family, key), labels)
                screens._shared(seen, ("fixed prediction", digest, family, key), totals["predicted_sq"])
            part = rows["target"]["totals"]
            if part["zero_pairs"] < full["zero_pairs"] or any(part[k] > full[k] for k in ("nonzero", *SUMS)):
                raise ValueError("Invalid target subset")
            screens._shared(seen, ("same weights", horizon, family, digest), rows)


def _read(root):
    root, seen, records, paths = Path(root), {}, {}, []
    for cell in CELLS:
        records[cell] = []
        for i, suffix in enumerate("abc" if cell in DIAGONAL else "a"):
            name = f"held-{cell}-{suffix}"
            path = root / "screens" / f"{name}.json.gz"
            paths.append(path)
            doc = archive.load(path)
            _screen(doc, cell, i, seen)
            diagnostics = {}
            for stage in STAGES:
                diagnostics[stage] = {}
                for label, (horizon, directory) in LABELS.items():
                    path = root / directory / f"{name}-{stage}.json.gz"
                    paths.append(path)
                    measurement = screens._read_displacement(path)
                    try:
                        _diagnostic(measurement, doc, stage, horizon, seen)
                    except (AttributeError, ArithmeticError, KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid {path.name} at {label} ({exc})") from exc
                    diagnostics[stage][label] = measurement["results"]
            records[cell].append((doc, diagnostics))
    return records, paths


def validate(root=ROOT):
    """Return report identities for exactly the eight screens and 32 displacement archives."""
    _, paths = _read(root)
    return {
        f"local-study/{path.relative_to(root).as_posix()}": archive._sha(path.read_bytes()) for path in sorted(paths)
    }


def _pool(rows, key):
    """Pool scalar effects over the three layouts within one fit, then form ratios."""
    totals = [rows[f][key]["totals"] for f in screens.LAYOUTS]
    t = {k: sum(row[k] for row in totals) for k in COUNTS}
    t.update({k: math.fsum(row[k] for row in totals) for k in SUMS})
    energy = math.fsum(rows[f]["all"]["totals"]["actual_sq"] for f in screens.LAYOUTS)
    weight = math.fsum(rows[f]["all"]["totals"]["weight"] for f in screens.LAYOUTS)
    return {
        "totals": t,
        "count": t["count"],
        "nonzero": t["nonzero"],
        "actual_rms": math.sqrt(t["actual_sq"] / t["count"]),
        "direction": t["correct"] / t["weight"],
        "skill": 1 - t["error_sq"] / t["actual_sq"],
        "gain": math.sqrt(t["predicted_sq"] / t["actual_sq"]),
        "fraction_weight": t["weight"] / weight,
        "fraction_energy": t["actual_sq"] / energy,
    }


def _displacement(records, stage, label, lesson):
    rows = []
    for _, diagnostics in records:
        test = diagnostics[stage][label]
        row = {f: test[f]["by_lesson"][lesson] for f in screens.LAYOUTS}
        row["overall"] = {key: _pool(row, key) for key in ("all", "target")}
        rows.append(row)
    result = {}
    for family in BODIES:
        result[family] = {}
        for key in ("all", "target"):
            score = screens._forecast([r[family][key] for r in rows])
            pool = rows[0]["overall"][key]["totals"]
            score["direction_share"] = score["weight"] / pool["weight"]
            score["energy_share"] = score["actual_sq"] / pool["actual_sq"]
            result[family][key] = score
    return result


def _act(reports):
    """Mean physical reward over 64 self-chosen commands, paired with the same zero-command starts."""
    acts = [r["control"]["act"] for r in reports]
    result = {k: {} for k in ("no_action", *LESSONS)}
    batch = REPLAY["batch"]
    for j, family in enumerate(screens.FAMILIES):
        part = slice((j - 1) * batch, j * batch) if j else slice(None)
        zero = acts[0]["raw"]["no_action"]["mean"][part]
        baseline = fmean(zero)
        result["no_action"][family] = {"mean": baseline, "starts": len(zero)}
        for lesson in LESSONS:
            starts = [a["raw"]["by_lesson"][lesson]["mean"][part] for a in acts]
            blocks = [fmean(s) for s in starts]
            result[lesson][family] = {
                "mean": fmean(blocks),
                "blocks": blocks,
                "starts": len(zero),
                "vs_no_action": screens._paired(blocks, [baseline] * len(blocks)),
                "below_no_action_by_fit": [sum(x < y for x, y in zip(s, zero, strict=True)) for s in starts],
            }
    return result


def _panel(records):
    docs = [doc for doc, _ in records]
    reports = [doc["report"] for doc in docs]
    cfg = reports[0]["study"]
    panel = {
        "runs": [d["name"] for d in docs],
        "parents": [d["manifest"]["parent"] for d in docs],
        "fits": [r["study"]["seed"] for r in reports],
        "physics_ms": 40 * cfg["horizon"],
        "refresh_ms": 40 * cfg["refresh_horizon"],
        "act": _act(reports),
        "pulse": {},
    }
    for stage in STAGES:
        panel[stage] = {}
        panel["pulse"][stage] = {}
        for label, (h, _) in LABELS.items():
            panel[stage][label] = {k: _displacement(records, stage, label, k) for k in LESSONS}
            # The five-family 1-1 screens did not include pulse8. Never borrow another endpoint.
            key = f"pulse{h}"
            if key in reports[0][stage]:
                panel["pulse"][stage][label] = {
                    k: screens._forecast([r[stage][key]["by_lesson"][k]["single"] for r in reports]) for k in LESSONS
                }
    return panel


def _changes(a, b):
    changes = {}
    for family in BODIES:
        changes[family] = {}
        for key in ("all", "target"):
            x, y = a[family][key]["blocks"], b[family][key]["blocks"]
            changes[family][key] = {m: screens._paired(x[m], y[m]) for m in screens.RATIOS}
    return changes


def _contrast(long, short):
    """Subtract within each fit at one common scoring horizon, then average the three changes."""
    _match(long["fits"], short["fits"], "paired fits")
    _match(long["parents"], short["parents"], "paired parents")
    comparisons = {}
    for lesson in LESSONS:
        left, right = long["act"][lesson], short["act"][lesson]
        change = {"act": {f: screens._paired(left[f]["blocks"], right[f]["blocks"]) for f in screens.FAMILIES}}
        for stage in STAGES:
            change[stage] = {
                label: _changes(long[stage][label][lesson], short[stage][label][lesson]) for label in LABELS
            }
        comparisons[lesson] = change
    return comparisons


def summary(root=ROOT):
    """Return only JSON values. Keep the four A cells separate from the two three-fit panels."""
    records, paths = _read(root)
    panels = {cell: _panel(records[cell]) for cell in DIAGONAL}
    retention = {
        cell: {label: _changes(p["control"][label]["keep"], p["physics"][label]["keep"]) for label in LABELS}
        for cell, p in panels.items()
    }
    factorial = {cell: _panel(records[cell][:1]) for cell in CELLS}
    effects = {}
    for a, b in (("8-1", "1-1"), ("8-8", "1-8"), ("1-8", "1-1"), ("8-8", "8-1")):
        x, y = factorial[a]["act"], factorial[b]["act"]
        effects[f"{a} vs {b}"] = {k: {f: x[k][f]["mean"] - y[k][f]["mean"] for f in screens.FAMILIES} for k in LESSONS}
    count = sum(map(len, records.values()))
    return {
        "screens": count,
        "diagnostics": len(paths) - count,
        "replay": dict(REPLAY),
        "options": dict(OPTIONS),
        "parent": {label: _displacement(records["1-1"], "physics", label, "parent") for label in LABELS},
        "diagonal": panels,
        "paired": _contrast(panels["8-8"], panels["1-1"]),
        "keep_after_goals": retention,
        "factorial": factorial,
        "simple_effects": effects,
    }


def _cell(panel):
    return f"{panel['physics_ms']}/{panel['refresh_ms']}"


def _returns(panels, cells):
    def row(label, lesson, act):
        return [label, lesson, *(f"{act[f]['mean']:.4f}" for f in screens.FAMILIES)]

    def rows():
        yield row("—", "Zero command", panels["1-1"]["act"]["no_action"])
        for cell in cells:
            panel = panels[cell]
            for k in LESSONS:
                yield row(_cell(panel), k, panel["act"][k])

    return screens._table("Training ms|Lesson|Overall|Base|Mechanism|Arm|Planar|Four-rotor", rows())


def _forecasts(data, label, *, single=False):
    def row(cell, lesson, scores):
        return [
            cell,
            lesson,
            screens._triplet(scores["overall"]["all"]),
            *(screens._triplet(scores[f]["target"]) for f in BODIES),
        ]

    def rows():
        if not single:
            yield row("—", "Parent", data["parent"][label])
        for cell in CELLS if single else DIAGONAL:
            panel = data["factorial" if single else "diagonal"][cell]
            if not single:
                for k in ("keep", "motion"):
                    yield row(_cell(panel), f"{k} before", panel["physics"][label][k])
            for k in LESSONS:
                yield row(_cell(panel), k, panel["control"][label][k])

    return screens._table("Training ms|Lesson|All sensors|Targets|Arm target|Planar target|Four-rotor target", rows())


def _weights(data):
    for label in LABELS:
        for f, name in (("arm", "Arm"), ("flight", "Planar"), ("thrust", "Four-rotor")):
            scores = data["parent"][label][f]
            target = scores["target"]
            yield [
                label,
                name,
                f"{target['zero_pairs']}/{target['pairs']}",
                f"{target['fraction_weight']:.2%}",
                f"{target['fraction_energy']:.3%}",
                f"{scores['all']['direction_share']:.1%}",
                f"{target['direction_share']:.1%}",
                f"{target['energy_share']:.1%}",
            ]


def _paired_forecasts(data):
    for label in LABELS:
        for k in LESSONS:
            scores = data["paired"][k]["control"][label]["overall"]
            yield [
                label,
                k,
                *(screens._delta(scores[key][metric]) for key in ("all", "target") for metric in screens.RATIOS),
            ]


def results(data):
    """Render from JSON alone. Explicit ordering keeps a sorted round trip identical."""
    panels, paired = data["diagonal"], data["paired"]
    changes = [paired[k]["act"]["overall"] for k in LESSONS]
    deltas = [r["mean"] for r in changes]
    examples = panels["8-8"]["control"]
    long = examples["320ms"]["keep"]
    short = examples["40ms"]["keep"]["overall"]["target"]
    retention = data["keep_after_goals"]
    fixed = data["simple_effects"]

    def paired_returns():
        for k in LESSONS:
            act = paired[k]["act"]
            yield [
                k,
                " / ".join(f"{d:+.4f}" for d in act["overall"]["blocks"]),
                *(screens._delta(act[f]) for f in screens.FAMILIES),
            ]

    def pulse():
        for k in LESSONS:
            yield [
                k,
                *(
                    screens._triplet(panels[c]["pulse"]["control"][label][k])
                    for c, label in (("1-1", "40ms"), ("8-8", "40ms"), ("8-8", "320ms"))
                ),
            ]

    def controls():
        comparisons = ("8-1 vs 1-1", "8-8 vs 1-8", "1-8 vs 1-1", "8-8 vs 8-1")
        for k in LESSONS:
            yield [k, *(f"{fixed[pair][k]['overall']:+.5f}" for pair in comparisons)]

    lines = [
        "# Does a longer private motor forecast improve steering?",
        (
            "**Mean reward rose for all four lessons in each of three paired fits.** Switching from 40/40 "
            f"to 320/320 ms raised the five-family mean by {min(deltas):+.4f} to {max(deltas):+.4f} across "
            "lessons. Most of the gain came from base, mechanism and arm. Both flight families had mixed "
            "results across fits. The same three fits recur across lessons. "
            f"Plain gained {paired['plain']['act']['overall']['mean']:+.4f} even with no refresh loss during goals."
        ),
        (
            f"These {data['screens']} development screens and {data['diagnostics']} displacement checks compare "
            "fixed private forecasts. Training ms lists the physics horizon first and the goal refresh horizon second. "
            "The model receives no duration input. The scorer holds a command for one or eight ticks. "
            "The controller still chooses a new command every 40 ms."
        ),
        (
            "Fits A, B and C pair seeds 2400111, 2401111 and 2402111 with parents 1240, 1241 and 1242 "
            "after 8,192 updates. Each width-128 fit used 640 more physics updates and 1,024 goal updates "
            "of 16 lives × 24 steps. Plain uses reward alone during goals. Light and keep add forecast "
            "loss with weights 0.01 and 0.1. Motion uses 0.1 and omits the reward forecast loss in both phases."
        ),
        "## Self-chosen actions over 64 steps",
        (
            "Each return is the mean physical reward over 64 decisions and 32 starts per family, then over fits. "
            "The five families have equal weight. The zero-command reference shares the starts and external "
            "draws at seed 2320001. Steering uses arm 9/3, planar flight 8/2 and four-rotor flight 14/4 "
            "(sensors/motors), alongside base 7/3 and mechanism 5/2."
        ),
        _returns(panels, DIAGONAL),
        (
            "Subtract 40/40 from 320/320 within each fit. Parentheses give the number of positive changes "
            "out of three. The first column of changes shows each fit separately."
        ),
        screens._table("Lesson|Overall A / B / C|Mean|Base|Mechanism|Arm|Planar|Four-rotor", paired_returns()),
        "## One prediction scored against two common labels",
        (
            "After 16 random commands, the scorer compares +0.7 and −0.7 on one motor at a time. "
            "For each endpoint the same forecast is scored against 40 ms and 320 ms effects. The "
            "displacement test uses four batches of 16 histories for arm 8/4, planar 8/2 and four-rotor "
            "14/4, starting at seeds 2406100, 2406200 and 2406300. Only the scorer knows the target channels."
        ),
        (
            "Triples give direction / skill / gain (D / S / G). D weights signs by absolute observed effect "
            "with half credit for ties. S = 1 − squared error / squared effect, so zero means matching a "
            "zero-effect forecast. G = predicted RMS / actual RMS. Each fit pools scalar sums before "
            "computing ratios. Fits then carry equal weight."
        ),
        (
            "**Pooled direction changes its family weights with the label.** The arm supplies "
            f"{data['parent']['40ms']['arm']['target']['direction_share']:.1%} of target direction weight "
            f"at 40 ms and {data['parent']['320ms']['arm']['target']['direction_share']:.1%} at 320 ms. "
            "Compare training rows on the same label. Zero-effect pairs count toward squared error and "
            "contribute no direction weight. Within-body shares measure the target portion of all sensors. "
            "Pool shares measure each body's contribution across bodies."
        ),
        screens._table(
            "Label|Body|Zero target pairs|Within D|Within energy|All D pool|Target D pool|Target energy pool",
            _weights(data),
        ),
        (
            "Before means after physics and before goals. Plain and light share keep’s physics weights. "
            "Rows without a stage show the endpoint after goals, except for the initial parent. All sensors "
            "and Targets pool the three displacement bodies separately."
        ),
        "### Common 40 ms labels",
        _forecasts(data, "40ms"),
        "### Common 320 ms labels",
        _forecasts(data, "320ms"),
        (
            "On the same 320 ms labels, keep’s pooled target direction changed during goal practice by "
            f"{retention['1-1']['320ms']['overall']['target']['direction']['mean']:+.3f} for 40/40 training "
            f"and {retention['8-8']['320ms']['overall']['target']['direction']['mean']:+.3f} for 320/320. "
            "Both changes subtract the physics score from the score after goals."
        ),
        (
            f"After 320/320 training, keep’s pooled target D was {short['direction']:.3f} at 40 ms, "
            f"yet its gain was {short['gain']:.1f} and skill was {short['skill']:.1f}. At 320 ms its "
            f"target skill was {long['arm']['target']['skill']:.3f} on the arm, "
            f"{long['flight']['target']['skill']:.3f} on planar flight and "
            f"{long['thrust']['target']['skill']:.3f} on four rotors. Correct signs can coexist with large "
            "magnitude errors. The steering comparison alone cannot establish that forecasting caused the gains."
        ),
        "### Paired changes after goals",
        (
            "Each row subtracts 40/40 from 320/320 on the indicated label. Parentheses count positive changes. "
            "A larger gain can mean greater overshoot."
        ),
        screens._table("Label|Lesson|All ΔD|All ΔS|All ΔG|Target ΔD|Target ΔS|Target ΔG", _paired_forecasts(data)),
        "### Separate five-family pulse test",
        (
            "The original single-motor screen uses the five steering layouts, 32 histories each and seed 2320000. "
            "It pools all sensors. The 40/40 screen has no 320 ms pulse measurement. Both labels above "
            "come from the separate three-body displacement test."
        ),
        screens._table("Lesson|40/40 on 40 ms|320/320 on 40 ms|320/320 on 320 ms", pulse()),
        "## Single-fit 2 × 2 controls",
        (
            "Only fit A has both crossed conditions. These tables reuse its diagonal runs. Changing one label "
            "at a time separates physics from refresh for this fit. Plain has no refresh loss and gives "
            "identical weights and returns across refresh settings at each physics horizon."
        ),
        _returns(data["factorial"], CELLS),
        (
            "Overall return changes when one label moves from 40 to 320 ms. Column headings specify the "
            "other label, held fixed."
        ),
        screens._table(
            "Lesson|Physics at refresh 40|Physics at refresh 320|Refresh at physics 40|Refresh at physics 320",
            controls(),
        ),
        (
            "With keep, increasing the refresh horizon changed fit A’s return by "
            f"{fixed['1-8 vs 1-1']['keep']['overall']:+.5f} with 40 ms physics labels and "
            f"{fixed['8-8 vs 8-1']['keep']['overall']:+.5f} with 320 ms physics labels. "
            "The other two fits cannot separate those effects."
        ),
        "### Fit A after goals on 40 ms labels",
        _forecasts(data, "40ms", single=True),
        "### Fit A after goals on 320 ms labels",
        _forecasts(data, "320ms", single=True),
    ]
    return "\n\n".join(lines) + "\n"
