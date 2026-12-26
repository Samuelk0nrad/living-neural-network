"""Exploratory effects of motor forecasting before and during control practice."""

import math
from numbers import Real

from lab.continual.loop.four_device.study_plan import recipes
from lab.continual.loop.four_stats import paired

FITS = range(1241, 1249)
PANELS = ("response", "prior", "extra")
REHEARSAL = (("weak", "label"), ("strong", "label"), ("strong", "weak"), ("strong", "wrong"), ("wrong", "label"))
PRETRAINING = (
    ("motion", "skip"),
    ("motion", "predict"),
    ("motion", "wrong"),
    ("predict", "skip"),
    ("wrong", "predict"),
)
FAMILIES = {"arm": "arm", "planar": "flight"}
FORECASTS = ("direction", "skill")
OUTCOMES = ("arm", "planar", "stable12_s", "stable38_s", "reward12", "reward38")


def _scores(row, study):
    """Use the unpermuted one-packet single-motor test and unsplit own-command flights."""
    name = row["lesson"]
    report = row.get("transfer") or {}
    for key in ("pre", "goals"):
        if report.get("study", {}).get(key, study[key]) != study[key]:
            raise ValueError(f"Unexpected {key} budget for {row['panel']}")
    out = {k: row.get(k) for k in FAMILIES}
    for stage in ("physics", "control") if study["pre"] else ("control",):
        pulse = report.get(stage, {}).get("pulse1", {})
        for body, family in FAMILIES.items():
            single = pulse.get("by_family", {}).get(family, {}).get(name, {}).get("single") or {}
            for metric in FORECASTS:
                out[f"{stage}_{body}_{metric}"] = single.get(metric) if single.get("finite", True) else None

    for view in row.get("flight") or ():
        if view["name"] != name or view["lag_ms"] is not None or view["mode"] != "own":
            continue
        width = view["channels"]
        if width not in (12, 38) or f"reward{width}" in out:
            raise ValueError(f"Unexpected or repeated flight width for {name}")
        out[f"stable{width}_s"] = view["stable_s"]
        out[f"reward{width}"] = view["reward"]
    for key, value in out.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
            raise ValueError(f"Invalid {key} for {name}")
    return out


def _comparisons():
    for panel in PANELS:
        for left, right in REHEARSAL if panel == "response" else PRETRAINING:
            yield f"{panel}/{left}", f"{panel}/{right}"
    for lesson in ("motion", "predict", "wrong", "skip"):
        yield f"extra/{lesson}", f"prior/{lesson}"


def _contrast(left, right, pre):
    stages = ("physics", "control") if pre else ("control",)
    keys = [f"{s}_{b}_{m}" for s in stages for b in FAMILIES for m in FORECASTS]
    result = {}
    for key in [*keys, *OUTCOMES]:
        values = {
            fit: left[fit][key] - right[fit][key]
            for fit in left.keys() & right.keys()
            if left[fit].get(key) is not None and right[fit].get(key) is not None
        }
        score = paired(values) if values else {"n": 0, "positive": 0, "mean": None, "interval": None, "by_fit": {}}
        score["missing"] = sorted(set(FITS) - values.keys())
        result[key] = score
    return result


def physics(rows):
    """Pair only within a parent fit. A missing outcome never erases a different measurement."""
    studies = recipes()
    scores = {f"{p}/{l['name']}": {} for p in PANELS for l in studies[p][1]["lessons"]}
    for row in rows:
        panel = row["panel"]
        if panel not in PANELS:
            continue
        slot, fit = f"{panel}/{row['lesson']}", row["fit"]
        if slot not in scores or type(fit) is not int or fit not in FITS or fit in scores[slot]:
            raise ValueError(f"Unexpected or repeated student {slot} for fit {fit}")
        scores[slot][fit] = _scores(row, studies[panel][1])

    return {
        "budgets": {p: {k: studies[p][1][k] for k in ("pre", "goals")} for p in PANELS},
        "missing": {slot: sorted(set(FITS) - data.keys()) for slot, data in scores.items()},
        "contrasts": {
            f"{a} - {b}": _contrast(scores[a], scores[b], not a.startswith("response/")) for a, b in _comparisons()
        },
    }


def _cell(value):
    if not value["n"]:
        return "—"
    unit = "" if value["n"] == len(FITS) else f" ({value['n']})"
    return f"{value['mean']:+.4f}{unit}"


def markdown(rows):
    """Compact mean differences. physics(rows) retains interval, gains and individual fits."""
    data = physics(rows)
    lines = [
        "## Motor forecasts and control",
        "",
        (
            "These exploratory comparisons share a planar parent within each fit and 3,072 control updates. "
            "Response rehearses during control at weight 0.01 (weak), 0.10 (strong) or zero (label). "
            "Prior and extra add 1,024 and 2,048 physics updates respectively. Motion adds the true signed "
            "effect to ordinary prediction (predict). Skip runs the same simulations with zero physics gradient. "
            "Wrong assigns signed effects to other lives while retaining ordinary prediction. "
            "A gain over wrong alone could reflect harm from mismatched targets."
        ),
        "",
        (
            "Each entry is the mean of left minus right across eight matched training fits unless a smaller "
            "count appears in parentheses. A dash means no complete pairs. Repeated controls add no fits."
        ),
        "",
    ]
    for stage, title in (("physics", "After pretraining"), ("control", "After control practice")):
        lines += [
            f"### {title}",
            "",
            "| Comparison | Arm direction | Arm skill | Planar direction | Planar skill |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, scores in data["contrasts"].items():
            if f"{stage}_arm_direction" in scores:
                cells = [_cell(scores[f"{stage}_{b}_{m}"]) for b in FAMILIES for m in FORECASTS]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        (
            "Direction is effect-weighted sign agreement on a 0–1 scale with half credit for ties. "
            "Skill is one minus squared error divided by squared true effect. The tests compare opposite "
            "commands to one motor over 40 ms on fresh histories in familiar families. "
            "The 3D drone has no corresponding motor forecast score here."
        ),
        "",
        "### Closed-loop outcomes after control practice",
        "",
        "| Comparison | Arm reward | Planar reward | Stable 12 (s) | Stable 38 (s) | Reward 12 | Reward 38 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, scores in data["contrasts"].items():
        lines.append(f"| {label} | " + " | ".join(_cell(scores[k]) for k in OUTCOMES) + " |")
    missing = [f"{k} ({', '.join(map(str, v))})" for k, v in data["missing"].items() if v]
    if missing:
        lines += ["", "Missing student rows include " + ", ".join(missing) + "."]
    return "\n".join(lines) + "\n"
