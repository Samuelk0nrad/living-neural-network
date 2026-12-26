"""Prespecified four-device contrasts on validated public score summaries."""

from math import isclose, isfinite
from numbers import Real
from statistics import fmean

from lab.continual.loop import four_stats

FITS = tuple(range(1241, 1249))
BLOCKS = {"initial": FITS[:4], "next": FITS[4:], "pooled": FITS}
VIEWS = [(width, lag) for width in (12, 38) for lag in (None, 0, 40)]
SCORES = ("stable_s", "sustained", "clear", "clear5", "streak_s", "reward")
FAMILIES = ("control_mean", "arm", "planar")
PLAIN, LAUNCH, PAIR, FAST = ("launch/plain", "launch/rattle", "pair/rattle", "fast/rattle")
CONTRASTS = (
    ("launch", LAUNCH, PLAIN, "12/all/stable_s"),
    ("pair", PAIR, LAUNCH, "38/all/stable_s"),
    ("fast", FAST, PAIR, "control_mean"),
    ("parent", FAST, "parent", "control_mean"),
)


def _number(row, key):
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Missing or invalid {key}")
    return float(value)


def _control(row, suffix=""):
    arm, planar = (_number(row, family + suffix) for family in FAMILIES[1:])
    return {"arm": arm, "planar": planar, "control_mean": (arm + planar) / 2}


def _flight(rows, name, sizes):
    """Select the specified lesson by name even when every student shares the input."""
    if not isinstance(rows, list) or not all(isinstance(s, dict) for s in rows):
        raise ValueError(f"Expected flight_rows for {name}")
    views = {}
    for score in rows:
        if score.get("name") != name:
            continue
        width, lag = score.get("channels"), score.get("lag_ms", -1)
        view = width, lag
        if (
            score.get("mode") != "own"
            or type(width) is not int
            or (lag is not None and type(lag) is not int)
            or view not in VIEWS
            or view in views
        ):
            raise ValueError(f"Unexpected or duplicate flight view for {name} {view}")
        lives = score.get("lives")
        if type(lives) is not int or lives <= 0 or sizes.setdefault(lag, lives) != lives:
            raise ValueError(f"Unmatched launch counts for {name} {view}")
        for key in SCORES:
            _number(score, key)
        views[view] = score
    if views.keys() != set(VIEWS) or sizes[None] != sizes[0] + sizes[40]:
        raise ValueError(f"Missing width or delay for {name}, or incompatible stratum sizes")
    out = {}
    for width, lag in VIEWS:
        score = views[width, lag]
        label = "all" if lag is None else f"{lag}ms"
        for key in SCORES:
            value = score[key]
            if lag is None:
                count = key in ("clear", "clear5", "sustained")
                total = sum(views[width, ms][key] * (1 if count else sizes[ms]) for ms in (0, 40))
                if not isclose(value if count else value * sizes[None], total, abs_tol=1e-10):
                    raise ValueError(f"Strata disagree with total for {name} {width} {key}")
            out[f"{width}/{label}/{key}"] = value
    return out


def _index(rows):
    index, sizes, seen = {}, {None: 96}, set()
    for row in rows:
        fit, panel, lesson = (row.get(k) for k in ("fit", "panel", "lesson"))
        if type(fit) is not int or not all(isinstance(s, str) and s and "/" not in s for s in (panel, lesson)):
            raise ValueError("Missing or invalid fit, panel or lesson")
        key = f"{panel}/{lesson}"
        if (key, fit) in seen:
            raise ValueError(f"Duplicate row for {key} {fit}")
        seen.add((key, fit))
        if key not in (PLAIN, LAUNCH, PAIR, FAST):
            continue
        if fit not in FITS:
            raise ValueError(f"Unexpected fit for {key} {fit}")
        index[key, fit] = _control(row) | _flight(row.get("flight"), lesson, sizes)
        parent = _control(row, "_parent")
        ref = index.setdefault(("parent", fit), parent)
        if any(ref[k] != parent[k] for k in FAMILIES):
            raise ValueError(f"Different parent control for fit {fit}")
        if "flight_parent" in row:
            flight = _flight(row["flight_parent"], "parent", sizes)
            if any(k in ref and ref[k] != v for k, v in flight.items()):
                raise ValueError(f"Different parent flight for fit {fit}")
            ref.update(flight)
    return index, sizes


def primary(rows):
    """Compare each pair independently, preserving all available matched parent fits.

    Student and optional parent flight lists come directly from four_stats.flight_rows.
    Upstream validation must establish identical worlds, wiring and score provenance.
    """
    index, sizes = _index(rows)
    missing = {key: [fit for fit in FITS if (key, fit) not in index] for key in (PLAIN, LAUNCH, PAIR, FAST)}
    missing["parent flight"] = [f for f in FITS if (FAST, f) in index and len(index["parent", f]) == len(FAMILIES)]
    launches = {"all": sizes[None], "0ms": sizes[0], "40ms": sizes[40]} if index else {}
    report = {"missing": missing, "launches": launches}
    # Reuse repeated difference vectors within this call only. Never pool across outcomes.
    cache = {}
    for name, new, base, endpoint in CONTRASTS:
        metrics = {}
        for fit in FITS:
            if (new, fit) not in index or (base, fit) not in index:
                continue
            a, b = index[new, fit], index[base, fit]
            for key, value in a.items():
                if key in b and (new == FAST or key not in FAMILIES):
                    metrics.setdefault(key, {})[fit] = (value, b[key])
        results = {}
        for key, values in metrics.items():
            blocks = {}
            for block, ids in BLOCKS.items():
                fits = {f: values[f][0] - values[f][1] for f in ids if f in values}
                if not fits:
                    blocks[block] = None
                    continue
                tag = tuple(fits.items())
                if tag not in cache:
                    cache[tag] = four_stats.paired(fits)
                blocks[block] = {
                    **cache[tag],
                    "new": fmean(values[f][0] for f in fits),
                    "base": fmean(values[f][1] for f in fits),
                }
            results[key] = blocks
        report[name] = {"new": new, "base": base, "endpoint": endpoint, "metrics": results}
    return report


def _summary(s):
    if s is None:
        return "—"
    bounds = s["interval"]
    ci = "[—]" if bounds is None else f"[{bounds[0]:+.4g}, {bounds[1]:+.4g}]"
    return f"{s['mean']:+.4g} {ci} {s['positive']}/{s['n']}"


def markdown(rows):
    """Render the three questions first, then all paired ancillary contrasts."""
    report = primary(rows)
    lines = [
        "## Four-device matched comparisons",
        "",
        (
            "Each change is the first recipe minus the second. Cells give mean change, 95% percentile interval "
            "and positive fits / paired fits. The first four fits are preliminary. Look for agreement across "
            "both complete blocks. The pooled column reuses those same fits."
        ),
        "",
        (
            "Intervals resample matched training fits 100,000 times conditional on these public worlds. "
            "One fit gives no interval. Widths, delays and flight outcomes share fits. These comparisons "
            "cannot establish transfer to unseen families or separate the effects of noise and taper."
        ),
        "",
        "Missing inputs by fit (job status and exceptions require the run log)",
        "",
    ]
    lines.extend(f"- {k} — {', '.join(map(str, ids))}" for k, ids in report["missing"].items() if ids)
    if not any(report["missing"].values()):
        lines.append("- All inputs present.")
    lines.extend(
        [
            "",
            "### Primary outcomes and parent check",
            "",
            "| Difference | Outcome | Initial 1241–44 | Next 1245–48 | Pooled | Pooled differences by fit |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, new, base, endpoint in CONTRASTS:
        data = report[name]["metrics"].get(endpoint)
        if not data:
            lines.append(f"| {new} − {base} | {endpoint} | — | — | — | No pairs |")
            continue
        diffs = ", ".join(f"{fit} {delta:+.4g}" for fit, delta in data["pooled"]["by_fit"].items())
        changes = " | ".join(_summary(data[b]) for b in BLOCKS)
        lines.append(f"| {new} − {base} | {endpoint} | {changes} | {diffs} |")
    if not report["launches"]:
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "",
            (
                "Control mean gives arm and planar rewards equal weight. A gain over pair can coexist with "
                "a loss relative to the unchanged parent. Flight rows identify sensor width and delay. "
                "Stable and longest streak are first-flight seconds after second one. Sustained counts strict "
                "19 s holds. Clear and clear5 count flights without contact through 20 s and 5 s. Reward includes relaunches."
            ),
            "",
            "Launches per fit and width — " + ", ".join(f"{k} {v}" for k, v in report["launches"].items()) + ".",
        ]
    )
    for name, new, base, _ in CONTRASTS:
        metrics = report[name]["metrics"]
        if not metrics:
            continue
        lines.extend(["", f"### {new} − {base}", ""])
        for group, family in (("Control", True), ("Flight", False)):
            selected = {k: v for k, v in metrics.items() if (k in FAMILIES) == family}
            if not selected:
                continue
            fits = next(iter(selected.values()))["pooled"]["by_fit"]
            lines.extend(
                [
                    f"{group} fits — {', '.join(fits)}",
                    "",
                    "| Outcome | Pooled means, first / second | Initial | Next | Pooled |",
                    "|---|---|---|---|---|",
                ]
            )
            for key, data in selected.items():
                p = data["pooled"]
                changes = " | ".join(_summary(data[b]) for b in BLOCKS)
                lines.append(f"| {key} | {p['new']:.4g} / {p['base']:.4g} | {changes} |")
            lines.append("")
    return "\n".join(lines).strip() + "\n"
