"""Prespecified development selection for the public four-device screen."""

import math
from fractions import Fraction
from numbers import Real

from lab.continual.loop import four_stats
from lab.continual.loop.four_device import study_plan

_FIRST = (1241, 1242, 1243, 1244)
_SECOND = (1245, 1246, 1247, 1248)
_FAMILIES = ("arm", "planar")
_LIMIT = Fraction(1, 20)
_LIVES = 96

# Same nominal control, never additional fits. Disabled pretraining gradients
# leave the parent unchanged, and extra teacher iterations cannot affect plain.
_REPEAT = {
    "prior/skip": "hard/label",
    "extra/skip": "hard/label",
    "response/label": "hard/label",
    "search/plain": "twin/plain",
    **{
        f"{repeat}/{lesson}": f"{original}/{lesson}"
        for repeat, original in (("volume", "hard"), ("precision", "twin"), ("delayed", "pair"), ("slim", "flight"))
        for lesson in ("plain", "label")
    },
}


def _plan():
    slots = {}
    for _, key, _, study in study_plan.assignments():
        panel, fit = key.rsplit("-", 1)
        for lesson in study["lessons"]:
            slots.setdefault(f"{panel}/{lesson['name']}", []).append(int(fit))
    return {name: sorted(slots[name]) for name in sorted(slots)}


def _number(record, key):
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Expected finite {key}")
    # Subtract at the supplied decimal precision, including a loss of exactly 0.05.
    return Fraction(str(float(value)))


def _scores(row):
    scores = {family: _number(row, family) - _number(row, family + "_parent") for family in _FAMILIES}
    flights = row.get("flight")
    if not isinstance(flights, list) or not all(isinstance(s, dict) for s in flights):
        raise ValueError("Expected flight_rows output")
    for width in (12, 38):
        pooled = [
            s
            for s in flights
            if s.get("name") == row["lesson"]
            and s.get("mode") == "own"
            and s.get("channels") == width
            and "lag_ms" in s
            and s["lag_ms"] is None
        ]
        if len(pooled) != 1:
            raise ValueError(f"Expected one pooled own flight score at {width} readings")
        s = pooled[0]
        if s.get("lives") != _LIVES or type(s.get("clear")) is not int or not 0 <= s["clear"] <= _LIVES:
            raise ValueError(f"Expected {_LIVES} launches and an integer clear count at {width} readings")
        stable = _number(s, "stable_s")
        # Undo summary's two floating divisions. Equal tick totals must tie
        # even when durations are distributed differently over the fits.
        ticks = stable * (_LIVES * 50)
        if not 0 <= stable <= 19 or abs(round(ticks) - ticks) > 1e-8:
            raise ValueError("Invalid stable_s for 96 flights at 50 Hz")
        scores[f"stable_{width}_s"] = Fraction(round(ticks), _LIVES * 50)
        scores[f"clear_{width}"] = Fraction(s["clear"], _LIVES)
    return scores


def _block(fits, records):
    present = {fit: records[fit] for fit in fits if fit in records}
    n = len(present)
    means = {k: sum(row[k] for row in present.values()) / n for k in next(iter(present.values()), {})}
    return {
        "n": n,
        "missing": [fit for fit in fits if fit not in records],
        "by_fit": {str(fit): {k: float(v) for k, v in row.items()} for fit, row in present.items()},
        "mean": {k: float(v) for k, v in means.items()},
        "positive": {k: sum(row[k] > 0 for row in present.values()) for k in _FAMILIES},
        "min_stable_s": float(min(means["stable_12_s"], means["stable_38_s"])) if n else None,
        "failed_families": [k for k in _FAMILIES if means[k] < -_LIMIT] if n == len(fits) else None,
    }


def selection(rows):
    """Rank complete first blocks. Arm and planar outputs are student minus own parent."""
    plan = _plan()
    records = {name: {} for name in plan}
    for row in rows:
        if not isinstance(row, dict) or not all(type(row.get(k)) is str for k in ("panel", "lesson")):
            raise ValueError("Expected a row with panel and lesson names")
        name, fit = f"{row['panel']}/{row['lesson']}", row.get("fit")
        if type(fit) is not int or fit not in plan.get(name, ()):
            raise ValueError(f"Unscheduled panel, lesson or fit {name} {fit}")
        if fit in records[name]:
            raise ValueError(f"Duplicate row {name} {fit}")
        try:
            records[name][fit] = _scores(row)
        except ValueError as exc:
            raise ValueError(f"{name} {fit} {exc}") from exc

    candidates = {}
    for name, fits in plan.items():
        first = _block(_FIRST, records[name])
        candidates[name] = {
            "first": first,
            "second": _block(_SECOND, records[name]) if _SECOND[0] in fits else None,
            "repeat_of": _REPEAT.get(name),
            "eligible": first["failed_families"] == [],
            "rank": None,
        }

    def order(name):
        block = candidates[name]["first"]
        return -block["min_stable_s"], -block["mean"]["clear_38"], name

    ranking = sorted((name for name, c in candidates.items() if c["eligible"]), key=order)
    for rank, name in enumerate(ranking, 1):
        candidates[name]["rank"] = rank
    winner = ranking[0] if ranking else None
    warnings = [
        "Preliminary development selection on shared starts. Repeated controls add no training fits.",
        "Confirmation requires fresh launches in the original simulator. The locked demonstration stays unchanged.",
    ]
    missing = sum(len(c["first"]["missing"]) for c in candidates.values())
    if missing:
        warnings.append(f"{missing} first-block rows missing. Incomplete recipes cannot qualify.")
    if winner is None:
        warnings.append("No development candidate qualified. Flight results are diagnostic only.")
    else:
        for block in (candidates[winner]["first"], candidates[winner]["second"]):
            if block and block["n"]:
                block["interval"] = {
                    k: four_stats.paired({int(i): v[k] for i, v in block["by_fit"].items()})["interval"]
                    for k in _FAMILIES
                }
        second = candidates[winner]["second"]
        if second is None:
            warnings.append("The fixed winner has no scheduled second block.")
        elif second["missing"]:
            warnings.append("The fixed winner's second block is incomplete. No replication claim.")
        elif second["failed_families"]:
            failed = " and ".join(second["failed_families"])
            warnings.append(f"The fixed winner exceeded the retention limit for {failed} in the second block.")
    unique = [name for name in ranking if not candidates[name]["repeat_of"]]
    if winner:
        warnings.append("The first block's intervals describe a screened choice and omit uncertainty from selection.")
        if candidates[winner]["repeat_of"]:
            warnings.append(f"The winner repeats {candidates[winner]['repeat_of']}. Inspect repeat discrepancies.")
        alternative = unique[0] if unique else "none"
        warnings.append(f"First eligible recipe after excluding named repeats as a sensitivity check — {alternative}.")
    return {
        "candidates": candidates,
        "ranking": ranking,
        "winner": winner,
        "warnings": warnings,
        "without_repeats": unique,
    }


def markdown(rows):
    """Summarize every survivor and check the same winner on later scheduled fits."""
    result = selection(rows)
    candidates, ranking, winner = result["candidates"], result["ranking"], result["winner"]
    complete = sum(not c["first"]["missing"] for c in candidates.values())
    lines = [
        "### Development selection",
        "",
        f"Complete first blocks cover {complete} of {len(candidates)} recipes (fits 1241–1244). {len(ranking)} qualified.",
        "Each mean reward change from the matched parent must be at least −0.05.",
        "Rank by the smaller mean stable time, then 38-reading clear rate, then name.",
        "",
    ]
    if winner:
        lines.extend(
            [
                f"Selected **{winner}** for development.",
                "",
                "| Rank | Recipe | Arm Δ | Planar Δ | Stable 12 (s) | Stable 38 (s) | Minimum (s) | Clear 38 |",
                "|---:|:---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in ranking:
            c = candidates[name]
            b, repeat = c["first"], c["repeat_of"]
            label = f"{name} (repeat of {repeat})" if repeat else name
            m = b["mean"]
            lines.append(
                f"| {c['rank']} | {label} | {m['arm']:+.5f} | {m['planar']:+.5f} | "
                f"{m['stable_12_s']:.5f} | {m['stable_38_s']:.5f} | {b['min_stable_s']:.5f} | {m['clear_38']:.2%} |"
            )
        lines.extend(
            ["", f"#### Fixed winner {winner}", "", "Later fits are descriptive and cannot change the choice.", ""]
        )
        for title, b in (("First", candidates[winner]["first"]), ("Second", candidates[winner]["second"])):
            if not b:
                continue
            if b["missing"]:
                lines.append(f"- {title} block missing fits {', '.join(map(str, b['missing']))}.")
            if not b["n"]:
                continue
            m = b["mean"]
            lines.append(
                f"- {title} block fits {', '.join(b['by_fit'])} had {m['stable_12_s']:.5f} and "
                f"{m['stable_38_s']:.5f} stable seconds at 12 and 38 readings, with {m['clear_38']:.2%} clear at 38."
            )
            for k in _FAMILIES:
                ci = b["interval"][k]
                estimate = f"95% bootstrap [{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "interval unavailable"
                lines.append(f"  - {k.capitalize()} Δ {m[k]:+.5f}, {b['positive'][k]}/{b['n']} positive, {estimate}.")
            if title == "Second" and b["failed_families"] == []:
                lines.append("  - Both mean losses stayed within the retention limit on these four later fits.")
    lines.extend(["", *[f"- {s}" for s in result["warnings"]]])
    return "\n".join(lines) + "\n"
