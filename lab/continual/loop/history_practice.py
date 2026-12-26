"""One public wrong-history pilot. Score the frozen visits without models, replay or training imports."""

import gzip
import zlib
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from lab.continual.loop import screen_archive as archive
from lab.continual.loop.screen_results import ROOT

SCREEN = "screens/stale-mix-a.json.gz"
VISITS = "visits/visits-stale-26.json.gz"
HASHES = {
    SCREEN: "21eafc1218e3a33f2af5102561b9ce090e1be31318cb5891c4da46ae58854032",
    VISITS: "21b3127a55f9253a0698eaef3e8d0090e39886534bd42866245317cf64008d78",
}
PARENT = "long_run-1241"
LESSONS = {"plain": "ordinary", "gentle": "gentle", "stale": "stale", "mixed": "mixed"}
CASES = (PARENT, *LESSONS, "zero")
PAIRS = (("stale", "plain"), ("mixed", "gentle"))
BODIES = ("polar", "tray", "raw_drone", "arm", "tracker", "rover", "arm2", "arm4")
SWITCH = ("arm", "tracker", "rover")
CHANGES = ("reverse_all", "reverse_one")
DELAYS = (0, 40)
SEEDS = range(5200000, 5200024)
PLAN = {
    "schema": 1,
    "batch": 8,
    "seconds": 20,
    "command_ms": 40,
    "tick_ms": 20,
    "cut_commands": 250,
    "stride": 3,
    "seeds": list(SEEDS),
    "bodies": BODIES,
    "switch": SWITCH,
    "changes": CHANGES,
    "delays_ms": DELAYS,
}
REWARDS = ("reward", "pre", "post", "post_early", "last_1s")
FIELDS = {
    "body",
    "seed",
    "mode",
    "ports",
    "delay_ms",
    "power",
    "distance_m",
    "last_mean_m",
    "last_max_m",
    "within_10cm",
    "held_10cm",
    *REWARDS,
}
EVENTS = {"contacts", "clear", "contact_ticks", "first_s", "risk_ticks", "survived_ticks"}
DELTAS = {k + "_delta" for k in REWARDS[2:]}


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid history practice {label}")


def _flight(row):
    ticks = row["contact_ticks"]
    _check(isinstance(ticks, list) and all(type(t) is int and 1 <= t <= 1000 for t in ticks), "contact ticks")
    _check(all(b - a > 50 for a, b in pairwise(ticks)), "recovery")
    risk = 1000 - sum(min(50, 1000 - t) for t in ticks)
    expected = {
        "contacts": len(ticks),
        "clear": not ticks,
        "contact_ticks": ticks,
        "first_s": ticks[0] / 50 if ticks else 20.0,
        "risk_ticks": risk,
        "survived_ticks": risk - len(ticks),
    }
    _check(archive._original({k: row[k] for k in EVENTS}) == archive._original(expected), "flight events")
    return bool(ticks and ticks[-1] > 900)  # Crash or 50-tick recovery overlaps the final second.


def _row(r, zero, ports):
    flight = r["body"] == "raw_drone"
    fields = FIELDS | (EVENTS if flight else set()) | (DELTAS if r["mode"] != "steady" else set())
    _check(r.keys() == (fields if zero else fields | {"forecast", "post_forecast"}), "row fields")
    if r["mode"] == "reverse_one":
        _check(isinstance(r["ports"], list) and len(r["ports"]) == 1, "single port")
        p = r["ports"][0]
        _check(type(p) is int and p in (0, 1) and ports.setdefault(r["seed"], p) == p, "paired port")
    else:
        _check(r["ports"] == [], "ports")
    _check(all(archive._number(r[k]) and abs(r[k]) <= 1 for k in REWARDS), "reward")
    archive._close(r["reward"], (r["pre"] + r["post"]) / 2, "half rewards")
    for k in ("within_10cm", "power"):
        _check(archive._number(r[k]) and 0 <= r[k] <= 1, k)
    _check((r["power"] == 0) == zero, "zero commands")
    _check(archive._number(r["distance_m"]) and r["distance_m"] >= 0, "distance")
    mean, peak = r["last_mean_m"], r["last_max_m"]
    if flight and _flight(r):
        _check(mean is peak is None, "missing flight distances")
    else:
        _check(archive._number(mean) and archive._number(peak) and 0 <= mean <= peak + 1e-12, "last distance")
    _check(r["held_10cm"] is (peak is not None and peak <= 0.1), "hold")
    if not zero:
        for key in ("forecast", "post_forecast"):
            f = r[key]
            archive._keys(f, ("actual_ss", "predicted_ss", "error_ss", "skill"), "forecast")
            for k in ("actual_ss", "predicted_ss", "error_ss"):
                _check(archive._number(f[k]) and 0 <= f[k] <= r["forecast"][k], "forecast sums")
            if f["actual_ss"]:
                archive._close(f["skill"], 1 - f["error_ss"] / f["actual_ss"], "forecast skill")
            else:
                _check(f["skill"] is None and f["error_ss"] == f["predicted_ss"], "zero target energy")


def _index(rows, zero, ports):
    """Match by identity, never by file position. Both reversals must share the steady prefix."""
    index = {}
    for r in rows:
        key = r["body"], r["delay_ms"], r["seed"], r["mode"]
        _check(type(key[1]) is type(key[2]) is int and key not in index, "duplicate or invalid start")
        _row(r, zero, ports)
        index[key] = r
    expected = {
        (b, d, s, m)
        for b in BODIES
        for d in DELAYS
        for s in SEEDS
        for m in (("steady", *CHANGES) if b in SWITCH else ("steady",))
    }
    _check(index.keys() == expected, "matched starts")
    for (b, d, s, m), r in index.items():
        ref = index[b, d, s, "steady"]
        if m != "steady":
            _check(r["pre"] == ref["pre"], "shared prefix")
            for k in REWARDS[2:]:
                delta = r[k + "_delta"]
                _check(archive._number(delta) and delta == r[k] - ref[k], f"{k} delta")
        if zero:
            base = index[b, 0, s, "steady"]
            _check(all(r[k] == base[k] for k in base.keys() - {"mode", "delay_ms", "ports"}), "zero branch")
    return index


def _match(data, doc):
    _check(archive._original({k: v for k, v in data.items() if k != "trials"}) == archive._original(PLAN), "plan")
    manifest = doc["manifest"]
    parent, cfg = manifest["parent"], manifest["study"]
    _check(doc["name"] == "stale-mix-a" and parent["seed"] == 1241 and parent["step"] == 16384, "parent")
    _check(cfg["seed"] == 2410000 and cfg["pre"] == 0 and cfg["goals"] == 1536, "fit")
    factors = {x["name"]: (x["wrong_history"], x["packet"]) for x in cfg["lessons"]}
    _check(factors == {"ordinary": (0, 0), "gentle": (0, 0.25), "stale": (1, 0), "mixed": (1, 0.25)}, "lessons")
    sources = {PARENT: (PARENT, parent["seed"], parent["sha256"]), "zero": ("zero", None, None)}
    for case, name in LESSONS.items():
        sources[case] = (f"stale-mix-a-{name}", cfg["seed"], manifest["files"][f"control-{name}.npz"])
    trials = data["trials"]
    _check(trials.keys() == {v[0] for v in sources.values()}, "controllers")
    rows, ports = {}, {}
    for case, (name, fit, digest) in sources.items():
        t = trials[name]
        _check(t.keys() == {"fit", "sha256", "rows"} and isinstance(t["rows"], list), "trial fields")
        _check(type(t["fit"]) is type(fit) and (t["fit"], t["sha256"]) == (fit, digest), "checkpoint")
        rows[case] = _index(t["rows"], case == "zero", ports)
    return rows


def _read(root):
    root = Path(root)
    doc = archive.load(root / SCREEN)
    raw = (root / VISITS).read_bytes()
    try:
        index = _match(archive._parse(gzip.decompress(raw)), doc)
    except (gzip.BadGzipFile, EOFError, zlib.error, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError("Malformed history practice visits") from exc
    # Bind even plausible, internally consistent edits to the exact public evidence.
    hashes = {SCREEN: archive._sha((root / SCREEN).read_bytes()), VISITS: archive._sha(raw)}
    _check(hashes == HASHES, "archive digest")
    return index, {f"local-study/{k}": v for k, v in hashes.items()}


def validate(root=ROOT):
    return _read(root)[1]


def _panel(index, delay):
    def series(body, mode="steady", field="reward"):
        return [index[body, delay, s, mode][field] for s in SEEDS]

    def pooled(bodies, mode, field):
        return list(map(fmean, zip(*(series(b, mode, field) for b in bodies), strict=True)))

    drone = [index["raw_drone", delay, s, "steady"] for s in SEEDS]
    starts = {"overall": pooled(BODIES, "steady", "reward"), "flight": series("raw_drone")}
    panel = {
        "steady": {b: fmean(series(b)) for b in BODIES},
        "overall": fmean(starts["overall"]),
        "clear": sum(r["clear"] for r in drone),
        "contacts": sum(r["contacts"] for r in drone),
        "undisturbed": fmean(pooled(SWITCH, "steady", "post_early")),
    }
    for mode in CHANGES:
        starts[mode] = pooled(SWITCH, mode, "post_early_delta")
        panel[mode] = {
            "reward": fmean(pooled(SWITCH, mode, "post_early")),
            "delta": fmean(starts[mode]),
            "by_body": {b: fmean(series(b, mode, "post_early_delta")) for b in SWITCH},
        }
    return panel, starts


def _compare(starts, a, b):
    paired = {}
    for key, series in starts[a].items():
        diff = [x - y for x, y in zip(series, starts[b][key], strict=True)]
        paired[key] = {"mean": fmean(diff), "positive": sum(v > 0 for v in diff)}
    return paired


def summary(root=ROOT):
    """Average bodies within a start before counting paired wins. Keep delays separate."""
    rows, sources = _read(root)
    delays = {}
    for d in DELAYS:
        cases, starts = {}, {}
        for case in CASES:
            cases[case], starts[case] = _panel(rows[case], d)
        delays[str(d)] = {
            "cases": cases,
            "paired": {a: _compare(starts, a, b) for a, b in PAIRS},
            "vs_parent": {a: _compare(starts, a, PARENT) for a in LESSONS},
            "vs_zero": {a: _compare(starts, a, "zero") for a in LESSONS},
        }
    return {
        "sources": sources,
        "fit": 2410000,
        "starts": len(SEEDS),
        "rows": sum(map(len, rows.values())),
        "delays": delays,
    }


def results(data):
    """Render a standalone Markdown page from the JSON summary."""
    delayed = data["delays"]["40"]["cases"]
    plain, stale = (delayed[c]["reverse_one"]["by_body"]["arm"] for c in ("plain", "stale"))
    parent, mixed = (data["delays"]["0"]["cases"][c] for c in (PARENT, "mixed"))
    lines = [
        "# Does practice with the wrong history help after a motor reversal?",
        "",
        f"[Round 12](README.md) · [Visits](local-study/{VISITS}) · [Training record](local-study/{SCREEN})",
        "",
        (
            "In the first two seconds after a reversal, both controllers trained with another life’s history "
            "lost less reward than their matched controls on average across three bodies. This held for both delays "
            "and both kinds of reversal. **All four continuations scored below the parent on flight and on the "
            "eight-body average.**"
        ),
        "",
        (
            f"With no delay, reversing all motors changed mean reward by {mixed['reverse_all']['delta']:+.4f} for "
            f"Mixed and {parent['reverse_all']['delta']:+.4f} for the parent. Mixed finished {mixed['clear']}/24 "
            f"flights without crashing, compared with {parent['clear']}/24 for the parent. The reversal advantage "
            f"also varied by body. With 40 ms delay, reversing one arm motor changed reward by {stale:+.4f} for "
            f"Stale and {plain:+.4f} for Plain."
        ),
        "",
        (
            f"One training seed ({data['fit']}) was used for all four continuations from "
            "[long_run 1241](flight-budget/models/long_run-1241.npz), each with 1,536 goal updates. "
            "Plain (ordinary in the archive) used reward alone. Gentle also penalized squared changes in "
            "sensor readings with weight 0.25. Stale and Mixed used the Plain and Gentle objectives respectively, "
            "but one in four training lives began with the final recurrent state of another life."
        ),
        "",
        (
            f"Each frozen controller and the zero-command reference used the same {data['starts']} public starts "
            "per body and delay (5200000–5200023). Each visit lasted 20 s with commands every 40 ms. "
            "Test visits began fresh. The results are consistent with learning to discount misleading history. "
            "They cannot identify the internal mechanism or show that another training seed would repeat the gains."
        ),
        "",
        (
            "Within each delay, the first table gives mean reward over undisturbed visits, weighting bodies equally. "
            "Flight uses direct rotor control. Clear counts flights without a crash out of 24. "
            "Crashes include repeats after relaunch."
        ),
        "",
        (
            "At 10 s the arm, tracker and rover each branched from the same state and command queue. "
            "The second table averages reward from 10 to 12 s. All and One reverse all motor signs or one sign. "
            "Each change subtracts that controller’s undisturbed reward over the same seconds. "
            "Zero illustrates why a small change alone need not mean good control."
        ),
        "",
        (
            "The final table subtracts matched controls within each start. The last two columns compare the "
            "changes after reversal, so positive means a smaller loss or a larger gain. Parentheses count "
            "positive differences out of 24 after averaging the relevant bodies within each start."
        ),
        "",
    ]
    for d in DELAYS:
        panel = data["delays"][str(d)]
        cases = panel["cases"]
        lines += [
            f"## {d} ms motor delay",
            "",
            "| Controller | Mean | Polar | Tray | Flight | Arm | Tracker | Rover | Arm2 | Arm4 | Clear | Crashes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in CASES:
            p = cases[c]
            scores = " | ".join(f"{p['steady'][b]:+.4f}" for b in BODIES)
            lines.append(f"| {c} | {p['overall']:+.4f} | {scores} | {p['clear']} | {p['contacts']} |")
        lines += [
            "",
            "| Controller | Undisturbed | All | All change | One | One change |",
            "|---|---|---|---|---|---|",
        ]
        for c in CASES:
            p = cases[c]
            changes = " | ".join(f"{p[m]['reward']:+.4f} | {p[m]['delta']:+.4f}" for m in CHANGES)
            lines.append(f"| {c} | {p['undisturbed']:+.4f} | {changes} |")
        lines += ["", "| Paired difference | Mean | Flight | All | One |", "|---|---|---|---|---|"]
        for a, b in PAIRS:
            stats = panel["paired"][a]
            cells = [f"{stats[k]['mean']:+.4f} ({stats[k]['positive']})" for k in ("overall", "flight", *CHANGES)]
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        (
            f"Offline check of {data['rows']:,} archived rows, including branches. "
            "Run `python -m lab.continual.loop.history_practice` to validate and print this report without replay."
        ),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(results(summary()), end="")
