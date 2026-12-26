"""Check and summarize the two public extra-reading pilots offline, without weights or replay."""

import argparse
import gzip
import json
import zlib
from itertools import batched, pairwise
from pathlib import Path
from statistics import fmean

from lab.continual.loop import screen_archive as archive
from lab.continual.loop.screen_results import ROOT

PARENT = "long_run-1241"
FIT = 2416000
LESSONS = ("plain", "cost", "slight", "steady")
# Attention, extra channels in training order, and interval in complete cycles of shapes.
DESIGN = {
    "extra-shared": (1, [0, 0, 0], 1),
    "extra-twin": (2, [0, 0, 0], 1),
    "extra-sine": (1, [0, 0, 0, 2], 2),
    "extra-both": (2, [0, 0, 0, 2], 2),
    "rays-ray": (1, [0, 0, 0, 0, 12], 2),
    "rays-both": (1, [0, 0, 0, 2, 12], 2),
    "rays-split": (2, [0, 0, 0, 2, 12], 2),
    "rays-noise": (1, [2, 2, 1, 2, 0], 2),
}
VISITS = {
    "visits/extra-initial-26.json.gz": ("extra-shared", "extra-twin", "extra-sine", "extra-both"),
    "visits/extra-rays-26.json.gz": ("rays-ray", "rays-both", "rays-split", "rays-noise"),
}
HASHES = {
    "visits/extra-initial-26.json.gz": "60e061d0c7629cdc7770a063cccbcc3b04d6821dd09f4b3d43029b2f45d98781",
    "visits/extra-rays-26.json.gz": "959dad74ff780cf90c87358ada5002df21072db06b329903392e800457120b25",
    "screens/extra-both-a.json.gz": "031b099f9958a4cc6cf78f0668be4b43b16aa1214b353a987ab34a80128e9ecd",
    "screens/extra-shared-a.json.gz": "d4ad0e743700ca90ebb9c077854e08984f737a1c2441aaf639f98646bdeb226d",
    "screens/extra-sine-a.json.gz": "5b1c431381abc90b398d87a532aed6f52d09ee695d59334f1bc3a469a3e3bff5",
    "screens/extra-twin-a.json.gz": "a8f415c21f2ee863bf072e88c405032ee4f2435bc53eeffa0255d19313c51198",
    "screens/rays-both-a.json.gz": "21ff7ccaf9c02880cce65f0a3c761fa0a98c92edc6e37372211744debb0d2ecc",
    "screens/rays-noise-a.json.gz": "207792f20011255ca81354a4210b6c4eea4dd6d9d416c2329dda2aa48a2bfc54",
    "screens/rays-ray-a.json.gz": "a6563cc559021c082b7d7d4b7fe3ac6e8c63948d980f8f7730625bc3d92710a8",
    "screens/rays-split-a.json.gz": "2afcded3f013a9e827ba05404637f6226a3877b88d78cb50241c27772021b1b9",
}
FLIGHT = "raw_drone"
OTHER = ("polar", "tracker", "tray")
BODIES = (FLIGHT, *OTHER)
DELAYS = (0, 40)
SEEDS = range(5210000, 5210016)
CONDITIONS = ("original", "sine1", "sine8", "rays12", "rays26", "echo2", "constant8")
COMMON = tuple(c for c in CONDITIONS if not c.startswith("rays"))
PLAN = {
    "schema": 1,
    "batch": 8,
    "seconds": 10,
    "seeds": list(SEEDS),
    "conditions": CONDITIONS,
    "bodies": BODIES,
    "delays_ms": DELAYS,
    "changes": [],
    "switch": [],
    "command_ms": 40,
    "tick_ms": 20,
    "cut_commands": 125,
    "stride": 3,
}
ORDER = tuple(
    (body, delay, condition, seed)
    for body in BODIES
    for delay in DELAYS
    for batch in batched(SEEDS, PLAN["batch"])
    for condition in (CONDITIONS if body == FLIGHT else COMMON)
    for seed in batch
)
SPLITS = (("extra-twin", "extra-shared"), ("extra-both", "extra-sine"), ("rays-split", "rays-both"))
PRACTICE = (
    ("extra-sine", "extra-shared"),
    ("extra-both", "extra-twin"),
    ("rays-ray", "extra-shared"),
    ("rays-both", "extra-sine"),
    ("rays-both", "rays-ray"),
    ("rays-split", "extra-both"),
    ("rays-noise", "extra-sine"),
)
REWARDS = ("reward", "pre", "post", "post_early", "last_1s")
EVENTS = {"contacts", "clear", "contact_ticks", "first_s", "risk_ticks", "survived_ticks"}
FIELDS = {
    "body",
    "seed",
    "delay_ms",
    "mode",
    "ports",
    "condition",
    "reward_delta",
    "power",
    "distance_m",
    "last_mean_m",
    "last_max_m",
    "held_10cm",
    "within_10cm",
    *REWARDS,
}


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid extra readings {label}")


def _screen(doc, run):
    manifest = doc["manifest"]
    cfg, parent = manifest["study"], manifest["parent"]
    _check(doc["name"] == f"{run}-a" and parent["seed"] == 1241 and parent["step"] == 16384, "parent or run")
    _check((cfg["seed"], cfg["pre"], cfg["goals"]) == (FIT, 0, 768), "fit")
    _check((cfg["attention"], cfg["extra_readings"], cfg["extra_period"]) == DESIGN[run], "treatment")
    lessons = [(x["name"], x["packet"], x["refresh"]) for x in cfg["lessons"]]
    _check(lessons == list(zip(LESSONS, (0, 0.25, 0, 0.25), (0, 0, 0.01, 0.01), strict=True)), "lessons")
    return {k: v for k, v in cfg.items() if k not in ("attention", "extra_readings", "extra_period")}


def _events(row):
    ticks = row["contact_ticks"]
    _check(isinstance(ticks, list) and all(type(t) is int and 1 <= t <= 500 for t in ticks), "contact ticks")
    _check(all(b - a > 50 for a, b in pairwise(ticks)), "recovery")
    risk = 500 - sum(min(50, 500 - t) for t in ticks)
    expected = {
        "contacts": len(ticks),
        "clear": not ticks,
        "contact_ticks": ticks,
        "first_s": ticks[0] / 50 if ticks else 10.0,
        "risk_ticks": risk,
        "survived_ticks": risk - len(ticks),
    }
    _check(archive._original({k: row[k] for k in EVENTS}) == archive._original(expected), "flight events")
    return bool(ticks and ticks[-1] > 400)  # Final second overlaps a crash or its 50-tick recovery.


def _row(r, zero):
    flight = r["body"] == FLIGHT
    fields = FIELDS | (EVENTS if flight else set()) | (set() if zero else {"forecast", "post_forecast"})
    _check(r.keys() == fields and r["mode"] == "steady" and r["ports"] == [], "steady row")
    _check(all(archive._number(r[k]) and abs(r[k]) <= 1 for k in REWARDS), "reward")
    archive._close(r["reward"], (r["pre"] + r["post"]) / 2, "half rewards")
    for k in ("within_10cm", "power"):
        _check(archive._number(r[k]) and 0 <= r[k] <= 1, k)
    _check((r["power"] == 0) == zero, "zero commands")
    _check(archive._number(r["distance_m"]) and r["distance_m"] >= 0, "distance")
    mean, peak = r["last_mean_m"], r["last_max_m"]
    if flight and _events(r):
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


def _index(rows, zero):
    _check(isinstance(rows, list) and len(rows) == len(ORDER), "row count")
    index = {}
    for r, expected in zip(rows, ORDER, strict=True):
        key = r["body"], r["delay_ms"], r["condition"], r["seed"]
        _check(type(key[1]) is type(key[3]) is int and key == expected, "start or condition order")
        _row(r, zero)
        b, d, _, s = key
        index[key] = r
        base = index[b, d, "original", s]
        delta = r["reward_delta"]
        _check(archive._number(delta) and delta == r["reward"] - base["reward"], "reward delta")
        if zero:
            ref = index[b, 0, "original", s]
            _check(all(r[k] == ref[k] for k in ref.keys() - {"delay_ms", "condition"}), "zero control")
    return index


def _match(data, docs):
    _check(archive._original({k: v for k, v in data.items() if k != "trials"}) == archive._original(PLAN), "plan")
    parent = next(iter(docs.values()))["manifest"]["parent"]
    expected = {PARENT: (parent["seed"], parent["sha256"]), "zero": (None, None)}
    for run, doc in docs.items():
        manifest = doc["manifest"]
        _check(manifest["parent"] == parent, "parent")
        for lesson in LESSONS:
            expected[f"{run}-a-{lesson}"] = (FIT, manifest["files"][f"control-{lesson}.npz"])
    trials = data["trials"]
    _check(trials.keys() == expected.keys(), "controllers")
    for case, (fit, digest) in expected.items():
        t = trials[case]
        _check(t.keys() == {"fit", "sha256", "rows"}, "trial fields")
        _check(type(t["fit"]) is type(fit) and (t["fit"], t["sha256"]) == (fit, digest), "checkpoint")
    return {c: _index(t["rows"], c == "zero") for c, t in trials.items()}


def _read(root):
    root = Path(root)
    rows, sources, docs = {}, {}, {}
    total = 0
    try:
        reference = None
        for run in DESIGN:
            path = f"screens/{run}-a.json.gz"
            doc = docs[run] = archive.load(root / path)
            common = _screen(doc, run), doc["manifest"]["parent"]
            if reference is None:
                reference = common
            _check(common == reference, "training match")
            sources[path] = archive._sha((root / path).read_bytes())
        for path, runs in VISITS.items():
            raw = (root / path).read_bytes()
            data = archive._parse(gzip.decompress(raw))
            panel = _match(data, {run: docs[run] for run in runs})
            for case, index in panel.items():
                _check(rows.setdefault(case, index) == index, "repeated reference")
                total += len(index)
            sources[path] = archive._sha(raw)
    except (gzip.BadGzipFile, EOFError, zlib.error, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError("Malformed extra readings archive") from exc
    _check(sources == HASHES, "archive digest")
    return rows, {f"local-study/{k}": v for k, v in sources.items()}, total


def validate(root=ROOT):
    return _read(root)[1]


def _series(index, delay):
    """Keep 16 paired starts even when averaging over the other three bodies."""
    result = {}
    for body in (*BODIES, "other"):
        result[body] = {}
        for c in CONDITIONS if body == FLIGHT else COMMON:
            if body == "other":
                rewards = zip(*(result[b][c]["reward"] for b in OTHER), strict=True)
                result[body][c] = {"reward": list(map(fmean, rewards))}
            else:
                visits = [index[body, delay, c, seed] for seed in SEEDS]
                result[body][c] = {"reward": [r["reward"] for r in visits]}
                if body == FLIGHT:
                    result[body][c].update(clear=[r["clear"] for r in visits], contacts=[r["contacts"] for r in visits])
    return result


def _paired(a, b):
    changes = [x - y for x, y in zip(a["reward"], b["reward"], strict=True)]
    out = {"mean": fmean(changes), "positive": sum(v > 0 for v in changes), "negative": sum(v < 0 for v in changes)}
    if "clear" in a:
        pairs = list(zip(a["clear"], b["clear"], strict=True))
        out.update(clear_gained=sum(x and not y for x, y in pairs), clear_lost=sum(y and not x for x, y in pairs))
    return out


def _case(series):
    result = {}
    for body, panel in series.items():
        result[body] = {}
        for condition, values in panel.items():
            row = {"mean": fmean(values["reward"]), "vs_original": _paired(values, panel["original"])}
            if body == FLIGHT:
                row.update(clear=sum(values["clear"]), contacts=sum(values["contacts"]))
            result[body][condition] = row
    return result


def _compare(series, a, b):
    return {
        body: {c: _paired(values, series[b][body][c]) for c, values in panel.items()}
        for body, panel in series[a].items()
    }


def _name(run, lesson="cost"):
    return f"{run}-a-{lesson}"


def summary(root=ROOT):
    """Count each controller once. Keep both delays separate and match both sides at the same sensor setting."""
    rows, sources, total = _read(root)
    delays = {}
    for d in DELAYS:
        series = {key: _series(index, d) for key, index in rows.items()}
        delays[str(d)] = {
            "cases": {key: _case(data) for key, data in series.items()},
            "vs_parent": {run: _compare(series, _name(run), PARENT) for run in DESIGN},
            "practice": {f"{a} vs {b}": _compare(series, _name(a), _name(b)) for a, b in PRACTICE},
            "split": {
                _name(a, lesson): _compare(series, _name(a, lesson), _name(b, lesson))
                for a, b in SPLITS
                for lesson in LESSONS
            },
            "refresh": {
                _name(run, a): _compare(series, _name(run, a), _name(run, b))
                for run in DESIGN
                for a, b in (("slight", "plain"), ("steady", "cost"))
            },
        }
    return {
        "sources": sources,
        "fit": FIT,
        "starts": len(SEEDS),
        "rows": total,
        "unique_rows": sum(map(len, rows.values())),
        "delays": delays,
    }


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def _difference(row):
    return f"{row['mean']:+.4f} ({row['positive']})"


def _contrasts(label, scores):
    flight = scores[FLIGHT]
    native = flight["original"]
    return [
        label,
        _difference(native),
        f"{native['clear_gained']} / {native['clear_lost']}",
        *(_difference(flight[c]) for c in ("sine8", "rays12", "rays26")),
        *(_difference(scores["other"][c]) for c in ("original", "sine8")),
    ]


def _tables(panel):
    cases = panel["cases"]
    labels = {"Parent": PARENT, "Zero": "zero", **{run: _name(run) for run in DESIGN}}
    flight, others = [], []
    for label, key in labels.items():
        scores = cases[key]
        cells = [f"{scores[FLIGHT][c]['mean']:+.4f} ({scores[FLIGHT][c]['clear']})" for c in CONDITIONS]
        flight.append([label, *cells])
        values = [scores[b]["original"] for b in OTHER] + [scores["other"][c] for c in COMMON]
        others.append([label, *(f"{v['mean']:+.4f}" for v in values)])
    lines = ["### Planar flight with direct rotor control", ""]
    lines += _table(["Cost or reference", *CONDITIONS], flight)
    lines += ["### Other familiar bodies", ""]
    lines += _table(["Cost or reference", "Polar", "Tracker", "Tray", *COMMON], others)
    lines += ["### Paired reward differences", ""]
    columns = ["Flight", "Clear + / −", "Flight sine8", "Flight rays12", "Flight rays26", "Other", "Other sine8"]
    for title, pairs in (
        ("Cost minus parent", [(run, panel["vs_parent"][run]) for run in DESIGN]),
        (
            "Training mixtures at cost",
            [(f"{a} − {b}", panel["practice"][f"{a} vs {b}"]) for a, b in PRACTICE],
        ),
        ("Split minus shared attention at cost", [(f"{a} − {b}", panel["split"][_name(a)]) for a, b in SPLITS]),
        ("Steady minus cost", [(run, panel["refresh"][_name(run, "steady")]) for run in DESIGN]),
    ):
        lines += _table([title, *columns], [_contrasts(label, scores) for label, scores in pairs])
    return lines


def results(data):
    """Render a standalone Markdown page solely from the JSON summary."""
    panels = data["delays"]
    sine = [panels[str(d)]["practice"]["extra-sine vs extra-shared"]["other"]["sine8"] for d in DELAYS]
    clear = [panels[str(d)]["cases"][PARENT][FLIGHT]["original"]["clear"] for d in DELAYS]
    screens = " · ".join(f"[{run}](local-study/screens/{run}-a.json.gz)" for run in DESIGN)
    lines = [
        "# Can extra sensor practice protect familiar control?",
        "",
        (
            "[Round 12](README.md) · [Initial visits](local-study/visits/extra-initial-26.json.gz) · "
            "[Range visits](local-study/visits/extra-rays-26.json.gz)"
        ),
        "",
        (
            "**Practice with two sine waves improved control on polar, tracker and tray when eight waves were "
            "added at test time.** With the cost objective, extra-sine beat extra-shared on their average reward "
            f"by {sine[0]['mean']:+.4f} without delay ({sine[0]['positive']}/16 starts) and {sine[1]['mean']:+.4f} "
            f"with a 40 ms delay ({sine[1]['positive']}/16). On the original readings that average fell at both delays."
        ),
        "",
        (
            "**Flight remained fragile.** With eight waves every flight crashed at least once, across the parent "
            "and all 32 continuations. With the original sensors, every cost continuation earned less than the "
            f"parent at both delays. The parent completed {clear[0]}/16 flights without a crash at 0 ms and "
            f"{clear[1]}/16 at 40 ms. The best cost continuations, extra-shared and rays-ray, each cleared 4 of "
            "32 flights across both delays."
        ),
        "",
        (
            "Splitting the attention weights reduced mean original flight reward in all three cost comparisons "
            "at both delays. With auxiliary forecast practice the pattern varied. For example, under steady, "
            "extra-twin improved over extra-shared on original flight at both delays."
        ),
        "",
        "## What changed",
        "",
        (
            f"One training seed ({data['fit']}) and one [parent](flight-budget/models/long_run-1241.npz) were used "
            "for all eight screens. Each screen continued training for 768 goal updates under four objectives. "
            "Plain used reward alone. Cost also penalized squared changes in sensor readings with weight 0.25. "
            "Slight and steady added a forecast loss with weight 0.01 to plain and cost respectively. Tables show "
            "simulator reward, with higher values better."
        ),
        "",
        (
            "Extra-shared and extra-twin used the original sensors. Extra-sine and extra-both added two sine waves. "
            "Rays-ray used 12 rotating wall ranges in flight. Rays-both and rays-split combined those ranges and "
            "two waves. Rays-noise used two readings from other lives, two filtered motor echoes, one constant "
            "and two waves. Extra channels appeared every other training cycle. Extra-twin, extra-both and "
            "rays-split learned separate sensor weights for pooling memory and combining motor votes. The other "
            "controllers shared these weights."
        ),
        "",
        screens,
        "",
        (
            f"The frozen controllers each saw the same {data['starts']} public starts (5210000–5210015) at each "
            "delay. Each visit lasted 10 seconds with a command every 40 ms. Original used the native readings. "
            "The other settings appended signed sine waves, planar wall ranges, the last two motor values or "
            "constants. The suffix counts added channels. Only the drone had range tests."
        ),
        "",
        "## How to read the tables",
        "",
        (
            "In the first table parentheses count crash-free flights out of 16. The next table shows the original "
            "scores for polar, tracker and tray, then their equally weighted mean in each setting. In all difference "
            "tables parentheses count starts with higher reward out of 16, averaging those three bodies within each "
            "start for Other. Flight and Other without a suffix use original readings. Clear + / − counts starts "
            "that became crash-free or lost that status on the original drone. The training mixture comparisons "
            "hold the attention type and training budget fixed."
        ),
        "",
    ]
    for d in DELAYS:
        lines += [f"## {d} ms motor delay", "", *_tables(panels[str(d)])]
    lines += [
        "## Limits and reproduction",
        "",
        (
            "These are familiar public bodies and one training seed. The two delays reuse starts. Mean differences "
            "and win counts describe these visits only. A smaller loss from adding channels can reflect poorer "
            "original control. The training mixtures also change wiring, and the range inputs differ between "
            "training and visits. This pilot cannot establish transfer to new bodies or explain how a controller "
            "used any particular reading."
        ),
        "",
        (
            f"Checked {data['rows']:,} archived rows. Both files repeat the identical parent and zero-command "
            f"controls, leaving {data['unique_rows']:,} unique rows. Run `python -m lab.continual.loop.extra_results` "
            "to regenerate this page without replay. Add `--json` for all four objectives, each body, comparisons "
            "with the original sensors, paired gains and losses, crash counts and source digests."
        ),
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="directory containing screens and visits")
    parser.add_argument("--json", action="store_true", help="print the complete machine-readable summary")
    args = parser.parse_args()
    data = summary(args.root)
    if args.json:
        print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    else:
        print(results(data), end="")


if __name__ == "__main__":
    main()
