"""Public fixed-target development screens. Offline checks never load a policy or run the simulator."""

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import zlib
from pathlib import Path
from statistics import fmean

from . import screen_archive

ROUND = Path(__file__).resolve().parents[3] / "research" / "round-12"
RECORDS = ROUND / "hover-panel"
SEEDS = list(range(2330000, 2330032))
SECONDS, HZ, BATCH = 20, 50, 8
DELAYS = (0, 40)
REFERENCES = ("zero", "trim", "expert")
PARENT = "longer-1240-physics"
CAPACITY = tuple(f"longer-{fit}-{stage}" for fit in range(1240, 1248) for stage in ("physics", "goals", "online"))
STARTS = tuple(
    f"start-{shape}-a-{lesson}"
    for shape in ("thrust", "rotor", "ranges", "room", "oscillators")
    for lesson in ("finer", "keep_motion", "relative", "weak_motion")
)
# Pin the decompressed bytes, independent of gzip version. Entries contain only public names.
# Add another matched panel by listing its cases and SHA-256 here. Local names end in -<lesson>.
PANELS = {
    "hover-a-26": ((*REFERENCES, PARENT, *STARTS), "174f3908ca73cf2bad0fa9abe2ee6a1fb12212cbb0684d3c5c08cb0d292cd771"),
    "hover-capacity-26": ((*REFERENCES, *CAPACITY), "a71ccd44081363c88c969eb23dc5a3fb53f625ef94f3ef5d753acb8a078cfab9"),
    "hover-station-26": (
        (
            *REFERENCES,
            PARENT,
            *tuple(
                f"station-{shape}-a-{lesson}"
                for shape in ("warm", "varied", "shared")
                for lesson in ("reward", "soft", "packet", "both")
            ),
        ),
        "73fae11f5c4c32d912e56579ea2b46f3f5a51db45885da44fd6eeb87952249b9",
    ),
    "hover-cold-26": (
        (
            *REFERENCES,
            PARENT,
            *tuple(
                f"cold-{shape}-a-{lesson}"
                for shape in ("plain", "varied", "mixed")
                for lesson in ("reward", "soft", "packet", "both")
            ),
        ),
        "739b96aa2d7b2bc464b42c4f1bece47e480651e013d2b0eecfff0a8b1c24eea3",
    ),
    "hover-rotors-26": (
        (
            *REFERENCES,
            PARENT,
            *tuple(
                f"rotors-{shape}-a-{lesson}"
                for shape in ("short", "held", "explore")
                for lesson in ("single", "effect", "motion", "refresh")
            ),
        ),
        "4894fddd2807739563be38d4ce0bf74fec9b26609bd3f25c1d96eb57717f128e",
    ),
    "hover-prefix-26": (
        (
            *REFERENCES,
            PARENT,
            *tuple(
                f"prefix-{shape}-a-{lesson}"
                for shape in ("motion", "full", "mixed")
                for lesson in ("free", "quarter", "half", "full")
            ),
        ),
        "285071a878a6e8eb68e78b83840911a94ff602092242f8cda97722c884cce65e",
    ),
}
ERRORS = tuple(
    f"pre_{agg}_{field}" for field in ("xy_m", "abs_z_m", "speed_mps", "tilt_deg") for agg in ("mean", "peak")
)
FLAGS = ("clear", "clear_5s", "stable_1s", "stable_5s", "sustained", "sustained_5s")
REWARDS = ("reward", "reward_1s", "reward_5s")
SCORES = ("first_s", "stable_s", "stable_streak_s", "stable_fraction", "score", "score_5s")
INTEGERS = ("seed", "seconds", "delay_ms", "crashes")


def _require(condition, label):
    if not condition:
        raise ValueError(f"Invalid public hover {label}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _endpoint(case):
    """Route registered names only. A sprint can contain dashes, a lesson cannot."""
    _require(re.fullmatch(r"[a-z0-9_]+(?:-[a-z0-9_]+)+", case), "case name")
    sprint, lesson = case.rsplit("-", 1)
    return sprint, f"control-{lesson}.npz"


def _identity(case, screens):
    if case in REFERENCES:
        return None
    if case in CAPACITY:
        return _sha((ROUND / "capacity" / "models" / f"{case}.npz").read_bytes())
    sprint, file = _endpoint(case)
    if sprint not in screens:
        doc = screen_archive.load(ROUND / "local-study" / "screens" / f"{sprint}.json.gz")
        _require(doc["name"] == sprint, "screen identity")
        screens[sprint] = doc["manifest"]["files"]
    _require(file in screens[sprint], "control endpoint")
    return screens[sprint][file]


def _ticks(value, denominator):
    _require(0 <= value <= SECONDS, "duration")
    count = round(value * denominator)
    _require(count / denominator == value, "tick count")
    return count


def _row(row, delay, seed):
    _require(isinstance(row, dict) and row.keys() == set(INTEGERS + FLAGS + REWARDS + SCORES + ERRORS), "fields")
    _require(all(type(row[k]) is int for k in INTEGERS), "integer")
    _require((row["seed"], row["delay_ms"], row["seconds"]) == (seed, delay, SECONDS), "visit order")
    _require(all(type(row[k]) is bool for k in FLAGS), "flag")
    _require(all(type(row[k]) is float and math.isfinite(row[k]) for k in REWARDS + SCORES), "measurement")
    _require(all(abs(row[k]) <= 1 for k in REWARDS), "reward")
    # first_s includes the contact tick. A crash on the last tick shares the cap with a clear visit.
    total, short = HZ * SECONDS, HZ * 5
    first = _ticks(row["first_s"], HZ)
    crashes = row["crashes"]
    _require(1 <= first <= total and 0 <= crashes <= 1 + (total - first) // (HZ + 1), "contacts")
    before = first - int(crashes > 0)
    _require(row["clear"] == (crashes == 0) == (before == total), "clear")
    _require(row["clear_5s"] == (before >= short), "clear at five seconds")
    stable = _ticks(row["stable_s"], HZ)
    longest = _ticks(row["stable_streak_s"], HZ)
    held = _ticks(row["score"], total - HZ)
    brief = _ticks(row["score_5s"], short - HZ)
    _require(
        longest <= stable <= before
        and stable <= longest * (before - stable + 1)
        and stable / total == row["stable_fraction"]
        and 0 <= stable - held <= min(before, HZ)
        and 0 <= brief <= max(0, min(before, short) - HZ)
        and 0 <= held - brief <= max(0, before - short),
        "pre-contact stability",
    )
    _require(row["stable_1s"] == (longest >= HZ) and row["stable_5s"] == (longest >= short), "streak")
    for suffix, count, duration in (("", held, total - HZ), ("_5s", brief, short - HZ)):
        _require(row["sustained" + suffix] == (count == duration), "sustained")
        _require(count < duration or longest >= duration, "sustained streak")
    for mean, peak in zip(ERRORS[::2], ERRORS[1::2], strict=True):
        low, high = row[mean], row[peak]
        if before == 0:
            _require(low is None and high is None, "empty trajectory")
        else:
            _require(type(low) is float and type(high) is float and math.isfinite(high), "pre-contact error")
            _require(0 <= low <= high <= low * before + 1e-10, "pre-contact extrema")
            _require(not peak.endswith("tilt_deg") or high <= 180, "tilt")


def _panel(data, expected):
    _require(isinstance(data, dict) and data.keys() == {"seeds", "seconds", "batch", "trials"}, "panel")
    _require(type(data["seconds"]) is int and data["seconds"] == SECONDS, "duration")
    _require(type(data["batch"]) is int and data["batch"] == BATCH, "batch")
    _require(data["seeds"] == SEEDS and all(type(s) is int for s in data["seeds"]), "starts")
    trials = data["trials"]
    _require(isinstance(trials, dict) and list(trials) == sorted(expected), "controller inventory")
    for case, digest in expected.items():
        trial = trials[case]
        _require(isinstance(trial, dict) and trial.keys() == {"rows", "sha256"}, "trial")
        _require(trial["sha256"] == digest, "controller digest")
        rows = trial["rows"]
        _require(isinstance(rows, list) and len(rows) == len(SEEDS) * len(DELAYS), "visit count")
        for i, row in enumerate(rows):
            _row(row, DELAYS[i // len(SEEDS)], SEEDS[i % len(SEEDS)])
    return trials


def validate():
    """Return unique trials. Cross-check all shared controllers including the three references."""
    screens, trials = {}, {}
    for panel, (cases, digest) in PANELS.items():
        _require(re.fullmatch(r"[a-z0-9_-]+", panel), "panel name")
        _require(len(cases) == len(set(cases)) and set(REFERENCES) <= set(cases), "registration")
        try:
            raw = gzip.decompress((RECORDS / f"{panel}.json.gz").read_bytes())
            data = json.loads(raw)
        except (gzip.BadGzipFile, EOFError, zlib.error, UnicodeError) as exc:
            raise ValueError("Invalid public hover archive") from exc
        measured = _panel(data, {k: _identity(k, screens) for k in cases})
        for case in cases:
            _require(trials.setdefault(case, measured[case]) == measured[case], "shared controller replay")
        _require(_sha(raw) == digest, "archive checksum")
    return trials


def _metrics(rows):
    out = {
        "visits": len(rows),
        "crashes": sum(r["crashes"] for r in rows),
        "longest_streak_s": max(r["stable_streak_s"] for r in rows),
    }
    out.update({k: sum(r[k] for r in rows) for k in FLAGS})
    out.update({k: fmean(r[k] for r in rows) for k in REWARDS + SCORES})
    for k in ERRORS:
        values = [r[k] for r in rows if r[k] is not None]
        out[k] = fmean(values) if values else None
    return out


def summary():
    """Count events per visit. Average pre-contact means and peaks over nonempty visits only."""
    controllers = {}
    for case, trial in validate().items():
        rows = trial["rows"]
        controllers[case] = {
            "sha256": trial["sha256"],
            "all": _metrics(rows),
            "by_delay": {str(d): _metrics([r for r in rows if r["delay_ms"] == d]) for d in DELAYS},
        }
    return {"panels": {k: list(v[0]) for k, v in PANELS.items()}, "controllers": controllers}


def replay(case, *, sprint_root=None, delay=None, batch=None):
    """Replay exact batches of eight with public weights. The optional batch index is zero-based."""
    trials = validate()
    _require(case in trials, "replay case")
    _require(delay is None or type(delay) is int and delay in DELAYS, "replay delay")
    _require(batch is None or type(batch) is int and 0 <= batch < len(SEEDS) // BATCH, "replay batch")
    from . import hover_check, policy

    controller = case
    if case not in REFERENCES:
        if case in CAPACITY:
            path = ROUND / "capacity" / "models" / f"{case}.npz"
        else:
            _require(sprint_root is not None, "replay without a public sprint root")
            path = Path(sprint_root).joinpath(*_endpoint(case))
            _require(path.resolve().is_relative_to(Path(sprint_root).resolve()), "sprint path")
        raw = path.read_bytes()
        _require(_sha(raw) == trials[case]["sha256"], "replay checkpoint")
        controller, _ = policy.load(io.BytesIO(raw))
    count = 0
    for i, ms in enumerate(DELAYS):
        if delay is not None and ms != delay:
            continue
        for start in range(0, len(SEEDS), BATCH):
            if batch is not None and start // BATCH != batch:
                continue
            offset = i * len(SEEDS) + start
            rows = hover_check.evaluate(controller, SEEDS[start : start + BATCH], ms, seconds=SECONDS)
            _require(rows == trials[case]["rows"][offset : offset + BATCH], "replay mismatch")
            count += len(rows)
    return count


def results(data):
    from .tables import table

    controllers = data["controllers"]
    learned = [v["all"] for k, v in controllers.items() if k not in REFERENCES]
    visits = sum(r["visits"] for r in learned)
    n = len(SEEDS) * len(DELAYS)
    counts = {k: sum(r[k] for r in learned) for k in FLAGS}
    longest = max(r["longest_streak_s"] for r in learned)
    early = fmean(r["reward_1s"] for r in learned)
    expert = controllers["expert"]["all"]
    report = [
        "# Can the public 3D quad hold its launch point?",
        (
            f"**Learned controllers held hover from 1 to 20 seconds in {counts['sustained']}/{visits:,} visits.** "
            f"The privileged expert held hover in {expert['sustained']}/{n}. "
            f"The {len(learned)} learned checkpoints stayed clear through five seconds in "
            f"{counts['clear_5s']}/{visits:,} visits and through 20 seconds in {counts['clear']}/{visits:,}."
        ),
        (
            f"First-second reward averaged {early:.3f} for the learned controllers. "
            f"Only {counts['stable_1s']:,} visits reached a one-second stable streak. "
            f"The longest streak lasted {longest:.2f} seconds. "
            f"Neutral commands alone scored {controllers['zero']['all']['reward_1s']:.3f} in the first second."
        ),
        (
            f"Each controller used the same {len(SEEDS)} starts ({SEEDS[0]}–{SEEDS[-1]}) at both motor delays. "
            "Overlapping panels count once. These development screens reuse starts and training parents. "
            "The counts describe visits and cannot establish generalization."
        ),
        (
            "The target stays at launch. Every 20 ms, stability requires 3D distance below 0.4 m, vertical error "
            "at most 0.2 m, speed at most 0.5 m/s and tilt at most 15°. The first contact ends hover credit. "
            "Streaks may start immediately. Hold requires every tick after the first second through the indicated "
            "horizon. Score divides qualifying ticks by all 950 ticks after the first second."
        ),
        (
            f"Each row covers {n} visits. Clear means no contact. First gives mean seconds to contact capped at 20. "
            "Reward includes crashes, downtime and relaunches. Zero sends neutral commands, which still produce "
            "lift. Trim uses known rotor wiring and physical parameters. Expert uses simulator state."
        ),
    ]
    seen = set()
    for panel, names in data["panels"].items():
        cases = [k for k in names if k not in seen]
        seen.update(cases)
        report.append(f"## [{panel}](hover-panel/{panel}.json.gz)")
        rows = []
        for case in cases:
            r = controllers[case]["all"]
            rows.append(
                (
                    case,
                    f"{r['reward_1s']:.3f}",
                    f"{r['reward']:.3f}",
                    f"{r['first_s']:.2f}",
                    r["clear_5s"],
                    r["clear"],
                    r["stable_1s"],
                    r["stable_5s"],
                    r["sustained_5s"],
                    r["sustained"],
                    f"{r['score']:.3%}",
                )
            )
        report.append(
            table(
                "Controller|Reward 1 s|Reward 20 s|First (s)|Clear 5 s|Clear 20 s|Streak ≥1 s|Streak ≥5 s|"
                "Hold to 5 s|Hold to 20 s|Score",
                rows,
            )
        )
    report.extend(
        (
            "## Reproduction",
            (
                "Run `python -m lab.continual.loop.hover_panel` for offline validation and the table. "
                "Use `--json` for both delays separately and per-visit pre-contact means and peaks averaged over "
                "nonempty trajectories. The archived rows retain each visit."
            ),
            (
                f"Use `--replay {PARENT} --delay 0 --batch 0` for the first eight starts. "
                "Omit the delay and batch for all 64 visits. References and capacity models replay from the checkout. "
                "Other controllers require `--sprint-root DIR` with the original public checkpoints under "
                "`DIR/<sprint>/control-<lesson>.npz`. Offline validation checks their [screen manifests](local-study/screens/) "
                "without requiring those weights."
            ),
        )
    )
    return "\n\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true")
    mode.add_argument("--replay", metavar="CONTROLLER")
    parser.add_argument("--sprint-root", type=Path)
    parser.add_argument("--delay", type=int, choices=DELAYS)
    parser.add_argument("--batch", type=int, help="Zero-based index of eight contiguous starts")
    args = parser.parse_args()
    if args.replay is not None:
        count = replay(args.replay, sprint_root=args.sprint_root, delay=args.delay, batch=args.batch)
        print("Replayed", count, "public hover visits")
    elif any(x is not None for x in (args.sprint_root, args.delay, args.batch)):
        parser.error("Replay options require --replay")
    else:
        data = summary()
        if args.json:
            print(json.dumps(data, indent=2, allow_nan=False))
        else:
            print(results(data), end="")


if __name__ == "__main__":
    main()
