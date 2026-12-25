"""Compare the viewer's fixed files on fresh paired groups of starts. No new training seeds."""

import argparse
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from ...watch.experiment import MODELS, Pilot
from .. import command_interval, latency_results, motor_switch, practice_results, ring
from ..adaptation.results import PROTECTED
from ..trust import installed as previous
from ..trust import live_files as rank_files
from ..trust import scoring
from . import archive, cohort, guards, live_files, statistics, streaming

ROOT = cohort.FOLDER / "installed"
FILE = ROOT / "visits.npz"
STARTS = np.arange(680000, 680096).reshape(12, 8)
CONTROLS = ("fit460", "rank")
NEW = ("physics", "parent", "visible", "fixed", "changing", "mixed")
CASES = (*CONTROLS, *NEW)
PRESETS = {"fit460": "candidate", "rank": "r10-rank", "physics": "r12-joint", **{k: "r12-" + k for k in NEW[1:]}}
TESTS = {k + "-" + ref: (k, ref) for k, ref in product(NEW, CONTROLS)}
PROTECTED_OUTCOMES = (*practice_results.GUARDS, "long", "change", *PROTECTED)
SHAPES = {
    "values": (len(archive.BODIES), 2, 5),
    "lag": (2, len(streaming.MAIN), 4),
    "switch": (len(motor_switch.BODIES), 4),
    "goals": (len(ring.FAMILIES), 4),
    "moving": (2,),
    "actions": (len(archive.BODIES), 2),
    "menus": (len(archive.BODIES), 2),
}


def direct_file(case, agent):
    if case == "physics":
        return 1240, live_files.DIGESTS["post-physics"]
    return 201260, live_files.GOAL_DIGESTS[case]


@dataclass(frozen=True)
class Comparison:
    """Files and starts for one independent comparison using the same two references."""

    file: Path
    starts: np.ndarray
    presets: dict[str, str]
    direct_file: Callable[[str, live_files.Live], tuple[int, str]]

    def __post_init__(self):
        if self.cases[:2] != CONTROLS or not self.new or any(self.presets[k] != PRESETS[k] for k in CONTROLS):
            raise ValueError("Both original references must precede the direct controllers")
        if self.starts.shape != STARTS.shape or np.unique(self.starts).size != STARTS.size:
            raise ValueError("Expected twelve groups of eight distinct starts")

    @property
    def cases(self):
        return tuple(self.presets)

    @property
    def new(self):
        return self.cases[len(CONTROLS) :]

    @property
    def tests(self):
        return {k + "-" + ref: (k, ref) for k, ref in product(self.new, CONTROLS)}


def original():
    return Comparison(FILE, STARTS, PRESETS, direct_file)


def identities(study=None):
    """Pin the precise feedback schedules and both files behind Rank's scoring rule."""
    study = study or original()
    out = {}
    for case, key in study.presets.items():
        p = MODELS[key]
        menu = case in CONTROLS
        setup = ("centered", "budget", "radius-square", "p0.001") if menu else ("loop", "none", "continuous", "none")
        if (
            not p.installed()
            or (p.kind, p.menu_type, p.sampling, p.calibration) != setup
            or p.ticks != 4
            or not p.immediate
            or p.cautious
            or p.gpu_spec is not None
            or p.research_id != (None if case == "fit460" else key)
        ):
            raise ValueError(f"Different installed policy or timing for {key}")
        agent = p.load("frozen", 0)
        digest = archive.digest(p.path)
        record = {"model": key, "file": p.file, "sha256": digest, "interval_ms": 80 if menu else 40}
        if case == "fit460":
            if digest != previous.HASHES[previous.DEFAULT] or p.reward_history is not None:
                raise ValueError("Different Fit 460 controller")
            record.update(seed=460, parameters=sum(v.size for v in agent.model.weights))
        elif case == "rank":
            spec = rank_files.SPECS[key]
            if spec["init"] != 1020 or spec["case"] != "rank" or agent.rule.case != "relative-regret":
                raise ValueError("Different installed Rank controller")
            base = archive.digest(p.folder / spec["base_file"])
            record.update(
                seed=1020,
                parameters=spec["parameters"],
                base_file=spec["base_file"],
                base_sha256=base,
                method=agent.rule.case,
                source=scoring.key(base, "rank", digest),
            )
        else:
            seed, expected = study.direct_file(case, agent)
            if (
                digest != expected
                or agent.spec["seed"] != seed
                or not agent.full
                or not agent.online
                or agent.paths
                or agent.private is not None
            ):
                raise ValueError(f"Different direct controller for {key}")
            record.update(seed=seed, parameters=agent.model.count)
        out[case] = record
    return out


def native(case, seed, body, delay, *, presets=PRESETS):
    """Use the actual viewer pilot, including the 40 ms motor change within an 80 ms frame."""
    if delay not in archive.DELAYS:
        raise ValueError("Unexpected motor timing")
    pilot = Pilot([body], presets[case], "frozen", seed, False, delay=delay // 20)
    return window(pilot, case, seed, 0)


def window(pilot, case, seed, visit, *, trace=None):
    """Keep the live body, pending commands and controller across successive rounds."""
    pilot.enter(0)
    schedule = pilot.schedule(seed, visit)
    if len(schedule) != 250:
        raise ValueError("Unexpected motor timing")
    commands, menus = [], []
    for draw in schedule:
        row = pilot.advance(draw, False)
        if trace is not None:
            trace(row)
        if case in CONTROLS:
            if draw[0] or row["count"] not in (19, 21):
                raise ValueError("The live menu budget changed")
            menus.append(draw[2])
        else:
            if draw is not None or row["calls"] != 2 or not row["fullRate"]:
                raise ValueError("Missing or unexpected real packet")
            commands.append(row["firstAction"])
        commands.append(row["action"])
    actions = np.asarray(commands, dtype="<f8")
    menu = ""
    if menus:
        options = np.concatenate(menus).astype("<f8", copy=False)
        if len(options) != 5000:
            raise ValueError("Incomplete proposals")
        menu = hashlib.sha256(options.tobytes()).hexdigest()
    values = [row[f] for f in archive.RESULTS[:-1]] + [float(np.mean(actions**2))]
    return values, hashlib.sha256(actions.tobytes()).hexdigest(), menu


def measure(item, *, presets=PRESETS):
    case, seed = item
    visits = [native(case, seed, b, d, presets=presets) for b, d in product(archive.BODIES, archive.DELAYS)]
    values, actions, menus = (
        np.asarray(v).reshape(SHAPES[k])
        for k, v in zip(("values", "actions", "menus"), zip(*visits, strict=True), strict=True)
    )
    key = presets[case]
    if case in CONTROLS:
        # "rank" routes the existing guard harness through the budgeted menu.
        # The preset itself chooses the command with its own frozen weights.
        net, regime = previous.Preset(key), "rank"
    else:
        net, regime = MODELS[key].load("frozen", seed).model, "full"
    lag, switch, goals, moving = guards.trials(net, regime, seed)
    return {
        "values": values,
        "actions": actions,
        "menus": menus,
        "lag": lag,
        "switch": switch,
        "goals": goals,
        "moving": moving,
    }


def metadata(study=None):
    study = study or original()
    return {
        "identities": json.dumps(identities(study), sort_keys=True),
        "cases": study.cases,
        "seeds": study.starts,
        "bodies": archive.BODIES,
        "primary": streaming.MAIN,
        "delays": archive.DELAYS,
        "fields": archive.RESULTS,
        "scenarios": guards.SCENARIOS,
        "lag_fields": guards.LAG,
        "wire_bodies": motor_switch.BODIES,
        "wire_fields": guards.SWITCH,
        "families": ring.FAMILIES,
        "goals_fields": guards.GOALS,
        "moving_fields": ("score", "cross"),
        "protected": PROTECTED_OUTCOMES,
        "tests": tuple(study.tests),
        "duration_ticks": command_interval.DURATION,
    }


def check(data, study=None):
    study = study or original()
    meta = metadata(study)
    if set(data) != meta.keys() | SHAPES.keys() or any(
        np.asarray(v).dtype != np.asarray(data[k]).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different installed files, conditions or starts")
    for k, shape in SHAPES.items():
        x = data[k]
        if x.shape != (len(study.cases), *study.starts.shape, *shape):
            raise ValueError(f"Unexpected installed axes for {k}")
        if k in ("menus", "actions"):
            required = x if k == "actions" else x[: len(CONTROLS)]
            if x.dtype != np.dtype("U64") or any(
                len(str(d)) != 64 or len(bytes.fromhex(str(d))) != 32 for d in required.flat
            ):
                raise ValueError(f"Incomplete {k} fingerprints")
        elif x.dtype != np.float64 or not np.isfinite(x).all() or np.max(abs(x[..., :3])) > 1.00001:
            raise ValueError(f"Invalid installed outcomes for {k}")
        elif k in ("values", "lag") and ((x[..., 3] < 0).any() or (x[..., 3] % 1).any()):
            raise ValueError("Invalid failure counts")
        elif k in ("switch", "goals") and np.max(abs(x[..., 3])) > 1.00001:
            raise ValueError(f"Invalid installed outcomes for {k}")
    power = data["values"][..., 4]
    if (power < 0).any() or (power > 1.00001).any():
        raise ValueError("Invalid motor power")
    menus = data["menus"]
    if (menus[2:] != "").any() or (menus[0] != menus[1]).any() or (menus[0, ..., 0] != menus[0, ..., 1]).any():
        raise ValueError("Mismatched or unexpected proposals")
    rows = dict(zip(study.cases, data["values"].transpose(0, 1, 3, 4, 2, 5), strict=True))
    signals = guards.signals(study.cases, rows, *(data[k] for k in ("lag", "switch", "goals", "moving")))
    return rows, signals


def read(study=None):
    study = study or original()
    with np.load(study.file, allow_pickle=False) as t:
        data = dict(t)
    return data, *check(data, study)


def validate(study=None):
    study = study or original()
    read(study)
    if set(study.file.parent.rglob("*.npz")) != {study.file}:
        raise ValueError("Unexpected installed trial archive")
    return {str(study.file.relative_to(cohort.FOLDER)): archive.digest(study.file)}


def evaluate(jobs, *, replay=False, study=None):
    study = study or original()
    if jobs < 1:
        raise ValueError("Expected a positive worker count")
    if not replay and study.file.exists():
        raise FileExistsError("Use --replay to verify existing measurements")
    recorded = read(study)[0] if replay else None
    meta = metadata(study)
    tasks = list(product(study.cases, study.starts.ravel().tolist()))
    results = []
    with ProcessPoolExecutor(jobs) as pool:
        for n, data in enumerate(pool.map(partial(measure, presets=study.presets), tasks), 1):
            results.append(data)
            if n % 32 == 0:
                print("Installed", n, len(tasks), flush=True)
    measured = {
        k: np.stack([r[k] for r in results]).reshape(len(study.cases), *study.starts.shape, *shape)
        for k, shape in SHAPES.items()
    }
    check({**meta, **measured}, study)
    if recorded is None:
        archive.output(study.file, **meta, **measured)
    else:
        for k, v in measured.items():
            if not np.array_equal(recorded[k], v):
                raise ValueError(f"Different installed results for {k}")


def summary(study=None):
    study = study or original()
    return summarize(study, *read(study))


def summarize(study, data, rows, signals):
    tests = statistics.compare(rows, study.tests)
    safety = {}
    for name, (case, ref) in study.tests.items():
        changes = {k: statistics.effect(v, signals[ref][k]) for k, v in signals[case].items()}
        for d, key in enumerate(("main", "delayed")):
            changes[key] = statistics.effect(
                rows[case][:, statistics.MAIN, d, :, 0], rows[ref][:, statistics.MAIN, d, :, 0]
            )
        counts = {"original": statistics.counts(rows[ref], 0), case: statistics.counts(rows[case], 0)}
        decision = latency_results.adoption({"original": changes}, counts, case, PROTECTED)
        decision["passed"] = decision.pop("promote")
        safety[name] = {"decision": decision, "changes": changes}
    both = {
        k: all(tests[n]["passed"] and safety[n]["decision"]["passed"] for n, (c, _) in study.tests.items() if k == c)
        for k in study.new
    }
    return {
        "identities": json.loads(data["identities"].item()),
        "starts": study.starts.tolist(),
        "tests": tests,
        "records": {k: statistics.summary(x) for k, x in rows.items()},
        "means": {k: {m: float(v.mean()) for m, v in row.items()} for k, row in signals.items()},
        "guards": safety,
        "both": both,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--evaluate", action="store_true")
    action.add_argument("--replay", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    evaluate(args.jobs, replay=args.replay)
    print(validate())
