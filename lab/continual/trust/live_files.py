"""Install and inspect the first scheduled Round 10 models without a training cache at runtime."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from .. import file_trials
from ..adaptation import model
from ..attention.live_files import frozen
from . import relative, scoring, sequence, spec, switch

INIT = spec.FITS[0]
REPEAT = 1020
HASHES = {
    "original": "2d6e84781d8261c109e778efa22c6ed8721c376ac46ce20eba5e3640e814f8b0",
    "switch-value": "7eaece439245e2714cd1f8637ad4cc36a8195a60bb7fa3f51d1e0109c882cd61",
    "sequence-value": "0eeb244db5ebcc729363ed3ccdcd9a22dfac485bffda18c373c79ae406c23bc5",
    "relative-regret": "2dc51aafdfd7195d0daf3b6c8ee8d4796650e31e0b6867c766b97a32b02211f9",
    "sequence-margin": "4c29d78a91863e1faf2dfd4d14a35cf8e6b08b6c2b26682292a9491a40c82521",
    "relative-direction": "4bf703b98d8f66c8915ce2a0e17c893d5b2ffd564a70683961d847efaf37fc60",
    "switch-win": "385461480314b53ff454750cefae2912e350ed75b885b3a8663967f7e605a9a6",
}
FILES = {
    INIT: HASHES,
    REPEAT: {
        "original": "3da86ad2c24aba43622029aa84dea1075032bfe9b7deb2bf8fab1a6c28c113ff",
        "rank": "fa5da45fb4bb5ed704d15a9324477fe01e030ca2f5f342394b3bf09bae945e99",
        "noisy": "ae79f5966ceb9746a7b588868674108089bacd6522e79683c14dd2cc7deeee85",
    },
}
REPEAT_PAIRS = {"rank": "noisy", "noisy": "rank"}
BASE = model.RECIPES["original"].parameters
NORMALIZATION = {"mean", "scale", "unit", "row_scale", "spread_scale"}
# Each row gives the experimental group, name, extra trainable weights and viewer description.
LABELS = {
    "original": ("controls", "Original · 1000", 0, "Always apply the reward correction from recent outcomes."),
    "prior": (
        "controls",
        "Prior · 1000",
        0,
        "Use the initial reward estimate throughout the run. Motion still adapts.",
    ),
    "switch-value": (
        "models",
        "Switch by value",
        1205,
        "Choose between the prior and the correction by expected gain.",
    ),
    "sequence-value": (
        "models",
        "Sequence by value",
        493,
        "Learn one blend for all commands from the last 16 outcomes.",
    ),
    "relative-regret": (
        "models",
        "Relative ranking",
        801,
        "Blend each command separately to avoid costly ranking mistakes.",
    ),
    "sequence-margin": (
        "follow-ups",
        "Sequence by margin",
        493,
        "Learn the blend from how much each choice could lose.",
    ),
    "relative-direction": (
        "follow-ups",
        "Relative direction",
        817,
        "Also adjust each rank along the difference between the two estimates.",
    ),
    "switch-win": (
        "follow-ups",
        "Switch by wins",
        1205,
        "Choose by how often the correction wins, regardless of the size of the gain.",
    ),
    "rank": (
        "repeat",
        "Rank · 1020",
        801,
        "Standard ranking training. Compare with Noisy on the same predictor. Both see ordinary simulator feedback.",
    ),
    "noisy": (
        "repeat",
        "Noisy · 1020",
        801,
        "The ranker trained with extra noise in reward reports. Both models see ordinary simulator feedback here.",
    ),
}


def _spec(case, group, label, extra, text):
    repeat = case in REPEAT_PAIRS
    init = REPEAT if repeat else INIT
    source = "original" if case == "prior" else case
    reference = REPEAT_PAIRS.get(case, "prior" if case == "original" else "original")
    return {
        "label": label,
        "description": f"Experimental · training seed {init}. {text}",
        "file": f"live/{source}-{init}.npz",
        "base_file": f"live/original-{init}.npz",
        "parameters": BASE + extra,
        "group": "Round 10 · Experimental " + group,
        "report": "live.md",
        "reference": "r10-" + reference,
        "adaptive": case != "prior",
        "sha256": FILES[init][source],
        "case": case,
        # Both repeat controllers use full history and the same inference rule as relative ranking.
        "method": "relative-regret" if repeat else case,
        "init": init,
        "tag": "repeat-" if repeat else "",
    }


SPECS = {"r10-" + case: _spec(case, *fields) for case, fields in LABELS.items()}
BASE_FILE = SPECS["r10-original"]["file"]


def _checked(path, init, case):
    if file_trials.fingerprint(path) != FILES[init][case]:
        raise ValueError(f"Different Round 10 weights for {case} at fit {init}")
    return path


def load(key, folder=spec.FOLDER):
    """Check the identity of the fitted predictor separately from each learned rule."""
    row = SPECS[key]
    base = _checked(folder / row["base_file"], row["init"], "original")
    net = frozen(model.load(base, "original"), key, {"parameters": BASE})
    weights = {}
    if row["file"] != row["base_file"]:
        with np.load(_checked(folder / row["file"], row["init"], row["case"]), allow_pickle=False) as data:
            weights = dict(data)
        extra = sum(w.size for name, w in weights.items() if name not in NORMALIZATION)
        if BASE + extra != row["parameters"] or not all(np.isfinite(w).all() for w in weights.values()):
            raise ValueError(f"Unexpected learned rule for {key}")
        for w in weights.values():
            w.setflags(write=False)
    return scoring.Controller(net, scoring.Rule(row["method"], weights))


def trace(agent):
    """Read the actual pending choice before its outcome enters the model."""
    rule, j = agent.rule, agent.last_index
    history, menu = agent.history[None], agent.last_menu[None]
    count = int(menu[0, :, 0].sum())
    scores = rule.scores(history, menu)[0, :count]
    args = rule.case, rule.weights, history, menu
    prior, live = menu[0, j, 1::2]
    if rule.case in relative.CASES:
        # A centered ranking has no absolute next-reward interpretation.
        fraction, term = relative.components(*args)
        details = {
            "scoreKind": "rank",
            "correctionFraction": float(fraction[0, j]),
            "rankAdjustment": float(term[0, j]),
        }
        return scores, live, details
    if rule.case in sequence.CASES:
        alpha = float(sequence.weight(*args)[0])
    elif rule.case in switch.CASES:
        alpha = float(switch.uses_live(*args)[0])
    else:
        alpha = float(rule.case == "original")
    first = (1 - alpha) * prior + alpha * live
    return scores, first, {"scoreKind": "mean", "correctionFraction": alpha}


def install(cache, folder=spec.FOLDER):
    """Check both fits in full before replacing any installed file."""
    files = {}
    for init, sources in FILES.items():
        root = cache if init == INIT else cache / "repeat"
        for case in sources:
            path = model.path(root / "base", case, init) if case == "original" else root / str(init) / f"{case}.npz"
            files[folder / "live" / f"{case}-{init}.npz"] = _checked(path, init, case)
    for dest, path in files.items():
        if dest.is_file() and dest.read_bytes() == path.read_bytes():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".npz.part")
        shutil.copyfile(path, part)
        part.replace(dest)


def check(folder=spec.FOLDER):
    for key in SPECS:
        load(key, folder)


def expected(runs, key, plan):
    """Look up one scheduled visit, including the identity of both the base and scorer."""
    row = SPECS[key]
    case, init = row["case"], row["init"]
    digest = FILES[init]["original"]
    if row["file"] != row["base_file"]:
        digest = scoring.key(digest, case, row["sha256"])
    (run,) = [r for r in runs if (r["case"], r["init"]) == (case, init)]
    if (
        plan["delay"] not in (0, 40)
        or run["sha256"] != digest
        or tuple(run["recipe"]) != ("original", 4, case, "radius-square")
    ):
        raise ValueError(f"Different weights or recipe for {key}")
    field = "delayed" if plan["delay"] else "trials"
    (visit,) = [v for v in run[field] if (v["seed"], v["body"]) == (plan["seed"], plan["body"])]
    return visit


def check_visits(path=spec.FOLDER / "data/visits.json.gz", repeat_path=None):
    """Drive the live links in memory. The archive is optional for ordinary use."""
    from ...watch.experiment import Experiment
    from ..attention.live_check import trials

    runs = []
    for source in (path, repeat_path or Path(path).with_name("repeat-visits.json.gz")):
        with gzip.open(source, "rt") as file:
            runs.extend(json.load(file)["runs"])
    for plan in trials(spec.FOLDER, SPECS, "r10-"):
        records = {side: expected(runs, plan[side], plan) for side in ("model", "reference")}
        experiment = Experiment(**plan)
        counts = dict.fromkeys(records, 0)
        for _ in range(experiment.steps):
            frame = experiment.step()
            for side in records:
                counts[side] += frame[side]["count"]
        for side, record in records.items():
            row = frame[side]
            if (frame["number"], counts[side]) != (record["decisions"], record["proposals"]) or any(
                row[field] != record[field] for field in ("mean", "early", "late", "crashes")
            ):
                raise ValueError(f"Live visit disagrees with archive for {plan[side]} on {plan['body']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path, help="Install from this Round 10 cache before checking")
    parser.add_argument("--visits", action="store_true", help="Replay the live guide against both visit archives")
    args = parser.parse_args()
    if args.copy:
        install(args.copy)
    check()
    print(
        f"Checked {len(SPECS)} Round 10 controllers using {sum(map(len, FILES.values()))} files at fits {INIT} and {REPEAT}"
    )
    if args.visits:
        check_visits()
        print(f"Both sides of {len(SPECS)} live links reproduced the archived visits")
