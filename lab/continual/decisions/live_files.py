"""Six frozen fits for the selected architecture. Runtime needs no training or results files."""

import argparse
import json
import shutil
from pathlib import Path

from .. import file_trials
from ..attention import live_files, motion, scale
from . import data, selection, study

INIT = live_files.INIT
PREDICTOR = "small-attention"
HASHES = {
    "pairs": "8e8636d8c78eedbbacf536b2e782e761e9297cd419750efe9f59857a2eb2b486",
    "soft": "dad0366615750601ef7f8e05a79e7f8b47213f0a6dc0c7a5ad1502624de394bf",
    "regret": "768fe132570937c72b73e337a37c5e6e7f5942da469a27b885a91ec0b5da68e9",
    "effects": "4a1c088543ce35c15577277902197c94e2ee38d1354271c9c875504e4489414d",
    "zero": "39d4014da5717a92183c491398ed5f7fe9affbc2c7360eef3dd3f6fa0342733e",
    "original": "aa2d872cfaebd6edd6fd233918e507a5cf1d3eb3b10f026f80396ff78dd107e3",
}
LABELS = {
    "pairs": ("All pairs", "Learns the difference in reward between every pair of commands."),
    "soft": ("Soft ranking", "Learns which commands are near the top and how closely they compete."),
    "regret": ("Regret", "Penalizes competitors that look better than the measured best command."),
    "effects": ("Effects", "Compares both differences in movement and differences in reward."),
    "zero": ("Full sets vs zero", "Sees the same 21 commands, measuring reward differences against zero drive."),
    "original": ("Original training", "Sees one command against zero drive at more distinct states."),
}


def specs(model, hashes):
    if model not in study.MODELS or set(hashes) != LABELS.keys() or len(set(hashes.values())) != len(LABELS):
        raise ValueError("Expected one fixed architecture and six distinct checkpoints")
    return {
        "r8-" + method: {
            "label": label,
            "description": f"Demo · {model.replace('-', ' ')} · training seed {INIT}. {description}",
            "file": f"live/{method}-{model}-{INIT}.npz",
            "parameters": scale.dimensions(model)[2],
            "group": "Round 8 · Training on alternatives",
            "report": "live.md",
            "reference": "r8-original" if method == "zero" else "r8-zero",
            "adaptive": True,
            "sha256": hashes[method],
        }
        for method, (label, description) in LABELS.items()
    }


SPECS = specs(PREDICTOR, HASHES)


def load(key, folder=study.FOLDER):
    spec = SPECS[key]
    path = Path(folder) / spec["file"]
    if file_trials.fingerprint(path) != spec["sha256"]:
        raise ValueError(f"Different weights for {key}")
    net = scale.load(path, PREDICTOR, "adaptive")
    return live_files.frozen(net, key, spec)


def records(raw):
    """Only use development training seed 341, even if another file scores higher."""
    model = study.CASES[selection.summarize(raw)[2]][1]
    reference = live_files._record(selection.original_runs(), "original-" + model)
    runs = {m: live_files._record(raw["runs"], m + "-" + model) for m in data.METHODS}
    runs["original"] = reference
    return model, runs


def check(folder=study.FOLDER, *, verify=None, original=scale.OUTPUT, copy=False):
    if copy and verify is None:
        raise ValueError("Copying needs the original cache")
    folder = Path(folder)
    model, runs = records(json.loads((folder / "data/development.json").read_text()))
    if model != PREDICTOR or {k: v["sha256"] for k, v in runs.items()} != HASHES:
        raise ValueError("The live files must match the nominated architecture and its full comparison")
    for method, run in runs.items():
        key = "r8-" + method
        if verify is not None:
            directory = Path(original) if method == "original" else Path(verify) / method
            source = motion.checkpoint(directory, model, INIT)
            if file_trials.fingerprint(source) != run["sha256"]:
                raise ValueError(f"Different source file for {key}")
            if copy:
                path = folder / SPECS[key]["file"]
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".npz.part")
                shutil.copyfile(source, part)
                part.replace(path)
        load(key, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check all files against the published results")
    mode.add_argument("--copy", type=Path, help="Install from the development cache")
    parser.add_argument("--verify", type=Path, help="Check original files in the development cache as well")
    parser.add_argument("--original", type=Path, default=scale.OUTPUT, help="Round 7 scale cache for original training")
    args = parser.parse_args()
    if args.copy and args.verify:
        parser.error("--verify requires --check")
    check(verify=args.copy or args.verify, original=args.original, copy=bool(args.copy))
    print(f"Verified {len(SPECS)} Round 8 models using {PREDICTOR} at seed {INIT}.")
