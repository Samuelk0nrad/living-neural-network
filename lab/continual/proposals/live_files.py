"""Portable Round 11 controllers. Live inference reads numeric weights only."""

import argparse
from pathlib import Path

import numpy as np

from .. import file_trials
from ..trust import live_files as rank_files
from . import controller, fit, horizon, spec

INIT = spec.FITS[0]
REFERENCE = "r10-rank"
PROPOSALS = {
    "direct-select": ("Direct", 2865, "Generate commands from past actions and outcomes.", "Direct"),
    "refine-slope": ("Refinement", 0, "Shift new commands using the ranks of nine probes.", "Refined"),
    "hybrid-utility": (
        "Hybrid",
        1969,
        "Generate commands from both the recent record and nine forecast probes.",
        "Hybrid",
    ),
    "solo": ("Direct alone", 2865, "Keep just zero alongside the direct generator’s commands.", "Direct"),
}
DIGESTS = {
    "direct-select": "232799edff6aa2df6261c9bda31691dd633ee0eda5e479f7520add9050d95d0e",
    "hybrid-utility": "469b12ff092abda10d4801180c08355cc1d0dcb451f2a23243665c9e31775363",
    "hold-direct-select": "e3223a3bdd4d9139c428283eec7358c08b5fa5caafbee788e0c69114d2a27775",
    "hold-hybrid-utility": "78ac99986f14bff3e9286ddfcfec5d2d0e4a1a44f5ff95f1a2a19a0e9d09ab8c",
    "release-direct-select": "e08159817cab715f09133eb10cb4a721c36bb9b7a6a23fb54aa222a629f1389d",
    "release-hybrid-utility": "d45dfb81487892d536f1a857bc1457e63b58496bb05940c2350f6817ccf0497d",
}
RANK = rank_files.SPECS[REFERENCE]


def _spec(case, label, size, text, source):
    file = f"live/{fit.source(case)}-{INIT}.npz" if size else RANK["file"]
    return {
        "label": f"{label} · 1020",
        "description": f"Experimental · training seed {INIT}. {text} Rank scores the final choices.",
        "file": file,
        "base_file": RANK["base_file"],
        "rank_file": RANK["file"],
        "parameters": RANK["parameters"] + size,
        "group": "Round 11 · Action generation",
        "report": "live.md",
        "reference": REFERENCE,
        "adaptive": True,
        "case": case,
        "sha256": DIGESTS.get(fit.source(case), RANK["sha256"]),
        "source": source,
        "kept": 1 if case == "solo" else 9,
    }


SPECS = {"r11-" + case: _spec(case, *args) for case, args in PROPOSALS.items()}
for variant, (target, recipe) in horizon.CASES.items():
    _, size, _, source = PROPOSALS[recipe]
    how = "holding one command" if target == "hold" else "coasting after the first 160 ms"
    SPECS["r11-" + variant] = {
        **_spec(recipe, f"{source} · {target.title()}", size, f"Trained on 640 ms of reward while {how}.", source),
        "group": "Round 11 · Longer training targets",
        "file": f"live/{variant}-{INIT}.npz",
        "sha256": DIGESTS[variant],
        "reference": "r11-" + recipe,
        "case": variant,
    }


def load(key, folder=spec.ROOT):
    row = SPECS[key]
    rank = rank_files.load(REFERENCE, folder)
    weights = {}
    if row["file"] != row["rank_file"]:
        path = folder / row["file"]
        if file_trials.fingerprint(path) != row["sha256"]:
            raise ValueError(f"Different Round 11 generator for {key}")
        with np.load(path, allow_pickle=False) as data:
            weights = dict(data)
        if fit.count(weights) + RANK["parameters"] != row["parameters"] or not all(
            np.isfinite(w).all() for w in weights.values()
        ):
            raise ValueError(f"Unexpected generator weights for {key}")
        for w in weights.values():
            w.setflags(write=False)
    case = row["case"]
    return controller.Controller(rank, horizon.CASES[case][1] if case in horizon.CASES else case, weights)


def install(folder=spec.ROOT, previous=rank_files.spec.FOLDER):
    """Make a self-contained Live 3D bundle from the verified numerical weights."""
    rank_files.load(REFERENCE, previous)
    sources = [previous / RANK[name] for name in ("base_file", "file")]
    for case, expected in DIGESTS.items():
        src = horizon.filename(INIT, case) if case in horizon.CASES else fit.file(INIT, case)
        if file_trials.fingerprint(src) != expected:
            raise ValueError(f"Different fitted generator for {case}")
        sources.append(src)
    for source in sources:
        path = Path(folder) / "live" / source.name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".npz.part")
        tmp.write_bytes(source.read_bytes())
        tmp.replace(path)


def check():
    for key in SPECS:
        load(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install", action="store_true")
    args = p.parse_args()
    if args.install:
        install()
    check()
    print(f"Checked {len(SPECS)} controllers with the same Rank weights at fit {INIT}")
