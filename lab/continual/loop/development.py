"""Portable development measurements and exact pilot identities.

Only trajectory inputs and public simulation starts are required for replay.
Portable weight files contain no optimizer, simulator or temporary memory.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    archive,
    cohort,
    effects,
    exercises,
    joint,
    packets,
    reconsider,
    scale,
    slopes,
    wiring,
)
from .config import Recipe

ROOT = cohort.FOLDER / "development"
PROBES = ROOT / "trials"
DIRECT = {
    "develop": "a3072 b3072 c3840 d4096 e6912 f6912 g3072 h6144 i6144 j6144 k12288 m8192 o4096 o6144 p6144 q4096 s2304 s4096",
    "drive-pre": "j2048 t4096 j4096 t6144 j6144 t8192",
    "drive-u": "u2304 u4096",
    "aa-score": "aa6144 aa8192",
    "ab-score": "ab8192 ab12288 ab16384",
    "bh-score": "bh8192 bh12288 bh16384",
    "ac-score": "ac2048 ac4096 ac6144",
}
ONLINE = (
    "r",
    "v",
    "w",
    "ae",
    "ai",
    "aj",
    "ak",
    "al",
    "aq",
    "ar",
    "aw",
    "ax",
    "bc",
    "bd",
    "be",
    "bf",
    "bg",
    "bi",
    "bj",
    "bk",
    "bl",
)
PREDICTIVE = ("z", "ad", "af", "ah", "ag")
PRICE = ("w", "v", "ae", "aq", "ar", "bf", "bg", "bj", "bk", "bl")
DEPTH = ("af", "ag", "am", "an", "ao", "ap")
LATER = ("af", "ag")
PACKET_PILOTS = ("ay", "az", "ba", "bb")
AG_METHODS = "learned shuffled rotated flat no-motion no-reward rotate extra-0 extra-1 extra-2 extra-4 before-only after-only before-all after-all"
DEPTH_METHODS = "learned shuffled rotated flat exact extra-0 extra-3 exploration concentrated distributed"


@dataclass(frozen=True)
class Experiment:
    program: str
    models: tuple = ()
    args: str = ""


def plan():
    rows = {
        name: Experiment("drive", tuple(keys.split()), "--all --start 300100 --n 32") for name, keys in DIRECT.items()
    }
    rows.update(
        {
            "reference": Experiment("reference"),
            "scale": Experiment("scale"),
            "shift-metric": Experiment("shift", ("d4096", "e6912", "g3072", "f3840")),
            "n-wait": Experiment("compute", ("n2048",), "--study wait --n 32"),
            "recall": Experiment("exercises", exercises.RECALL, "recall"),
            "forecast": Experiment("exercises", exercises.REHEARSAL, "forecast"),
            "af-suffix": Experiment("suffix", ("af3072",)),
            "rejoin": Experiment("rejoin", ("w3072", "ae3072", "af3072", "ag3072")),
            "preference": Experiment("preference", ("w3072", "bc3072", "bd3072", "be3072")),
            "effects": Experiment("effects", effects.MODELS),
            "slopes": Experiment("slopes", slopes.MODELS),
            "joint": Experiment("joint", joint.MODELS),
            "credit": Experiment("joint", joint.MEMORY_MODELS, "--history"),
            "order": Experiment("joint", joint.ORDER_MODELS, "--order"),
            "correction": Experiment("joint", joint.CORRECTION_MODELS, "--correction"),
            "screen": Experiment("joint", joint.SCREEN_MODELS, "--screen"),
            "wiring": Experiment("wiring", wiring.PILOTS, "--starts " + " ".join(map(str, wiring.STARTS))),
            "reconsider": Experiment("reconsider", reconsider.MODELS),
            "x-charge": Experiment("path_check", ("x3072",), "--charge --methods learned shuffled even 3x1 3x2 3x3"),
            "x-charge-fresh": Experiment(
                "path_check", ("x3072",), "--charge --start 303100 --n 48 --methods learned shuffled even scramble 3x1"
            ),
        }
    )
    for name, key in (("l", "l4608"), ("n", "n2048")):
        rows[f"{name}-static"] = Experiment("compute", (key,), "--study static --n 32")
        rows[f"conf-{name}"] = Experiment("confidence", (key,), "--n 12")
    for letter in ONLINE:
        rows[f"{letter}-final"] = Experiment("streaming", (letter + "3072",), "--n 32")
    for letter in ("x", "y"):
        rows[f"{letter}-final"] = Experiment("path_check", (letter + "3072",))
    for letter in PRICE:
        key = letter + "3072"
        rows[key + "-opportunities"] = Experiment("opportunities", (key,))
        rows[key + "-reprice"] = Experiment("opportunities", (key,), "--reprice")
    for letter in LATER:
        key = letter + "3072"
        rows[key + "-later"] = Experiment("lookahead", (key,))
    for letter in DEPTH:
        rows[letter + "-depth"] = Experiment(
            "future_check", (letter + "3072",), "--start 314000 --methods " + DEPTH_METHODS
        )
    for letter in ("as", "at", "au", "av"):
        key = letter + "3072"
        methods = "learned shuffled rotated flat no-motion no-reward rotate extra-0 extra-3"
        if letter in ("au", "av"):
            methods += " swap-command"
        rows[letter + "-depth"] = Experiment("future_check", (key,), "--start 314000 --methods " + methods)
        rows[letter + "-suffix"] = Experiment("suffix", (key,), "--key " + key)
    rows["av-fresh"] = Experiment(
        "future_check",
        ("av3072",),
        "--start 320000 --n 64 --methods learned shuffled rotated flat no-motion no-reward rotate extra-0 swap-command",
    )
    for letter in PACKET_PILOTS:
        key = letter + "3072"
        rows[letter + "-packets"] = Experiment("packets", (key,), "--key " + key)
        if letter in ("ba", "bb"):
            for group in packets.REPEATS:
                rows[f"{letter}-tape-{group}"] = Experiment("packets", (key,), f"--key {key} --group {group}")
    for letter in PREDICTIVE:
        key = letter + "3072"
        rows[letter + "-isolated"] = Experiment(
            "future_check", (key,), "--methods " + AG_METHODS if letter == "ag" else ""
        )
        rows[letter + "-isolated-blind"] = Experiment("future_check", (key,), "--no-packet")
        rows[letter + "-truth"] = Experiment("future_check", (key,), "--methods learned flat exact")
    return rows


def command(name, folder, jobs, root=ROOT):
    e = plan()[name]
    dest = folder / (name + ".npz")
    cmd = [sys.executable, "-m", "lab.continual.loop." + e.program]
    if e.program == "exercises":
        cmd.extend([e.args, "--keys", *e.models, "--root", str(root)])
    elif e.program == "wiring":
        for k in e.models:
            cmd.extend(["--reader", k, str(exercises.checkpoint(k, root))])
        cmd.extend(e.args.split())
    elif e.program in ("suffix", "rejoin", "packets", "preference", "effects", "slopes", "joint", "reconsider"):
        cmd.extend(["--root", str(root), *e.args.split()])
    elif e.program in ("opportunities", "lookahead", "scale"):
        cmd.extend([*e.models, "--root", str(root), *e.args.split()])
    else:
        cmd.extend(str(exercises.checkpoint(k, root)) for k in e.models)
        cmd.extend(e.args.split())
    cmd += ["--out", str(folder if e.program in ("opportunities", "lookahead") else dest)]
    if e.program != "shift":
        cmd += ["--jobs", str(min(3, jobs) if e.program == "exercises" else jobs)]
    return cmd


def pilot_paths(root):
    # Include the parent checkpoint for the continuation studies.
    keys = {k for e in plan().values() for k in e.models} | {"w2048"}
    return {k: exercises.checkpoint(k, root) for k in sorted(keys)}


def checked_model(k, paths, identities):
    net, meta = exercises.model(k, paths[k].parents[1])
    cfg = Recipe(**meta["recipe"])
    cfg.shapes()
    if meta["history"][-1][0] != meta["step"] or not np.isfinite(meta["history"]).all():
        raise ValueError(f"History does not describe {k}")
    parent = meta.get("source")
    source = None
    if parent:
        source = identities.get(parent["sha256"])
        if source is None or parent["seed"] != cfg.seed or exercises.parts(source)[1] != parent["step"]:
            raise ValueError(f"Missing predecessor for {k}")
    return {
        "sha256": archive.digest(paths[k]),
        "parameters": net.count,
        "source": source,
        "report": meta["history"][0][0],
        "recipe": asdict(cfg),
    }


def index(root):
    paths = pilot_paths(root)
    ids = {archive.digest(path): k for k, path in paths.items()}
    pilots = {k: checked_model(k, paths, ids) for k in paths}
    curves = {}
    for case, seed, step in product(scale.CASES, scale.SEEDS, scale.POINTS):
        scale.read(case, seed, step, root)
        path = scale.directory(case, seed, root) / f"step-{step}.npz"
        curves[str(path.relative_to(root))] = archive.digest(path)
    trials = {}
    for name, experiment in plan().items():
        path = root / "trials" / (name + ".npz")
        with np.load(path, allow_pickle=False) as data:
            for field in data:
                a = data[field]
                if a.dtype.kind == "f" and not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite {name} field {field}")
            expected = [pilots[k]["sha256"] for k in experiment.models]
            if (
                "paths" in data
                and data["paths"].dtype.kind == "U"
                and [Path(p).parts[-2:] for p in data["paths"]] != [paths[k].parts[-2:] for k in experiment.models]
            ):
                raise ValueError(f"Unexpected checkpoint order in {name}")
            if (
                "paths" in data
                and data["paths"].dtype.kind != "U"
                and (data["paths"].ndim or int(data["paths"]) != pilots[experiment.models[0]]["recipe"]["fork"])
            ):
                raise ValueError(f"Unexpected path count in {name}")
            if "source" in data and expected != [str(data["source"])]:
                raise ValueError(f"Different source for {name}")
            if "sources" in data and not np.array_equal(data["sources"], expected):
                raise ValueError(f"Different sources for {name}")
        trials[name] = {
            "sha256": archive.digest(path),
            "program": experiment.program,
            "models": list(experiment.models),
            "args": experiment.args,
        }
    return {"pilots": pilots, "scale": curves, "trials": trials}


def copy_once(src, dst):
    if dst.exists():
        if archive.digest(src) != archive.digest(dst):
            raise ValueError(f"Existing measurement differs from {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.with_suffix(".part").write_bytes(src.read_bytes())
    dst.with_suffix(".part").replace(dst)


def save(cache=cohort.CACHE, root=ROOT):
    for src in pilot_paths(cache).values():
        copy_once(src, root / src.relative_to(cache))
    for case, seed, step in product(scale.CASES, scale.SEEDS, scale.POINTS):
        src = scale.directory(case, seed, cache) / f"step-{step}.npz"
        copy_once(src, root / src.relative_to(cache))
    for k in plan():
        copy_once(cache / f"{k}.npz", root / "trials" / f"{k}.npz")
    metadata = index(root)
    (root / "index.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def validate(root=ROOT):
    metadata = json.loads((root / "index.json").read_text())
    if index(root) != metadata:
        raise ValueError("Changed development measurements, recipe or file identity")
    return metadata


def verify(name, path, root=ROOT):
    """Allow small arithmetic differences, but compare complete trajectories' summary fields."""
    with np.load(root / "trials" / f"{name}.npz", allow_pickle=False) as a, np.load(path, allow_pickle=False) as b:
        if set(a) != set(b):
            raise ValueError("Unexpected replayed fields for " + name)
        for k in a:
            x, y = a[k], b[k]
            location = k == "paths" and x.dtype.kind == "U" and y.dtype.kind == "U"
            if x.shape != y.shape or (not location and x.dtype != y.dtype):
                raise ValueError(f"{name} {k} shape or data type changed")
            if location:
                if [Path(s).parts[-2:] for s in x] != [Path(s).parts[-2:] for s in y]:
                    raise ValueError("Different replayed checkpoints")
            elif x.dtype.kind == "f":
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-8, equal_nan=False, err_msg=f"{name} {k}")
            else:
                np.testing.assert_array_equal(x, y, err_msg=f"{name} {k}")


def replay(names, folder, jobs):
    if folder.resolve() == PROBES.resolve():
        raise ValueError("Use a separate folder for new measurements")
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / (name + ".npz")
        if not path.exists():
            subprocess.run(command(name, folder, jobs), check=True)
        verify(name, path)
        print("Verified", name, flush=True)


def fit(k, folder):
    """Retrain one pilot using its documented frozen parent, if any."""
    from . import train

    data = validate()["pilots"][k]
    parent = exercises.checkpoint(data["source"], ROOT) if data["source"] else None
    if folder.resolve() in (ROOT.resolve(), cohort.CACHE.resolve()):
        raise ValueError("Use a new folder for training")
    train.fit(
        Recipe(**data["recipe"]),
        exercises.checkpoint(k, folder).parent,
        initial=parent,
        report=data["report"],
        stop=exercises.parts(k)[1],
        resume=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--save", action="store_true")
    action.add_argument("--replay", nargs="+", choices=["all", *plan()])
    action.add_argument("--fit", choices=pilot_paths(ROOT))
    p.add_argument("--folder", type=Path, default=cohort.CACHE / "recheck")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    if args.save:
        save()
    if args.fit:
        fit(args.fit, args.folder)
    else:
        validate()
        if args.replay:
            replay(plan() if "all" in args.replay else args.replay, args.folder, args.jobs)
