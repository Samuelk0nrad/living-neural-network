"""Fixed seed-341 demonstrations. Loading a model never reads a results archive or training cache."""

import argparse
import json
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import file_trials
from . import density, horizon, scale, trust

INIT = 341
BASE_FILE = Path("../round-6/ends-4-341.npz")
BASE_SHA256 = "b8b628fa8778b0ca329be925d2dc8e05cae639bac6d555b9ebb389ba14c2a7d5"

_TRAINING = "Round 7 · Training changes"
_SIZE = "Round 7 · Model size"
_GOALS = "Round 7 · Sensors and goals"
_MEMORY = "Round 7 · Memory"


class _Demo(NamedTuple):
    study: str
    case: str
    group: str
    label: str
    reference: str
    description: str
    parameters: int
    sha256: str

    def spec(self):
        return {
            "label": self.label,
            "description": f"Demo · training seed {INIT}. {self.description}",
            "file": f"live/{self.case}-{INIT}.npz",
            "parameters": self.parameters,
            "group": self.group,
            "report": "horizon-results.md" if self.study == "horizon" else f"{self.study}.md",
            "reference": self.reference,
            "adaptive": self.study not in ("horizon", "memory"),
            "sha256": self.sha256,
        }


# The same training seed represents each recipe, regardless of its development rank.
_DEMOS = {
    "r7-wide": _Demo(
        "width",
        "inverse-largest-signed",
        _TRAINING,
        "Width-scaled steps",
        "r7-wide-base",
        "The widest signed model took smaller training steps in layers with more inputs.",
        1075130,
        "13309fe2a8878a348ccdc6884fdb0a10cd59aa6fcd41be284ff11eff2930f94a",
    ),
    "r7-practice": _Demo(
        "volume",
        "repeat-large-attention",
        _TRAINING,
        "Extra practice",
        "r7-large-attention",
        "Large attention revisited the same simulated examples 64 times in larger batches.",
        276602,
        "d241186d24211c221c4a80bbcdbe805104ce798b9c85e39a230d4fa24b86b817",
    ),
    "r7-direction": _Demo(
        "physics",
        "direction-attention",
        _TRAINING,
        "Motor direction",
        "r7-attention",
        "In half the training visits, commands could turn the direction of motor force.",
        4073,
        "a71f2520d45ca2df9d770674005660bc5edc864009c8e499cb60407a47dcafbe",
    ),
    "r7-signed": _Demo(
        "scale",
        "small-signed",
        _TRAINING,
        "Signed memory",
        "adaptive",
        "The small model can add or subtract past responses when predicting movement.",
        4073,
        "07684a3f5501c52747e6a7f907d71ccfb8db902e5b1ab1e40eb70ad988b09dfa",
    ),
    "r7-small": _Demo(
        "scale",
        "small-original",
        _SIZE,
        "Small",
        "adaptive",
        "The original 4,058-weight design trained on 32,768 simulated visits.",
        4058,
        "bdf3200ff6cfb6217949ae1d6f83c079a65b303fdad6e0f43b9bc6a55ce90426",
    ),
    "r7-medium": _Demo(
        "scale",
        "medium-original",
        _SIZE,
        "Medium",
        "r7-small",
        "A wider version of Small trained on the same visits with the same number of updates.",
        49818,
        "5503f7a150d8f98f52937394bc5f667d2f5b9eab5d84917b92cc97d1b5e5fb61",
    ),
    "r7-attention": _Demo(
        "scale",
        "small-attention",
        _SIZE,
        "Small attention",
        "r7-small",
        "Each proposed command guides attention over the last eight movement responses.",
        4073,
        "aa2d872cfaebd6edd6fd233918e507a5cf1d3eb3b10f026f80396ff78dd107e3",
    ),
    "r7-large-attention": _Demo(
        "scale",
        "large-attention",
        _SIZE,
        "Large attention",
        "r7-attention",
        "A wider predictor uses the same eight-step attention window as Small attention.",
        276602,
        "43f73d71aaf74b84a77ada9745eca6b83e82ab050e7784766bb37116431c04e5",
    ),
    "r7-wide-base": _Demo(
        "scale",
        "largest-signed",
        _SIZE,
        "Wide baseline",
        "r7-signed",
        "The widest signed model used the original training step size.",
        1075130,
        "bdc62692c5514244aa856afd921badc6114c49beec337abfdf96c1fd70ee00c7",
    ),
    "r7-sensors": _Demo(
        "density",
        "expanded-features-signed",
        _GOALS,
        "More sensors",
        "r7-signed",
        "Training used up to 36 related readings and learned how to combine them as sensor count changed.",
        4097,
        "d677e66486db945b22176b9ea312b13d8c79f2cdb0b1e144c80945716ef154b5",
    ),
    "r7-goals": _Demo(
        "twins",
        "source-labels-small-signed",
        _GOALS,
        "Alternate goals",
        "r7-signed",
        "Some training visits carried a second reward based on a different pair of sensors.",
        4073,
        "5023ae6c3e58cacf747195184da67915c673c808f6da1ddb3af352095995c931",
    ),
    "r7-mirror": _Demo(
        "twins",
        "opposite-contrast-small-signed",
        _GOALS,
        "Mirrored goals",
        "r7-signed",
        "Training compared how the same commands scored against a target and its mirror image.",
        4073,
        "f63ed14dbb6157268698d3642dd29b07c7018db13e90235d828a6082b6d50aeb",
    ),
    "r7-history8": _Demo(
        "horizon",
        "signed-8",
        _MEMORY,
        "8-step memory",
        "r7-history32",
        "Signed memory uses up to eight movements and eight rewards after training on long visits.",
        4073,
        "10d699001d2fd00e1b71570395a11884a9181df131095c0cf3ce8f64ea98cfd8",
    ),
    "r7-history32": _Demo(
        "horizon",
        "signed-32",
        _MEMORY,
        "32-step memory",
        "r7-history8",
        "Signed memory uses up to 32 movements and the latest eight rewards.",
        4073,
        "c1f014c11acb5773457dad55428766080af142a6f954f0bffc0aff6d3a022c24",
    ),
    "r7-history128": _Demo(
        "horizon",
        "signed-128",
        _MEMORY,
        "128-step memory",
        "r7-history8",
        "Signed memory uses up to 128 movements and the latest eight rewards.",
        4073,
        "215ebf77bd9d5e98cb8c021190da5d2810cc9e383e9ac5c1f1b34e76a532e507",
    ),
    "r7-transformer": _Demo(
        "memory",
        "attention",
        _MEMORY,
        "Reward transformer",
        "selected",
        "A transformer weighs up to 18 recent outcomes for the original Round 6 predictor.",
        5367,
        "e189c72747ec10976b647d2bce31e1cc5fc0354b171595307aae50ce1da487b8",
    ),
}
SPECS = {key: demo.spec() for key, demo in _DEMOS.items()}


def _location(demo):
    """Resolve the original cache subdirectory and model name inside the numeric archive."""
    study, case = demo.study, demo.case
    if study in ("width", "twins", "physics", "volume"):
        from . import learning, physics_study, volume

        cases = {"physics": physics_study.CASES, "volume": volume.CASES, **learning.CASES}
        variant, model = cases[study][case]
        return Path(study) / variant, model
    return Path("trust" if study == "memory" else study), case


def load(key, folder=trust.FOLDER):
    """Load the original predictor and feedback rule with read-only weights."""
    demo, spec = _DEMOS[key], SPECS[key]
    path = Path(folder) / spec["file"]
    if file_trials.fingerprint(path) != spec["sha256"]:
        raise ValueError(f"Different weights for {key}")
    if demo.study == "memory":
        base = Path(folder) / BASE_FILE
        if file_trials.fingerprint(base) != BASE_SHA256:
            raise ValueError("Different Round 6 base for the reward transformer")
        net = trust.load(base, demo.case, path.parent, INIT)
    elif demo.study == "horizon":
        net = horizon.load(path, demo.case)
    elif demo.study == "density":
        net = density.load(path, demo.case)
    else:
        net = scale.load(path, _location(demo)[1], "adaptive")
    history = horizon.CASES[demo.case][1] if demo.study == "horizon" else 8
    return frozen(net, key, spec, history=history, reward_window=8 if demo.study == "horizon" else 18)


def frozen(net, key, spec, *, history=8, reward_window=18):
    """Validate the actual viewer configuration as well as the bytes on disk."""
    if (
        sum(w.size for w in net.weights) != spec["parameters"]
        or net.history != history
        or net.reward_window != reward_window
        or net.penalty != 0.001
        or any(not np.isfinite(w).all() for w in net.weights)
    ):
        raise ValueError(f"Unexpected predictor for {key}")
    for w in net.weights:
        w.setflags(write=False)
    return net


def _record(rows, case):
    matches = [r for r in rows if r["init"] == INIT and r["case"] == case]
    if len(matches) != 1:
        raise ValueError(f"Expected one archived record for {case} {INIT}")
    return matches[0]


def check(folder=trust.FOLDER, *, verify=None, copy=False):
    """Check training and assessment identities. Optionally install or compare the original files."""
    if copy and verify is None:
        raise ValueError("Copying needs the original cache")
    folder = Path(folder)
    archives = {}
    for key, demo in _DEMOS.items():
        study, case = demo.study, demo.case
        if study not in archives:
            archives[study] = json.loads((folder / "data" / f"{study}.json").read_text())
        raw = archives[study]
        run = _record(raw["runs"], case + "/adaptive" if study == "scale" else case)
        trained = _record(raw["training"], case) if SPECS[key]["adaptive"] else run
        if (
            trained["parameters"] != demo.parameters
            or run["weights" if study == "memory" else "sha256"] != demo.sha256
            or (study == "memory" and run["source"] != BASE_SHA256)
            or (study != "memory" and trained["sha256"] != demo.sha256)
        ):
            raise ValueError(f"Archive disagrees with {key}")
        if verify is not None:
            directory, model = _location(demo)
            source = Path(verify) / directory / f"{model}-{INIT}.npz"
            if file_trials.fingerprint(source) != demo.sha256:
                raise ValueError(f"Different source checkpoint for {key}")
            if copy:
                target = folder / SPECS[key]["file"]
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_suffix(".npz.part")
                shutil.copyfile(source, part)
                part.replace(target)
        load(key, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check all demo files against the published results")
    mode.add_argument("--copy", type=Path, metavar="CACHE", help="Copy original checkpoints from a Round 7 cache")
    parser.add_argument("--verify", type=Path, metavar="CACHE", help="Also verify original cache files with --check")
    args = parser.parse_args(argv)
    if args.copy and args.verify:
        parser.error("--verify requires --check")
    check(verify=args.copy or args.verify, copy=bool(args.copy))
    print(f"Verified {len(SPECS)} Round 7 demonstrations at seed {INIT}.")


if __name__ == "__main__":
    main()
