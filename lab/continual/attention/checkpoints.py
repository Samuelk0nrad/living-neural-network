"""Run the 84 frozen controller combinations on the shared development visits only."""

import hashlib
import json
from functools import partial
from itertools import product

from .. import (
    control_selection,
    demo,
    file_trials,
    history_check,
    latency_check,
    scale_current,
    screen,
    transfer_check,
)
from ..run import arguments, run
from . import trust

SOURCE = trust.FOLDER / "data/checkpoints.json"
SEEDS = tuple(range(88000, 88016))
RULES = ("fixed8", "adaptive")
TIMINGS = ("trials", "delayed")
BODIES = screen.BODIES
FAILURES = transfer_check.FAILURES
FILES = {
    **{i: f"latency-selection/ends-4-{i}.npz" for i in range(340, 346)},
    **{i: f"repro/control/control-ends-{i}.npz" for i in range(460, 472)},
    **{i: f"repro/motion/motion-base-{i}.npz" for i in range(480, 492)},
    **{i: f"repro/history-check/history-ends-{i}.npz" for i in range(520, 532)},
}
TRANSFORM = partial(control_selection.transform, mode="radius-square")
# SHA-256 of the ordered 'init sha256\n' list from the original archives.
MANIFEST = "2890f9bc604517caa2baeba35496739f747052751ae61811a9fa68784bff55d2"


def source(init):
    return screen.ROOT / FILES[init]


def known_hashes():
    """Checked-in identities for the development fits, history study and live default."""
    hashes = {
        row["init"]: row["sha256"]
        for row in json.loads(scale_current.SOURCE.read_text())["runs"]
        if row["case"] == scale_current.DEFAULT
    }
    hashes.update(
        {
            row["init"]: row["sha256"]
            for row in json.loads(history_check.SOURCE.read_text())["runs"]
            if row["case"] == "original"
        }
    )
    for i in (341, 460):
        published = file_trials.fingerprint(file_trials.FOLDER / file_trials.FILES[i][0])
        if hashes.setdefault(i, published) != published:
            raise ValueError(f"Different published weights for {i}")
    return hashes


def verify_manifest(hashes):
    """Verify every file identity even when only the saved visits are available."""
    manifest = "".join(f"{i} {hashes[i]}\n" for i in FILES).encode()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("The controller files differ from the original archives")


def verify_files():
    hashes = known_hashes()
    for init, name in FILES.items():
        digest = file_trials.fingerprint(source(init))
        if hashes.setdefault(init, digest) != digest:
            raise ValueError(f"Wrong controller weights for {init}")
        if name.startswith("repro/"):
            original = screen.ROOT / name.removeprefix("repro/")
            if original.exists() and digest != file_trials.fingerprint(original):
                raise ValueError(f"Reproduced weights do not match the original file for {init}")
    verify_manifest(hashes)
    return hashes


def settings():
    return {
        "seeds": SEEDS,
        "files": FILES,
        "rules": RULES,
        "timings": TIMINGS,
        "bodies": BODIES,
        "failures": FAILURES,
        "ticks": 4,
        "decisions": 250,
        "proposals": 5000,
        "mode": "radius-square",
        "penalty": 0.001,
    }


def measure(init, seed, digest):
    if init not in FILES or seed not in SEEDS or file_trials.fingerprint(source(init)) != digest:
        raise ValueError("Expected a designated development file and shared start")
    base = demo.load(source(init), centered=True)
    pair = []
    for rule in RULES:
        model = trust.configure(base, rule)
        trials = []
        for timing in TIMINGS:
            rewards, counts = [], []
            for name in BODIES:
                trial = latency_check.rollout(
                    model, screen.body(name, seed), name, seed, timing, 4, transform=TRANSFORM
                )
                if trial["decisions"] != 250 or trial["proposals"] != 5000:
                    raise ValueError("Changed the control budget")
                rewards.append(trial["mean"])
                if name in FAILURES:
                    counts.append(trial["crashes"])
                elif trial["crashes"]:
                    raise ValueError("Unexpected failure outside the three scored mechanisms")
            trials.append([rewards, counts])
        pair.append(trials)
    return {"init": init, "seed": seed, "sha256": digest, "pair": pair}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    checks = verify_files()
    jobs = [(i, s, checks[i]) for s, i in product(SEEDS, FILES)]
    run(args, jobs, measure, **settings())
