"""Recheck the collaborator's fixed single-step directions using this project's physics.

Only the direction vectors are inputs to the replay. The recorded rewards are
used for comparison after each visit. The extra fall counter is archival.
"""

import argparse
import hashlib
import io
from dataclasses import replace

import numpy as np

from . import archive, cohort, coverage

FOLDER = cohort.FOLDER / "lookback"
SOURCES = {
    "dirs-look.npz": "d664d1dbbd25f92aeca9bbd1f831dc52a14571c56060b9fff653af20554e3637",
    "fd-look-001.npz": "f6a80f60efe224d6a6b935e0f5fc91abad000be74d03475c0731efa834b7a7bd",
}
FIT, STREAM, PARAMETERS = 1240, 7700009, 101640
GROUPS, LENGTH, LIVES = 16, 4, 80


def verified(name):
    payload = (FOLDER / name).read_bytes()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if fingerprint != SOURCES[name]:
        raise ValueError(f"{name} has unexpected SHA-256 {fingerprint}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load():
    directions = verified("dirs-look.npz")
    scores = verified("fd-look-001.npz")
    names = scores["names"].tolist()
    steps = scores["hs"]
    if (
        set(scores) != {"names", "hs", "signs", "kinds", "ref", "res"}
        or names != list(directions)
        or names != ["now", "cut16", "cut8", "decay"]
        or steps.tolist() != [0.001]
        or scores["signs"].tolist() != [1, -1]
        or scores["kinds"].tolist() != ["carry", "falls"]
        or scores["ref"].shape != (GROUPS * LENGTH, 2)
        or scores["res"].shape != (GROUPS * LENGTH, len(names), len(steps), 2, 2)
        or not all(np.isfinite(scores[k]).all() for k in ("ref", "res"))
    ):
        raise ValueError("Unexpected look-back panel")
    for label, direction in directions.items():
        if (
            direction.shape != (PARAMETERS,)
            or direction.dtype != np.float32
            or not np.isclose(np.mean(direction**2, dtype=np.float64), 1.0, rtol=2e-6)
            or not np.isfinite(direction).all()
        ):
            raise ValueError(f"Bad direction {label}")
    return directions, scores


def validate():
    if {p.name for p in FOLDER.glob("*.npz")} != set(SOURCES):
        raise ValueError("Unexpected look-back files")
    load()
    if (
        archive.digest(coverage.path("parent", FIT))
        != "a5338b9754b1479adf0624921b1346ba6a72af4cb0b1683b6f3a2ee1ca97b37a"
    ):
        raise ValueError("The fixed parent changed")
    return {str((FOLDER / name).relative_to(cohort.FOLDER)): digest for name, digest in SOURCES.items()}


def estimates(scores):
    """Average four correlated windows before estimating variability across groups."""
    effects = scores["res"][..., 0, :, 0].reshape(GROUPS, LENGTH, len(scores["names"]), 2).mean(axis=1)
    forward, reverse = effects.transpose(2, 0, 1)
    odd, even = (forward - reverse) / 2, (forward + reverse) / 2
    values = np.stack((forward, reverse, odd, even, odd - odd[:, :1]), axis=-1)
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(GROUPS)


def compare(values, saved, label):
    """Compare every archived float, including signed zeros, and locate the first mismatch."""
    actual = np.asarray(values, dtype="<f8")
    expected = np.asarray(saved, dtype="<f8")
    if actual.shape != (LENGTH,) or actual.shape != expected.shape:
        raise ValueError(f"{label} has incompatible windows")
    errors = np.flatnonzero(actual.view("<u8") != expected.view("<u8"))
    if len(errors):
        i = errors[0]
        raise ValueError(f"{label} window {i} computed {actual[i]:.17g}, archived {expected[i]:.17g}")


def replay(directions, scores, count):
    import torch

    from . import online
    from .cell import Loop
    from .gradient_share import draw_digest
    from .rigs import Windows, boundary

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.set_flush_denormal(True):
        raise RuntimeError("CPU denormal handling unavailable")
    torch.random.default_generator.manual_seed(FIT)
    cfg = replace(coverage.schedule("lag", FIT), stream=STREAM, auxiliary=0.0, sensors=8, motors=2, bound=0.0)
    parent = coverage.model("parent", FIT)
    if (
        coverage.PARENT != "long_changing"
        or parent.count != PARAMETERS
        or (cfg.batch, cfg.steps, cfg.clock, cfg.variety) != (LIVES, 64, "online", 12)
    ):
        raise ValueError("Unexpected controller or physical practice settings")
    print("Long Changing", FIT, archive.digest(coverage.path("parent", FIT)), flush=True)
    net = Loop(parent.width, attention=parent.attention, change=parent.change, time_feature=parent.time_feature)
    net.requires_grad_(False)
    if tuple(dict(net.named_parameters())) != ("mix.weight", "mix.bias", "read.weight", "read.bias"):
        raise ValueError("Parameter order changed")
    initial = torch.from_numpy(np.concatenate([a.ravel() for a in parent.arrays]))
    sizes = [p.numel() for p in net.parameters()]

    def visit(group, vector):
        # Reseed and rebuild the complete four-window visit for every sign.
        # Only the independent random draws should match the reference.
        for p, segment in zip(net.parameters(), vector.split(sizes), strict=True):
            p.copy_(segment.reshape_as(p))
        sequence = Windows(net, cfg, coverage.setting("lag"))
        raw, fingerprints = [], []
        for offset in range(LENGTH):
            env, state = sequence.draw(16 * group + offset)
            if (state is None) != (offset == 0):
                raise ValueError("Broken state continuation")
            fingerprints.append(draw_digest(env).tobytes())
            captured = []
            _, _, rewards, _ = online.trajectory(
                net, env, cfg, entry=state, price=env.price, draws=env.draws, record=captured.append
            )
            sequence.entry = boundary(captured[0], sequence.case)
            # Keep each life separate until subtracting its own baseline. The
            # objective also includes a reading fee, which this score excludes.
            raw.append(rewards.mean(dim=0).squeeze(-1))
        return raw, fingerprints

    checked = 0
    with torch.no_grad():
        for group in range(count):
            rows = slice(group * LENGTH, (group + 1) * LENGTH)
            baseline, inputs = visit(group, initial)
            compare([x.mean().item() for x in baseline], scores["ref"][rows, 0], f"group {group} parent")
            for i, (name, direction) in enumerate(directions.items()):
                vector = torch.from_numpy(direction)
                for j, magnitude in enumerate(scores["hs"]):
                    for k, sign in enumerate(scores["signs"]):
                        # Two float32 operations, avoiding fused multiply-add or cumulative perturbations.
                        shift = torch.mul(vector, float(magnitude) * int(sign))
                        result, draws = visit(group, torch.sub(initial, shift))
                        label = f"group {group} {name} h={magnitude} sign={sign}"
                        if draws != inputs:
                            raise ValueError(f"Different exogenous draws for {label}")
                        paired = [(a - b).mean().item() for a, b in zip(result, baseline, strict=True)]
                        compare(paired, scores["res"][rows, i, j, k, 0], label)
                        checked += LENGTH
            print(f"Verified group {group + 1}/{count}", flush=True)
    print(f"Bitwise match for {count * LENGTH} parent rewards and {checked} paired window differences.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Also reproduce the 576 windows with the CPU training code"
    )
    args = parser.parse_args()
    validate()
    directions, scores = load()
    means, errors = estimates(scores)
    print("Reward changes, mean ± standard error across 16 groups of 80 rigs")
    print("Method | Forward | Reverse | Half-difference | Half-sum | Difference in half-differences vs 64")
    for name, row, se in zip(directions, means, errors, strict=True):
        print(name, *(f"{v:+.8f} ± {e:.8f}" for v, e in zip(row, se, strict=True)), sep=" | ")
    if args.replay:
        replay(directions, scores, GROUPS)


if __name__ == "__main__":
    main()
