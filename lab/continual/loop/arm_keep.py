"""Frozen checkpoints on the public matched three- and five-joint arm reaches.

Supply --weight once per checkpoint to create a fresh NPZ. With the same
weights, --verify checks identities and --replay repeats every visit. Supply
only the NPZ to print Markdown offline. --label filters the report only.
"""

import argparse
import hashlib
import io
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from lab.continual.loop import policy, reach_switch
from lab.continual.loop import reach_many as reach
from lab.continual.loop import reach_matched as matched
from lab.continual.loop.tables import table

# Fingerprint of the seeds and targets from matched.read(), for standalone reporting.
START_SHA = "4365ed3fb1764aef4992b27b7b410b9d164100dbd7241b237ad1999d2c086a5d"
N, BOOT, BOOT_SEED = 53, 8192, 6016100
TICKS = 2 * reach.T
HEADER = {
    "version": 1,
    "source_panel": matched.DIGEST,
    "fields": reach.FIELDS,
    "arms": matched.ARMS,
    "controls": ("zero", "random"),
    "radius": reach.RADIUS,
    "late_ticks": reach.LATE,
    "ticks": TICKS,
    "ms": round(1000 * reach.arm.DT),
    "bootstrap_seed": BOOT_SEED,
    "resamples": BOOT,
}


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid arm reach {label}")


def _label(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)


def _ids(weights):
    _require(weights and all(_label(k) for k in weights), "labels")
    return {name: hashlib.sha256(raw).hexdigest() for name, raw in weights.items()}


def _digest(data):
    digest = hashlib.sha256()
    for key in sorted(data.keys() - {"digest"}):
        a = data[key]
        dtype = a.dtype.newbyteorder("<")
        digest.update(f"{key} {dtype.str} {a.shape}\n".encode())
        digest.update(np.ascontiguousarray(a, dtype=dtype))
    return digest.hexdigest()


def _collect(weights):
    ids = _ids(weights)
    panel = matched.read()
    seeds, targets = panel["seeds"], panel["targets"]
    data = {k: np.asarray(v) for k, v in HEADER.items()}
    data.update(seeds=seeds, targets=targets, labels=np.array(list(ids)), sha256=np.array(list(ids.values())))
    worlds = []
    baseline = []
    for m in matched.ARMS:
        world, _ = reach._world(m, seeds)
        world.targets = targets
        world.initial = world.sense()
        worlds.append(world)
        random = np.stack([np.random.default_rng([s, 49103]).uniform(-1, 1, (reach.T, m)) for s in seeds], 1)
        baseline.append(
            [
                reach._visit(world, seeds, k, tape=t)[0]
                for k, t in zip(HEADER["controls"], (np.zeros_like(random), random), strict=True)
            ]
        )
    data["baseline"] = np.array(baseline)
    full, rotated, inside = [], [], []
    for raw in weights.values():
        net, _ = policy.load(io.BytesIO(raw))
        visits = []
        for world in worlds:
            rows, commands = reach._visit(world, seeds, "full", net=net)
            control, _ = reach._visit(world, seeds, "rotated", tape=commands)
            # Replay ordinary commands on a copy to retain both 20 ms samples per packet.
            copy = deepcopy(world)
            distances = np.concatenate([copy.step(u) for u in commands])
            _require(np.array_equal(reach.arm.reward(distances), rows[:, reach.FIELDS.index("reward")]), "return")
            visits.append((rows, control, np.packbits(distances.T <= reach.RADIUS, axis=-1)))
        for bucket, arm_rows in zip((full, rotated, inside), zip(*visits, strict=True), strict=True):
            bucket.append(np.stack(arm_rows))
    # Model, arm, start, field (or packed 20 ms samples). The common baselines omit the model axis.
    data.update(full=np.stack(full), rotated=np.stack(rotated), inside=np.stack(inside))
    data["digest"] = np.array(_digest(data))
    return data


def _hits(data):
    return np.unpackbits(data["inside"], axis=-1, count=TICKS).astype(bool)


def _column(rows, name):
    return rows[..., reach.FIELDS.index(name)]


def _validate(data, weights=None):
    keys = HEADER.keys() | {"labels", "sha256", "seeds", "targets", "full", "rotated", "baseline", "inside", "digest"}
    _require(data.keys() == keys, "inventory")
    for k, v in HEADER.items():
        _require(np.array_equal(data[k], v) and data[k].dtype == np.asarray(v).dtype, k)
    names, sha = data["labels"], data["sha256"]
    _require(names.ndim == 1 and names.size and names.dtype.kind == "U" and sha.shape == names.shape, "names")
    _require(len(set(names)) == len(names) and all(_label(k) for k in names), "labels")
    _require(sha.dtype.kind == "U" and all(re.fullmatch("[0-9a-f]{64}", s) for s in sha), "sha256")
    if weights is not None:
        _require(dict(zip(names, sha, strict=True)) == _ids(weights), "checkpoint identity")
    a, f = len(matched.ARMS), len(reach.FIELDS)
    dims = (len(names), a, N)
    for k, shape, dtype in (
        ("seeds", (N,), np.int64),
        ("targets", (N, 2), float),
        ("full", (*dims, f), float),
        ("rotated", (*dims, f), float),
        ("baseline", (a, 2, N, f), float),
        ("inside", (*dims, TICKS // 8), np.uint8),
    ):
        x = data[k]
        _require(x.shape == shape and x.dtype == dtype and np.isfinite(x).all(), k)
    _require(reach_switch._digest({k: data[k] for k in ("seeds", "targets")}) == START_SHA, "matched starts")
    for k in ("full", "rotated", "baseline"):
        x = data[k]
        _require((abs(_column(x, "reward")) <= 1).all() and (_column(x, "peak_command") <= 1).all(), k)
        _require((_column(x, "best") <= _column(x, "worst")).all(), "distances")
    _require(not _column(data["baseline"][:, 0], "joint_path").any(), "zero movement")
    x = data["full"]
    _require(np.array_equal(_column(x, "power"), _column(data["rotated"], "power")), "rotated power")
    hits = _hits(data)
    _require(np.array_equal(hits.any(-1), _column(x, "best") <= reach.RADIUS), "touch")
    _require(np.array_equal(hits[..., -reach.LATE :].all(-1), _column(x, "worst") <= reach.RADIUS), "hold")
    _require(np.array_equal(hits.mean(-1), _column(x, "inside")), "inside fraction")
    _require(np.array_equal(data["digest"], _digest(data)), "checksum")
    return data


def validate(path, weights=None):
    """Check all records without loading a policy or simulating a visit."""
    try:
        with np.load(path, allow_pickle=False) as file:
            _require(len(file.files) == len(set(file.files)), "duplicate records")
            data = dict(file)
    except (zipfile.BadZipFile, EOFError, TypeError) as exc:
        raise ValueError("Invalid arm reach archive") from exc
    return _validate(data, weights)


def write(path, weights):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = _validate(_collect(weights), weights)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as file:
        np.savez_compressed(file, **data)
    return validate(path, weights)


def replay(path, weights):
    data = validate(path, weights)
    fresh = _collect({k: weights[k] for k in data["labels"].tolist()})
    _require(
        fresh.keys() == data.keys() and all(np.array_equal(fresh[k], v) for k, v in data.items()), "replay mismatch"
    )
    return data


def _interval(delta, draws, scale=1, digits=3):
    # Each resampled target retains both arm layouts and both checkpoints.
    paired = delta.mean(0) * scale
    lo, hi = np.quantile(paired[draws].mean(1), [0.025, 0.975])
    return f"{paired.mean():+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _selection(names, labels, reference):
    selected = list(names if labels is None else labels)
    _require(selected and len(set(selected)) == len(selected) and set(selected) <= set(names), "report labels")
    base = selected[0] if reference is None else reference
    _require(base in selected, "reference")
    return selected, base


def results(data, labels=None, reference=None):
    """Produce Markdown from a validated NPZ. Changes use the first selected label by default."""
    names = data["labels"].tolist()
    selected, base = _selection(names, labels, reference)
    ref = names.index(base)
    draws = np.random.default_rng(BOOT_SEED).integers(N, size=(BOOT, N))
    hits = _hits(data)
    scores = matched._outcomes(hits)
    held = scores["hold"].astype(float)
    reward = _column(data["full"], "reward")
    pooled, events, by_arm, sources = [], [], [], []

    def counts(rows):
        return ((_column(rows, "best") <= reach.RADIUS).sum(), (_column(rows, "worst") <= reach.RADIUS).sum())

    def row(m, name, rows, rotation="–"):
        return (
            m,
            name,
            *counts(rows),
            f"{_column(rows, 'late').mean():.3f}",
            f"{_column(rows, 'reward').mean():+.4f}",
            rotation,
        )

    for name in selected:
        i = names.index(name)
        h = hits[i]
        left = (h[..., :-1] & ~h[..., 1:]).any(-1)
        returned = (~h[..., :-1] & h[..., 1:]).sum(-1) + h[..., 0] > 1
        pooled.append(
            (
                name,
                *counts(data["full"][i]),
                f"{reward[i].mean():+.4f}",
                "–" if i == ref else _interval(held[i] - held[ref], draws, 100, 1),
                "–" if i == ref else _interval(reward[i] - reward[ref], draws),
            )
        )
        events.append(
            (
                name,
                scores["late_only"][i].sum(),
                scores["lost"][i].sum(),
                left.sum(),
                returned.sum(),
                scores["outside"][i].sum(),
            )
        )
        sources.append((name, data["sha256"][i]))
    for j, m in enumerate(matched.ARMS):
        for name in selected:
            i = names.index(name)
            touch, hold = counts(data["rotated"][i, j])
            by_arm.append(row(m, name, data["full"][i, j], f"{touch} / {hold}"))
        for k, control in enumerate(HEADER["controls"]):
            by_arm.append(row(m, f"{control} commands", data["baseline"][j, k]))

    return "\n\n".join(
        (
            "# Matched arm reaches",
            (
                f"Each checkpoint ran {N} public targets on both arms ({2 * N} visits). A touch requires one sample "
                f"within {reach.RADIUS:.2f} arm lengths. A hold requires all {reach.LATE} samples of the final second "
                f"inside. Reward averages 1 − 2 tanh(distance / 0.4) over {TICKS} samples in eight seconds."
            ),
            table("Checkpoint|Touch|Hold|Mean reward|Hold change, pp [95%]|Reward change [95%]", pooled),
            (
                f"Changes subtract {base}. Pointwise percentile intervals resample {N} targets {BOOT:,} times "
                f"(seed {BOOT_SEED}), keeping both layouts and checkpoints together. They exclude training variation."
            ),
            table("Joints|Controller|Touch|Hold|Final-second distance|Mean reward|Rotated touch / hold", by_arm),
            (
                "Rotated controls replay the same commands with cyclically shifted motors. The original controller received "
                "fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. "
                "Leaving and returning count visits with at least one such event."
            ),
            table(
                "Checkpoint|Too late|Touched in time, missed hold|Left|Returned|Finished outside after touch", events
            ),
            table("Checkpoint|SHA-256", sources),
            f"Public panel SHA-256 `{matched.DIGEST}`. Arm records SHA-256 `{data['digest']}`.",
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="portable visits.npz")
    parser.add_argument("--weight", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--label", action="append", help="report this label, repeat to select or reorder rows")
    parser.add_argument("--reference", help="subtract this selected label instead of the first row")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if (args.replay or args.verify) and not args.weight:
        parser.error("Supply all original --weight files")
    paths = {}
    for pair in args.weight:
        name, _, filename = pair.partition("=")
        if not _label(name) or not filename or name in paths:
            parser.error("Use a distinct public NAME=CHECKPOINT for every file")
        paths[name] = Path(filename)
    if paths:
        try:
            _selection(paths, args.label, args.reference)
        except ValueError as exc:
            parser.error(str(exc))
    weights = {k: path.read_bytes() for k, path in paths.items()}
    if not weights or args.verify:
        data = validate(args.out, weights or None)
    elif args.replay:
        data = replay(args.out, weights)
    else:
        data = write(args.out, weights)
    try:
        print(results(data, args.label, args.reference))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
