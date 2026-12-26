"""Public single-motor hand forecasts and closed-loop arm reaches.

Use OUT.npz --measure to record, OUT.npz --replay to repeat with the same
weights, or OUT.npz alone to report offline. Repeat --extra NAME=WEIGHT.npz
with either simulation mode to append checkpoints to the public inventory.
"""

import argparse
import hashlib
import io
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from lab.continual.loop import (
    arm_keep,
    flight_budget,
    pair_probe,
    policy,
    reach_matched,
    screen_archive,
)
from lab.continual.loop import reach_many as reach
from lab.continual.loop.screen_results import ROOT
from lab.continual.loop.tables import table

FIT, N, FIRST, BATCH = 1241, 32, 6016900, 8
BOOT, BOOT_SEED, AMP = 8192, 6016999, 0.7
ARMS = (3, 5)
HISTORIES = ("random 16", "long_run 16", "long_run 64")
START_SHA = "1b802af4625aefaea3f5a475093bdec71a239bd924c1d6f8d2cea9b95347783a"
PLANAR = ("parent", "extended", "long_run")
FLIGHT = "course-flight-a-rattle"
STUDENTS = {
    FLIGHT: "long_run",
    "course-twin-a-rattle": "long_run",
    "follow-slim-a-fade": FLIGHT,
    "event-reverse-a-plain": FLIGHT,
    "course-broad-a-rattle": "long_run",
    "follow-mixed-a-practice": FLIGHT,
}
DEFAULTS = (*PLANAR, *STUDENTS)
HEADER = {
    "version": 1,
    "arms": ARMS,
    "histories": HISTORIES,
    "amplitude": AMP,
    "fields": reach.FIELDS,
    "step_ms": 40,
    "steps": reach.T,
    "radius": reach.RADIUS,
    "late_ticks": reach.LATE,
    "batch": BATCH,
    "draws": BOOT,
    "bootstrap_seed": BOOT_SEED,
}


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid hand response {label}")


def _student(name, digest, info):
    course, lesson = name.rsplit("-", 1)
    screen = screen_archive.load(ROOT / "screens" / f"{course}.json.gz")
    manifest = screen["manifest"]
    _require(screen["name"] == course and manifest["files"].get(f"control-{lesson}.npz") == digest, "screen weights")
    _require(
        manifest["parent"] == info.get("source")
        and manifest["study"]["seed"] == info["recipe"]["seed"]
        and manifest["study"]["goals"] == info["step"],
        "screen lineage",
    )


def _models(extra):
    """Check every public parent and manifest. Save identities without storing local filenames."""
    paths = {k: flight_budget.path(k, FIT) for k in PLANAR}
    paths.update({k: ROOT / "students" / f"{k}.npz" for k in STUDENTS})
    _require(all(arm_keep._label(k) and k not in paths for k in extra), "extra names")
    paths.update(sorted(extra.items()))
    nets, ids, parents, same = {}, {}, [], []
    for k, path in paths.items():
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        net, info = policy.load(io.BytesIO(raw))
        source = info.get("source", {})
        if k in PLANAR:
            flight_budget.model(k, FIT)
        elif k in STUDENTS:
            _student(k, digest, info)
            _require(source == ids[STUDENTS[k]], "student ancestry")
        elif Path(path).resolve().parent == (ROOT / "students").resolve():
            _student(Path(path).stem, digest, info)
        if k in ("extended", "long_run"):
            _require(all(source.get(key) == value for key, value in ids["parent"].items()), "planar ancestry")
        ids[k] = {"seed": info["recipe"].get("seed"), "step": info.get("step"), "sha256": digest}
        parents.append(source.get("sha256", ""))
        nets[k] = net
    reference = nets["long_run"]
    for net in nets.values():
        same.append(np.array_equal(net.read[1], reference.read[1]) and net.read_bias[1] == reference.read_bias[1])
    metadata = {
        "names": list(nets),
        "sha256": [v["sha256"] for v in ids.values()],
        "parents": parents,
        "same_head": same,
    }
    return nets, {k: np.asarray(v) for k, v in metadata.items()}


def _world(m, seeds, targets):
    world, _ = reach._world(m, seeds)
    world.targets = targets
    world.initial = world.sense()
    return world


def _panel():
    """Alternate target generators, then require a witness and a single-joint miss on both arms."""
    seeds = FIRST + np.arange(128)
    worlds = {m: reach._world(m, seeds) for m in ARMS}
    targets = np.where((np.arange(len(seeds)) % 2)[:, None], worlds[5][1]["targets"], worlds[3][1]["targets"])
    keep = np.ones(len(seeds), bool)
    poses = {}
    for m, (world, _) in worlds.items():
        links = reach.arm.links(world.angles[0])
        pivots = links.cumsum(0) - links
        radii = reach_matched._norm(links.sum(0) - pivots)
        bound = np.abs(reach_matched._norm(targets[:, None] - pivots) - radii).min(1)
        poses[m] = reach_matched._poses(targets, world.limits)
        keep &= (bound > reach.MISS) & np.isfinite(poses[m]).all(1)
    seeds, targets = seeds[keep][:N], targets[keep][:N]
    _require(arm_keep._digest({"seeds": seeds, "targets": targets}) == START_SHA, "generated starts")
    for m in ARMS:
        reach_matched._witness(_world(m, seeds, targets), seeds, poses[m][keep][:N])
    return seeds, targets


def _branch(world, readers):
    """Commit private sensor differences before computing any simulator labels."""
    n, m = world.angles.shape
    predicted = []
    order, signs = world.sensors
    for reader in readers:
        before = reader.h.copy()
        differences = []
        for axis in AMP * np.eye(m):
            u = np.broadcast_to(axis, (n, m))
            differences.append(reader.forecast(u)[0].astype(float) - reader.forecast(-u)[0].astype(float))
        _require(np.array_equal(reader.h, before), "mutated memory")
        # Undo sensor signs and ordering for scoring only. Motors stay in command order.
        signed = np.stack(differences, 1) * signs[:, None]
        predicted.append(np.take_along_axis(signed, order.argsort(1)[:, None], axis=-1))
    truth = pair_probe._physical(world, m, AMP, (1,))[0]
    return np.stack(predicted), truth[:, :m, :-1] - truth[:, m : 2 * m, :-1]


def _history(base, seeds, nets, tape, checks, *, replay=False):
    """All readers see identical packets. The long_run trajectory is also checked against its actor."""
    world = deepcopy(base)
    n, m = world.angles.shape
    readers = {k: policy.Stream(net, 3 * m + 2, m, seeds) for k, net in nets.items()}
    draws = [rng.uniform(-1, 1, (reach.arm.CYCLES, m)) for rng in readers["long_run"].rng]
    noise = np.stack(draws, 1)
    reward = np.zeros(n)
    outputs = []
    for t in range(max(checks) + 1):
        x = world.observe("full")
        for reader in readers.values():
            reader.receive(x, reward, elapsed=0.5 if t else 1.0, price=0.25, noise=noise[t // 2])
        if replay:
            _require(np.array_equal(readers["long_run"].proposal, tape[t]), "actor replay")
        if t in checks:
            outputs.append(_branch(world, readers.values()))
        if t == max(checks):
            break
        for reader in readers.values():
            reader.issue(tape[t])
        reward = reach.arm.reward(world.step(tape[t]))
    return outputs


def _block(m, seeds, targets, nets):
    base = _world(m, seeds, targets)
    visits, commands = zip(*(reach._visit(base, seeds, "full", net=net) for net in nets.values()), strict=True)
    fixed = np.stack([np.random.default_rng([s, 49103]).uniform(-1, 1, (16, m)) for s in seeds], 1)
    actor = commands[list(nets).index("long_run")]
    probes = _history(base, seeds, nets, fixed, (16,))
    probes += _history(base, seeds, nets, actor, (16, 64), replay=True)
    predicted, actual = map(np.stack, zip(*probes, strict=True))
    return np.stack(visits), predicted, actual


def _collect(nets, metadata):
    seeds, targets = _panel()
    data = {k: np.asarray(v) for k, v in HEADER.items()} | metadata | {"seeds": seeds, "targets": targets}
    for m in ARMS:
        blocks = [_block(m, seeds[i : i + BATCH], targets[i : i + BATCH], nets) for i in range(0, N, BATCH)]
        for key, axis, arrays in zip(
            ("visits", "predicted", "actual"), (1, 2, 1), zip(*blocks, strict=True), strict=True
        ):
            data[f"{key}{m}"] = np.concatenate(arrays, axis)
    data["digest"] = np.array(arm_keep._digest(data))
    return data


def _validate(data, metadata=None):
    arrays = {f"{k}{m}" for k in ("visits", "predicted", "actual") for m in ARMS}
    keys = {"names", "sha256", "parents", "same_head", "seeds", "targets", "digest"}
    _require(data.keys() == HEADER.keys() | keys | arrays, "inventory")
    for key, value in HEADER.items():
        _require(np.array_equal(data[key], value) and data[key].dtype == np.asarray(value).dtype, key)
    names, sha, parents = (data[key] for key in ("names", "sha256", "parents"))
    _require(
        names.ndim == 1
        and names.dtype.kind == "U"
        and tuple(names[: len(DEFAULTS)]) == DEFAULTS
        and len(set(names)) == len(names)
        and all(arm_keep._label(k) for k in names),
        "names",
    )
    _require(
        sha.shape == parents.shape == names.shape
        and sha.dtype.kind == parents.dtype.kind == "U"
        and all(re.fullmatch("[a-f0-9]{64}", s) for s in sha)
        and all(not p or re.fullmatch("[a-f0-9]{64}", p) for p in parents),
        "hashes",
    )
    ids = dict(zip(names, sha, strict=True))
    ancestry = dict(zip(names, parents, strict=True))
    expected = {"extended": "parent", "long_run": "parent", **STUDENTS}
    _require(all(ancestry[k] == ids[v] for k, v in expected.items()), "ancestry")
    _require(
        data["same_head"].shape == names.shape
        and data["same_head"].dtype == bool
        and data["same_head"][DEFAULTS.index("long_run")],
        "sensor head",
    )
    if metadata is not None:
        _require(all(np.array_equal(data[k], v) for k, v in metadata.items()), "checkpoint identity")
    _require(
        data["seeds"].shape == (N,)
        and data["seeds"].dtype == np.int64
        and data["targets"].shape == (N, 2)
        and data["targets"].dtype == float
        and arm_keep._digest({k: data[k] for k in ("seeds", "targets")}) == START_SHA,
        "starts",
    )
    h, k = len(HISTORIES), len(names)
    for m in ARMS:
        for key, shape in (
            ("visits", (k, N, len(reach.FIELDS))),
            ("predicted", (h, k, N, m, 3 * m + 2)),
            ("actual", (h, N, m, 3 * m + 2)),
        ):
            a = data[f"{key}{m}"]
            _require(a.shape == shape and a.dtype == float and np.isfinite(a).all(), key)
        actual = data[f"actual{m}"]
        _require((abs(actual) <= 2).all() and (np.square(actual[..., -2:]).sum((2, 3)) > 0).all(), "physical effects")
        rows = data[f"visits{m}"]
        _require(
            (abs(arm_keep._column(rows, "reward")) <= 1).all()
            and (arm_keep._column(rows, "best") <= arm_keep._column(rows, "worst")).all()
            and (arm_keep._column(rows, "peak_command") <= 1).all(),
            "control",
        )
    _require(np.array_equal(data["digest"], arm_keep._digest(data)), "checksum")
    return data


def read(path, metadata=None):
    """Check and rescore without loading weights, drawing targets or simulating a visit."""
    try:
        with np.load(path, allow_pickle=False) as file:
            _require(len(set(file.files)) == len(file.files), "duplicate entries")
            return _validate(dict(file), metadata)
    except (zipfile.BadZipFile, EOFError, TypeError) as exc:
        raise ValueError("Invalid hand response archive") from exc


def measure(path, extra=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    nets, metadata = _models(extra or {})
    data = _validate(_collect(nets, metadata), metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez_compressed(file, **data)
    return read(path, metadata)


def replay(path, extra=None):
    nets, metadata = _models(extra or {})
    data = read(path, metadata)
    fresh = _collect(nets, metadata)
    _require(
        fresh.keys() == data.keys() and all(np.array_equal(fresh[k], v) for k, v in data.items()), "replay mismatch"
    )
    return data


def _weights():
    """Column zero contains every target once. All other columns are paired bootstrap counts."""
    draws = np.random.default_rng(BOOT_SEED).integers(N, size=(BOOT, N))
    return np.column_stack((np.ones(N), np.stack([np.bincount(d, minlength=N) for d in draws], 1)))


def _totals(predicted, actual):
    """Preserve the target axis. Reduce over motor interventions and sensor coordinates."""
    y = actual[None]
    return tuple(
        a.sum((-1, -2))
        for a in (
            abs(y),
            np.sign(predicted) * y,
            y * y,
            predicted**2,
            (predicted - y) ** 2,
            (abs(predicted) - abs(y)) ** 2,
        )
    )


def _scores(totals, weights):
    """Pool scalar effects before taking ratios, retaining the relative effect sizes of the two arms."""
    mass, signed, energy, predicted, error, magnitude = (a @ weights for a in totals)
    _require((mass > 0).all() and (energy > 0).all(), "zero response")
    return {
        "direction": 50 * (1 + signed / mass),
        "skill": 1 - error / energy,
        "gain": np.sqrt(predicted / energy),
        "magnitude": np.sqrt(magnitude / energy),
    }


def _response(data, h, region, weights):
    parts = [_totals(data[f"predicted{m}"][h, ..., region], data[f"actual{m}"][h, ..., region]) for m in ARMS]
    return _scores(tuple(map(sum, zip(*parts, strict=True))), weights)


def _scale(data):
    rows = []
    for h, name in enumerate(HISTORIES):
        totals = np.zeros((3, 2))
        for m in ARMS:
            y = data[f"actual{m}"][h]
            for i, a in enumerate((y[..., : 2 * m], y[..., 2 * m : 3 * m], y[..., -2:])):
                totals[i] += [abs(a).sum(), np.square(a).sum()]
        shares = 100 * totals / totals.sum(0)
        rows.append((name, *(f"{v:.3f}" for v in shares.ravel())))
    return table("History|Angle abs %|Angle sq %|Speed abs %|Speed sq %|Hand abs %|Hand sq %", rows)


def _interval(values, i, j, precision):
    delta = values[i] - values[j]
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    return f"{delta[0]:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]"


def _pairs(data):
    names = data["names"].tolist()
    # Report student changes from the planar actor and distinct immediate parents in the panel.
    ref = names.index("long_run")
    index = {sha: i for i, sha in reversed(list(enumerate(data["sha256"])))}
    pairs = [(i, ref) for i in range(len(PLANAR), len(names))]
    for i, sha in enumerate(data["parents"]):
        if sha in index and index[sha] not in (i, ref):
            pairs.append((i, index[sha]))
    pairs.append((ref, names.index("extended")))
    pairs.append((names.index("course-broad-a-rattle"), names.index(FLIGHT)))
    return list(dict.fromkeys(pairs))


def results(data):
    """Produce Markdown from validated records alone. No policy, weight or simulator access."""
    names = data["names"].tolist()
    weights, pairs = _weights(), _pairs(data)
    visits = np.stack([data[f"visits{m}"] for m in ARMS])
    touch = arm_keep._column(visits, "best") <= reach.RADIUS
    held = arm_keep._column(visits, "worst") <= reach.RADIUS
    holds = held.mean(0) @ weights * (100 / N)
    reward = arm_keep._column(visits, "reward").mean(0) @ weights / N
    control = [
        (k, touch[:, i].sum(), held[0, i].sum(), held[1, i].sum(), held[:, i].sum(), f"{reward[i, 0]:+.4f}")
        for i, k in enumerate(names)
    ]
    sections = [
        "# Single-motor hand forecasts and arm control",
        (
            f"Each frozen controller attempted {N} common targets on both public arms. A touch requires one sample "
            f"within {reach.RADIUS:.2f} arm lengths. A hold requires all {reach.LATE} samples of the final second inside. "
            "Reward averages 1 − 2 tanh(distance / 0.4) over eight seconds. Only the direct policy controls the arm."
        ),
        table("Checkpoint|Touch|3-joint hold|5-joint hold|Hold|Mean reward", control),
        (
            f"Pointwise 95% percentile intervals use {BOOT:,} resamples of the {N} targets (seed {BOOT_SEED}), "
            "keeping both arms and all checkpoints together. They exclude training variation. Differences subtract "
            "the second checkpoint. These public probes cannot establish a causal role for the forecast readout."
        ),
        table(
            "Checkpoint|Subtract|Hold pp [95%]|Reward [95%]",
            [(names[i], names[j], _interval(holds, i, j, 1), _interval(reward, i, j, 3)) for i, j in pairs],
        ),
        "## Which sensors dominate each score?",
        (
            "Each reader received the same 16 random commands or the same first 16 or 64 commands from long_run. "
            f"From each state, branches applied +{AMP} and −{AMP} to one motor for 40 ms with all others zero. "
            "The table gives shares of the absolute and squared differences between the two resulting sensor packets. "
            "Absolute differences weight direction. Squared differences set the scale of skill and magnitude error. "
            "Angles include sine and cosine. Hand coordinates measure target minus fingertip."
        ),
        _scale(data),
        (
            "Direction weights sign agreement by absolute true change and gives forecast ties half credit. "
            "Skill is one minus squared error divided by squared true effect. Gain is forecast RMS divided by true RMS. "
            "Magnitude error is the RMS difference of absolute coordinate effects divided by true RMS. "
            "Perfect predictions score 100% direction, unit skill and gain, and zero magnitude error. "
            "The ratios pool coordinates and motors over both arms."
        ),
    ]
    for h, name in enumerate(HISTORIES):
        packet = _response(data, h, slice(None), weights)
        hand = _response(data, h, slice(-2, None), weights)
        rows = []
        for i, k in enumerate(names):
            row = [k]
            for metrics in (packet, hand):
                row.extend(
                    [
                        f"{metrics['direction'][i, 0]:.2f}",
                        f"{metrics['skill'][i, 0]:+.4f}",
                        f"{metrics['gain'][i, 0]:.3f}",
                    ]
                )
            rows.append((*row, f"{hand['magnitude'][i, 0]:.3f}"))
        changes = [
            (
                names[i],
                names[j],
                _interval(packet["direction"], i, j, 1),
                _interval(hand["direction"], i, j, 1),
                _interval(hand["magnitude"], i, j, 3),
            )
            for i, j in pairs
        ]
        sections += [
            f"## {name} commands",
            table(
                "Checkpoint|Packet direction %|Skill|Gain|Hand direction %|Hand skill|Hand gain|Hand magnitude error",
                rows,
            ),
            table("Checkpoint|Subtract|Packet pp [95%]|Hand pp [95%]|Hand magnitude error [95%]", changes),
        ]
    by_hash = {s: k for k, s in reversed(list(zip(names, data["sha256"], strict=True)))}
    sources = [
        (k, by_hash.get(parent, parent or "unknown"), "yes" if same else "no", sha)
        for k, parent, same, sha in zip(names, data["parents"], data["same_head"], data["sha256"], strict=True)
    ]
    sections += [
        "## Checkpoints",
        (
            f"Parent means long_changing-{FIT}. Extended and long_run are separate continuations from that parent. "
            "The sensor readout comparison checks the weights and bias against long_run. A shared readout can receive "
            "different recurrent states. Extra checkpoints report their recorded source when available."
        ),
        table("Checkpoint|Training parent|Same sensor readout|SHA-256", sources),
        f"Target SHA-256 `{START_SHA}`. Record SHA-256 `{data['digest']}`.",
    ]
    return "\n\n".join(sections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true", help="create a fresh public NPZ")
    mode.add_argument("--replay", action="store_true", help="repeat and check every record")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=WEIGHT.npz")
    args = parser.parse_args(argv)
    if args.extra and not (args.replay or args.measure):
        parser.error("Use --extra with --measure or --replay")
    extra = {}
    for pair in args.extra:
        name, _, filename = pair.partition("=")
        if not arm_keep._label(name) or not filename or name in DEFAULTS or name in extra:
            parser.error("Supply a distinct public NAME=WEIGHT.npz for each additional file")
        extra[name] = Path(filename)
    if args.measure:
        data = measure(args.out, extra)
    elif args.replay:
        data = replay(args.out, extra)
    else:
        data = read(args.out)
    print(results(data))


if __name__ == "__main__":
    main()
