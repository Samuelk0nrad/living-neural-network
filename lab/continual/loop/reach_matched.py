"""Re-score the public matched reaches or replay the two arms from frozen checkpoints."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, capacity, cohort, reach_many, reach_switch
from lab.continual.loop import arm_probe as arm

ROOT = cohort.FOLDER / "local-study" / "reach-matched"
ARMS, FITS = (3, 5), reach_many.FITS
POSE_SEED, BOOT_SEED, DRAWS, BOOT = 5012700, 5012701, 4096, 4096
T, LATE, RADIUS, MISS = reach_many.T, reach_many.LATE, reach_many.RADIUS, reach_many.MISS
WINDOWS = ("through_touch", "last_second")
MOTION = ("potential", "free", "executed", "path", "progress", "coast")
DIGEST = "78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865"


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid matched reach {label}")


def path(root=ROOT):
    return root / "visits.npz"


def _header():
    return {
        "version": 1,
        "arms": ARMS,
        "fits": FITS,
        "sources": json.dumps(reach_switch._sources(), sort_keys=True),
        "parent_digests": [reach_many.DIGESTS[m] for m in ARMS],
        "pose_seeds": [[POSE_SEED, m] for m in ARMS],
        "pose_draws": DRAWS,
        "bootstrap_seed": BOOT_SEED,
        "resamples": BOOT,
        "ticks": 2 * T,
        "ms": round(1000 * arm.DT),
        "late_ticks": LATE,
        "radius": RADIUS,
        "miss": MISS,
        "fields": reach_many.FIELDS,
        "windows": WINDOWS,
        "motion_fields": MOTION,
    }


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _poses(targets, limits):
    """Sample the other joints, then solve the triangle for shoulder and middle joint."""
    m = len(limits)
    j = m // 2
    poses = np.random.default_rng([POSE_SEED, m]).uniform(*limits.T, (DRAWS, m))
    poses[:, [0, j]] = 0
    poses[0] = 0
    links = np.exp(1j * poses.cumsum(1)) / m
    a, b = links[:, :j].sum(1), links[:, j:].sum(1)
    result = np.full((len(targets), m), np.nan)
    for i, (x, y) in enumerate(targets):
        goal = x + 1j * y
        cosine = (abs(goal) ** 2 - abs(a) ** 2 - abs(b) ** 2) / (2 * abs(a) * abs(b))
        for sign in (1, -1):
            elbow = _wrap(sign * np.arccos(cosine.clip(-1, 1)) + np.angle(a) - np.angle(b))
            base = _wrap(np.angle(goal) - np.angle(a + b * np.exp(1j * elbow)))
            valid = np.flatnonzero(
                (abs(cosine) <= 1)
                & (limits[j, 0] <= elbow)
                & (elbow <= limits[j, 1])
                & (limits[0, 0] <= base)
                & (base <= limits[0, 1])
            )
            if len(valid):
                k = valid[0]
                result[i] = poses[k]
                result[i, [0, j]] = base[k], elbow[k]
                break
    return result


def _witness(w, seeds, poses):
    _check(((w.limits[:, 0] <= poses) & (poses <= w.limits[:, 1])).all(), "pose limits")
    _check(np.allclose(arm.links(poses).sum(1), w.targets, atol=1e-13, rtol=0), "target pose")
    order, signs = w.motors
    speed = (poses - w.angles) / (80 * 2 * arm.DT * arm.JOINT_SPEED)
    tape = np.zeros((T, *speed.shape))
    tape[:80] = np.take_along_axis(speed * signs, order.argsort(1), axis=1)
    rows, _ = reach_many._visit(w, seeds, "witness", tape=tape)
    worst = rows[:, reach_many.FIELDS.index("worst")]
    _check(worst.max() < 1e-12, "feasibility")
    return worst


def _panel():
    """Selection uses only original targets, circle bounds and feasible poses."""
    parent = {m: reach_many.read(m) for m in ARMS}
    origin = np.repeat(ARMS, reach_many.N)
    seeds = np.concatenate([reach_many.STARTS[m] + np.arange(reach_many.N) for m in ARMS])
    targets = np.vstack([parent[m]["targets"] for m in ARMS])
    bounds, poses = [], {}
    for m in ARMS:
        w, _ = reach_many._world(m, seeds)
        segments = arm.links(w.angles[0])
        pivots = segments.cumsum(0) - segments
        radii = _norm(segments.sum(0) - pivots)
        bounds.append(abs(_norm(targets[:, None] - pivots) - radii).min(1))
        poses[m] = np.empty((len(seeds), m))
        poses[m][origin == m] = parent[m]["poses"]
        poses[m][origin != m] = _poses(targets[origin != m], w.limits)
    bounds = np.stack(bounds)
    passed = (bounds > MISS).all(0)
    keep = passed & np.logical_and.reduce([np.isfinite(poses[m]).all(1) for m in ARMS])
    data = {
        "seeds": seeds[keep],
        "origin": origin[keep],
        "targets": targets[keep],
        "bounds": bounds[:, keep],
        "no_witness": seeds[passed & ~keep],
    }
    worlds = {}
    for m in ARMS:
        w, _ = reach_many._world(m, data["seeds"])
        w.targets = data["targets"]
        w.initial = w.sense()
        worlds[m] = w
        data[f"poses_{m}"] = poses[m][keep]
        data[f"error_{m}"] = _witness(w, data["seeds"], poses[m][keep])
    data["initial"] = np.stack([_norm(worlds[m].offset()) for m in ARMS])
    return data, worlds, parent


def _packet(q, previous, command, end, limits, target):
    """Use the line integral of the hand Jacobian along the observed joint chord."""
    a = arm.DT / arm.LAG
    old = arm.DT * ((1 - a) + (1 - a) ** 2) * previous
    fresh = arm.DT * (a + (2 - a) * a) * command
    dq = end - q
    turn = dq.cumsum(1)
    heading = q.cumsum(1) + turn / 2
    derivative = np.sinc(turn / (2 * np.pi)) * np.exp(1j * heading) * 1j / q.shape[1]
    jac = derivative[:, ::-1].cumsum(1)[:, ::-1]
    limb = jac * dq
    hand = arm.links(end).sum(1) - arm.links(q).sum(1)
    _check(np.allclose(limb.sum(1), hand[:, 0] + 1j * hand[:, 1], atol=2e-14, rtol=0), "hand vector")

    def distance(pose):
        return _norm(target - arm.links(pose).sum(1))

    start = distance(q)
    return np.stack(
        (
            (abs(jac) * (abs(old) + abs(fresh))).sum(1),
            (abs(jac) * abs(old + fresh)).sum(1),
            abs(limb).sum(1),
            abs(limb.sum(1)),
            start - distance(end),
            start - distance(np.clip(q + old, *limits.T)),
        ),
        axis=-1,
    )


def _windows(hit):
    """Include the entire packet of the first touch, whichever tick hit."""
    before = np.ones((T, hit.shape[1]), bool)
    before[1:] = ~np.maximum.accumulate(hit, axis=0)[1:-1:2]
    return before, (np.arange(T)[:, None] >= T - LATE // 2)


def _score(base, tape):
    w = deepcopy(base)
    order, signs = w.motors
    trace, packets = [], []
    for u in tape:
        q, speed = w.angles.copy(), w.speed.copy()
        command = np.take_along_axis(u, order, axis=1) * signs * arm.JOINT_SPEED
        trace.append(w.step(u))
        packets.append(_packet(q, speed, command, w.angles, w.limits, w.targets))
    hit = np.concatenate(trace) <= RADIUS
    totals = np.stack([(np.stack(packets) * mask[..., None]).sum(0) for mask in _windows(hit)], axis=1)
    return np.packbits(hit.T, axis=-1), totals


def _measure(data, worlds):
    rows = []
    for fit in FITS:
        net = capacity.model("longer", fit, "online")
        _check(all(not a.flags.writeable for a in net.arrays), "frozen weights")
        arms = []
        for m in ARMS:
            metrics, tape = reach_many._visit(worlds[m], data["seeds"], "full", net=net)
            arms.append((metrics, *_score(worlds[m], tape)))
        rows.append([np.stack(group) for group in zip(*arms, strict=True)])
        print(f"Measured both arms, Longer {fit}", flush=True)
    for key, group in zip(("full", "inside", "motion"), zip(*rows, strict=True), strict=True):
        data[key] = np.stack(group, axis=1)
    return data


def _hits(data):
    return np.unpackbits(data["inside"], axis=-1, count=2 * T).astype(bool)


def _validate(data, parent):
    dims = (len(ARMS), len(FITS), len(data["seeds"]))
    for key, shape, dtype in (
        ("full", (*dims, len(reach_many.FIELDS)), float),
        ("inside", (*dims, 2 * T // 8), np.uint8),
        ("motion", (*dims, len(WINDOWS), len(MOTION)), float),
    ):
        a = data[key]
        _check(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(), key)
    hit = _hits(data)
    for i, m in enumerate(ARMS):
        own = data["origin"] == m
        original = parent[m]["full"][:, data["seeds"][own] - reach_many.STARTS[m]]
        _check(np.array_equal(data["full"][i][:, own], original), "original visits")
        v = reach_many._columns(data["full"][i])
        _check(np.array_equal(v["touched"], hit[i].any(-1)), "touch")
        _check(np.array_equal(v["held"], hit[i, ..., -LATE:].all(-1)), "hold")
        _check(np.array_equal(v["inside"], hit[i].mean(-1)), "inside fraction")
    potential, free, executed, path_length, progress, _ = np.moveaxis(data["motion"], -1, 0)
    _check((free <= potential + 1e-12).all() and (free >= 0).all(), "temporal cancellation")
    _check((path_length <= executed + 1e-12).all() and (path_length >= 0).all(), "joint cancellation")
    _check((abs(progress) <= path_length + 1e-12).all(), "progress")


def read(root=ROOT):
    header = _header()
    geometry, _, parent = _panel()
    with np.load(path(root), allow_pickle=False) as file:
        keys = header.keys() | geometry.keys() | {"full", "inside", "motion", "digest"}
        _check(sorted(file.files) == sorted(keys), "inventory")
        for key, value in header.items():
            _check(np.array_equal(file[key], value), key)
        digest = str(file["digest"])
        data = {key: file[key] for key in file.files if key not in header and key != "digest"}
    for key, expected in geometry.items():
        a = data[key]
        _check(a.shape == expected.shape and a.dtype == expected.dtype, key)
        _check(np.allclose(a, expected, rtol=0, atol=1e-13), key)
    _validate(data, parent)
    _check(reach_switch._digest(data) == digest == DIGEST, "evidence digest")
    return data


def validate(root=ROOT):
    _check({p for p in root.rglob("*") if p.is_file()} == {path(root)}, "record set")
    read(root)
    return {path().relative_to(cohort.FOLDER).as_posix(): archive.digest(path(root))}


def _run(root, replay):
    header = _header()
    original = read(root) if replay else None
    data, worlds, parent = _panel()
    _measure(data, worlds)
    _validate(data, parent)
    digest = reach_switch._digest(data)
    _check(digest == DIGEST, "fresh digest")
    if replay:
        for key, values in original.items():
            _check(np.array_equal(data[key], values), f"replay {key}")
        print("Replayed all matched reaches")
    else:
        root.mkdir(exist_ok=True, parents=True)
        with path(root).open("xb") as file:
            np.savez_compressed(file, **header, **data, digest=digest)
        print(digest)


def _outcomes(hit):
    touch = hit.any(-1)
    in_time = hit[..., : 2 * T - LATE + 1].any(-1)
    held = hit[..., -LATE:].all(-1)
    return {
        "touch": touch,
        "late_only": touch & ~in_time,
        "lost": in_time & ~held,
        "hold": held,
        "outside": touch & ~hit[..., -1],
    }


def _contrast(values, indices):
    delta = (values[1].astype(float) - values[0]).mean(0)
    interval = np.quantile(delta[indices].mean(1), [0.025, 0.975])
    return {
        "means": values.mean((1, 2)).tolist(),
        "delta": float(delta.mean()),
        "interval": interval.tolist(),
    }


def summary(root=ROOT):
    data = read(root)
    n = len(data["seeds"])
    indices = np.random.default_rng(BOOT_SEED).integers(n, size=(BOOT, n))
    flags = _outcomes(_hits(data))
    scores = {}
    for key, values in flags.items():
        scores[key] = _contrast(values, indices) | {"counts": values.sum((1, 2)).tolist()}
    for key in ("late", "reward"):
        scores[key] = _contrast(data["full"][..., reach_many.FIELDS.index(key)], indices)
    held = flags["hold"]
    motion = []
    for arm_totals in data["motion"]:
        before, late = arm_totals.mean((0, 1))
        potential, free, executed, travel, _, _ = before
        _, _, _, last_path, progress, coast = late
        motion.append(
            {
                "temporal": float(1 - free / potential),
                "stops": float(1 - executed / free),
                "joint": float(1 - travel / executed),
                "path": float(last_path),
                "coast": float(coast),
                "command": float(progress - coast),
            }
        )
    return {
        "starts": n,
        "visits": len(FITS) * n,
        "excluded": data["no_witness"].tolist(),
        "origin": [int((data["origin"] == m).sum()) for m in ARMS],
        "initial": data["initial"].mean(1).tolist(),
        "max_error": max(float(data[f"error_{m}"].max()) for m in ARMS),
        "scores": scores,
        "holds_per_fit": held.sum(-1).tolist(),
        "holds_by_origin": [held[..., data["origin"] == m].sum((1, 2)).tolist() for m in ARMS],
        "motion": motion,
        "sources": reach_switch._sources(),
        "digest": DIGEST,
    }


def results(data):
    n, visits = data["starts"], data["visits"]
    scores = data["scores"]
    holds = scores["hold"]["counts"]
    touch = scores["touch"]["counts"]
    in_time = [x - y for x, y in zip(touch, scores["late_only"]["counts"], strict=True)]
    lost = scores["lost"]["counts"]
    a, b = data["initial"]
    origin = data["origin"]
    labels = {
        "touch": "Touched",
        "late_only": "First touched too late",
        "lost": "Touched in time, missed hold",
        "hold": "Held",
        "outside": "Touched, finished outside",
        "late": "Final-second distance",
        "reward": "Whole-visit reward",
    }
    lines = [
        "# How do three and five joints compare on the same targets?",
        "",
        (
            "[Round 12](README.md) · [Original reaches](reach-many.md) · "
            "[Matched records](local-study/reach-matched/visits.npz)"
        ),
        "",
        (
            f"On {n} common targets the three-joint arm held {holds[0]}/{visits} times and the five-joint arm "
            f"{holds[1]}/{visits}. The five-joint arm touched more often ({touch[1]} vs {touch[0]}). "
            f"Of visits that touched in time, {lost[1]}/{in_time[1]} missed the final hold with five joints "
            f"and {lost[0]}/{in_time[0]} with three. The interval for holds still allows an advantage for either arm."
        ),
        "",
        (
            "The original 73.8% vs 53.0% hold comparison used different targets. Matching changes the sample, "
            "especially for three joints. The original gap did not persist here. This exploratory comparison "
            "cannot assign that change entirely to target difficulty or isolate the cost of extra joints."
        ),
        "",
        "| Outcome | 3 joints | 5 joints | Five minus three [95% interval] |",
        "|---|---:|---:|---:|",
    ]
    for key, label in labels.items():
        row = scores[key]
        gap, lo, hi = row["delta"], *row["interval"]
        if "counts" in row:
            x, y = row["counts"]
            lines.append(f"| {label} | {x} | {y} | {100 * gap:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] pp |")
        else:
            x, y = row["means"]
            lines.append(f"| {label} | {x:.3f} | {y:.3f} | {gap:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    lines += [
        "",
        (
            f"Counts use all {visits} visits per arm. Differences in counts are expressed in percentage points "
            "of all visits. A touch means any sample within 0.10 arm lengths. A hold requires all 50 final "
            "samples inside. The first of those samples is at 7.02 s, the last at 8.00 s. A first touch after "
            "7.02 s is too late. Finishing outside after a touch can overlap either kind of missed hold. "
            "Distance is in arm lengths. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples."
        ),
        "",
        (
            f"Pointwise percentile intervals resample {n} paired starts {BOOT:,} times with replacement "
            f"(NumPy seed {BOOT_SEED}), keeping the three fixed fits together. They omit uncertainty from "
            "training and target selection."
        ),
        "",
        "| Holds | 3 joints | 5 joints |",
        "|---|---:|---:|",
    ]
    for i, fit in enumerate(FITS):
        x, y = (row[i] for row in data["holds_per_fit"])
        lines.append(f"| Longer online {fit} | {x}/{n} | {y}/{n} |")
    for m, count, (x, y) in zip(ARMS, origin, data["holds_by_origin"], strict=True):
        lines.append(f"| Targets from {m} joints, all fits | {x}/{3 * count} | {y}/{3 * count} |")
    lines += [
        "",
        "## Where did motion go?",
        "",
        "| Measurement | 3 joints | 5 joints |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("temporal", "Command opposed carried speed"),
        ("stops", "Travel lost at joint stops"),
        ("joint", "Cancellation between joints"),
        ("path", "Final-second hand travel"),
        ("coast", "Final-second progress from coasting"),
        ("command", "Final-second progress beyond coasting"),
    ):
        x, y = (row[key] for row in data["motion"])
        fmt = ".1%" if key in ("temporal", "stops", "joint") else "+.3f"
        lines.append(f"| {label} | {x:{fmt}} | {y:{fmt}} |")
    sources = ", ".join(f"[{s['fit']} `{s['sha256'][:12]}`]({s['file']})" for s in data["sources"])
    excluded = ", ".join(map(str, data["excluded"]))
    lines += [
        "",
        (
            "Before and through the first touched 40 ms packet, a larger share of joint motion canceled "
            "in the five-joint arm. It lost a smaller share to joint stops. Misses "
            "contribute all eight seconds. More cancellation can also help stabilize a hand. These measurements "
            "alone cannot explain individual failures."
        ),
        "",
        (
            "Without stops, each joint moves for 40 ms at the weighted mean of its prior speed (72%) and "
            "commanded speed (28%). We weight angular travel by the length of the joint’s hand Jacobian "
            "column averaged along the straight segment between observed joint poses. First measure the "
            "share of absolute weighted terms canceled by opposite signs within each joint. Then measure "
            "the share of remaining travel lost to limits. Finally measure the share of executed travel that "
            "cancels when adding joint vectors to obtain the hand displacement. Each fraction pools travel "
            "across visits and has its own denominator."
        ),
        "",
        (
            "Final-second values are mean sums in arm lengths over the last 25 packets. Each packet compares "
            "its actual reduction in distance with a zero command from the same state, preserving motion and "
            "limits. The two progress rows add to actual progress. The arm receives normal feedback throughout. "
            "Coasting is a local calculation and does not simulate a full second of zero commands."
        ),
        "",
        "## How we matched the goals",
        "",
        (
            f"Of 112 public starts, {n + len(data['excluded'])} missed every single-joint circle by more than "
            f"{MISS} on both layouts. The pose search found no witness on the other arm for seeds {excluded}. "
            "That does not establish infeasibility. The search tried straight extra joints and random settings "
            f"from {DRAWS:,} candidate rows (NumPy seed [{POSE_SEED}, joints], first row set to zero), solving "
            "for the root and middle joint by the cosine rule. On the original layout we kept the original pose. "
            f"Driving to each witness for 3.2 s then coasting gave maximum final-second error "
            f"{data['max_error']:.1e}. The controller never saw the witness poses."
        ),
        "",
        (
            f"The remaining {origin[0]} three-joint and {origin[1]} five-joint targets each ran on both arms "
            f"with the same start seed. Initial hand distances averaged {a:.3f} and {b:.3f}. Link lengths, "
            "starting hand positions, sensor and motor counts, wiring and noise shapes differ. Every visit on "
            "its original layout reproduced the original measurements exactly."
        ),
        "",
        "## Reproduction",
        "",
        (
            f"The archive stores the selected seeds, poses, measurements, packed 20 ms touch histories and "
            f"motion totals. The frozen checkpoints are {sources}. The first command checks the records and "
            "regenerates this report with NumPy. The second runs the controllers again and compares every array."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.reach_matched",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_matched --replay",
        "```",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="repeat and check all visits")
    mode.add_argument("--write", action="store_true", help="measure into a fresh output directory")
    args = parser.parse_args()
    if args.write and args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a fresh output directory")
    if args.write or args.replay:
        _run(args.out, args.replay)
    else:
        print(results(summary(args.out)), end="")
