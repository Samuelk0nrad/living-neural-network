"""Re-score the public three- and five-joint reach screen or repeat the frozen CPU visits."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, capacity, cohort, reach_switch
from lab.continual.loop import arm_probe as arm
from lab.continual.loop.rhythm import Rhythm

ROOT = cohort.FOLDER / "local-study" / "reach-many"
STARTS = {3: 4910200, 5: 4910300}
FITS = reach_switch.FITS
N, BOOT, MISS = 56, 4096, 0.15
T, LATE, RADIUS = 2 * arm.CYCLES, arm.LATE, arm.RADIUS
BASE = ("zero", "random", "witness")
MAIN = ("full", "frozen_input", "rotated", "other_target")
ABLATIONS = ("no_reward", "fixed_hand")  # fit 1240 alone
CASES = (*MAIN, *BASE, *ABLATIONS)
FIELDS = (
    "reward",
    "late",
    "worst",
    "best",
    "inside",
    "hand_path",
    "hand_net",
    "joint_path",
    "n_moved",
    "n_final",
    "changed",
    "power",
    "peak_command",
)
DIGESTS = {
    3: "1fec0299015ecfcd9f85cd9dfab28a50f2e3ff5b50427a132c4a156a904e04eb",
    5: "02f42340a43c1fbed4e0236af254f17fa8e965cf68b8ceaf99966601fa05d223",
}


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid multi-joint reach {label}")


def _world(m, seeds):
    """Same signed wiring and initial geometry as pair_probe, here without a command history."""
    w = arm.Arms.__new__(arm.Arms)
    initial = np.zeros(m)
    initial[[0, m // 2]] = (0.5, 1.5)
    w.limits = np.tile([-1.4, 1.4], (m, 1))
    w.limits[[0, m // 2]] = arm.LIMITS
    w.angles = np.tile(initial, (len(seeds), 1))
    w.speed = np.zeros_like(w.angles)
    w.pending = np.zeros_like(w.angles)
    w.delay = 0
    w.sensors = arm.cable(seeds, 3 * m + 2, 2202)
    w.motors = arm.cable(seeds, m, 2203)
    segments = arm.links(initial)
    pivots = np.cumsum(segments, axis=0) - segments
    radii = np.linalg.norm(segments.sum(0) - pivots, axis=-1)

    def goal(seed):
        rng = np.random.default_rng([seed, 49102])
        for _ in range(1000):
            pose = rng.uniform(*w.limits.T)
            target = arm.links(pose).sum(0)
            misses = abs(np.linalg.norm(target - pivots, axis=-1) - radii)
            if misses.min() > MISS:
                return target, pose, misses
        raise RuntimeError("Could not draw a feasible multi-joint reach")

    w.targets, poses, misses = map(np.stack, zip(*(goal(s) for s in seeds), strict=True))
    w.initial = w.sense()
    return w, {"poses": poses, "targets": w.targets, "misses": misses}


def _visit(base, seeds, mode, *, net=None, tape=None):
    """Run feedback or play imposed commands. Replays never feed the controller."""
    w = deepcopy(base)
    n, m = w.angles.shape
    if mode == "other_target":
        w.targets = np.roll(w.targets, -1, axis=0)
    if net is not None:
        driver = Rhythm(net, 3 * m + 2, m, seeds, score_intervals=arm.CYCLES)
        always = np.ones(n, bool)
        initial = w.observe("full")
    zero = np.zeros(n)
    trace, sent, angles, hand = [], [], [w.angles.copy()], [w.offset()]

    def step(u):
        d = w.step(u, rotate=mode == "rotated")
        trace.append(d)
        sent.append(u.copy())
        angles.append(w.angles.copy())
        hand.append(w.offset())
        return zero if mode in ("frozen_input", "no_reward") else arm.reward(d)

    def observe():
        return initial if mode == "frozen_input" else w.observe(mode)

    if net is None:
        for u in tape:
            step(u)
    else:
        feedback = zero
        for _ in range(arm.CYCLES):
            early = step(driver.start(observe(), feedback, requests=always))
            late = step(driver.middle(observe(), early))
            _, feedback = driver.complete(late)

    d, u, q = np.concatenate(trace), np.stack(sent), np.stack(angles)
    _check(u.shape == (T, n, m) and np.all(abs(u) <= 1), "issued commands")
    _check(((w.limits[:, 0] <= q) & (q <= w.limits[:, 1])).all(), "joint limits")
    delta = abs(q - q[0])
    last = d[-LATE:]
    _check(np.all((last.max(0) > RADIUS) | ((delta[-1] > 1e-10).sum(1) >= 2)), "one-joint hold")
    rows = np.stack(
        (
            arm.reward(d),
            last.mean(0),
            last.max(0),
            d.min(0),
            (d <= RADIUS).mean(0),
            np.linalg.norm(np.diff(hand, axis=0), axis=-1).sum(0),
            np.linalg.norm(hand[-1] - hand[0], axis=-1),
            abs(np.diff(q, axis=0)).sum((0, 2)),
            (delta.max(0) >= 0.05).sum(1),
            (delta[-1] >= 0.05).sum(1),
            (u[1::2] != u[::2]).any(-1).mean(0),
            np.mean(u.astype(float) ** 2, axis=(0, 2)),
            abs(u).max((0, 2)),
        ),
        axis=-1,
    )
    return rows, u


def _measure(m, nets):
    seeds = range(STARTS[m], STARTS[m] + N)
    w, data = _world(m, seeds)
    order, signs = w.motors
    witness = np.zeros((T, N, m))
    speed = (data["poses"] - w.angles) / (80 * 2 * arm.DT * arm.JOINT_SPEED)
    witness[:80] = np.take_along_axis(speed * signs, order.argsort(1), axis=1)
    random = np.stack([np.random.default_rng([s, 49103]).uniform(-1, 1, (T, m)) for s in seeds], 1)
    rows = {k: [] for k in CASES}

    def visit(key, **kwargs):
        values, u = _visit(w, seeds, key, **kwargs)
        rows[key].append(values)
        return u

    visit("witness", tape=witness)
    visit("zero", tape=np.zeros_like(witness))
    visit("random", tape=random)
    for fit, net in nets.items():
        _check(all(not a.flags.writeable for a in net.arrays), "frozen weights")
        issued = visit("full", net=net)
        visit("other_target", tape=issued)
        visit("rotated", tape=issued)
        for key in ("frozen_input", *(ABLATIONS if fit == FITS[0] else ())):
            _check(np.array_equal(visit(key, net=net)[0], issued[0]), f"{key} first command")
        print(f"Measured {m} joints, Longer {fit}", flush=True)
    return data | {key: np.stack(values) for key, values in rows.items()}


def path(m, root=ROOT):
    return root / f"arm-{m}.npz"


def _header(m):
    return {
        "version": 1,
        "sources": json.dumps(reach_switch._sources(), sort_keys=True),
        "fits": FITS,
        "ablation_fit": FITS[0],
        "cases": CASES,
        "fields": FIELDS,
        "motors": m,
        "seeds": np.arange(STARTS[m], STARTS[m] + N),
        "ticks": 2 * T,
        "ms": round(1000 * arm.DT),
        "late_ticks": LATE,
        "radius": RADIUS,
        "miss": MISS,
        "resamples": BOOT,
        "bootstrap_seed": [49104, m],
    }


def _columns(a):
    values = dict(zip(FIELDS, a.transpose(2, 0, 1), strict=True))
    return values | {"held": values["worst"] <= RADIUS, "touched": values["best"] <= RADIUS}


def read(m, root=ROOT):
    """Verify identities, geometry and per-visit measurements without training caches."""
    header = _header(m)
    _, geometry = _world(m, header["seeds"])
    with np.load(path(m, root), allow_pickle=False) as file:
        _check(sorted(file.files) == sorted(header.keys() | geometry.keys() | set(CASES) | {"digest"}), "inventory")
        for key, value in header.items():
            _check(np.array_equal(file[key], value), key)
        digest = str(file["digest"])
        data = {key: file[key] for key in (*geometry, *CASES)}
    for key, value in geometry.items():
        a = data[key]
        _check(a.shape == value.shape and a.dtype == float and np.allclose(a, value, atol=1e-14, rtol=0), key)
    rows = {}
    for key in CASES:
        a = data[key]
        shape = (len(FITS) if key in MAIN else 1, N, len(FIELDS))
        _check(a.shape == shape and a.dtype == float and np.isfinite(a).all(), key)
        v = rows[key] = _columns(a)
        _check((v["peak_command"] <= 1).all() and (v["held"] <= v["touched"]).all(), "bounds")
    for key in ("other_target", "rotated"):
        _check(np.array_equal(rows[key]["power"], rows["full"]["power"]), "replay power")
    _check(np.array_equal(rows["other_target"]["joint_path"], rows["full"]["joint_path"]), "rescored movement")
    _check(not rows["zero"]["joint_path"].any() and rows["witness"]["worst"].max() < 1e-12, "feasibility")
    _check(reach_switch._digest(data) == digest == DIGESTS.get(m, digest), "evidence digest")
    return data


def validate(root=ROOT):
    files = {path(m, root) for m in STARTS}
    _check({p for p in root.rglob("*") if p.is_file()} == files, "record set")
    for m in STARTS:
        read(m, root)
    return {(ROOT / f.name).relative_to(cohort.FOLDER).as_posix(): archive.digest(f) for f in sorted(files)}


def _panel(m, data):
    cases = {}
    rows = {k: _columns(data[k]) for k in CASES}
    for key, v in rows.items():
        held = v["held"]
        cases[key] = {
            "mean": {k: float(a.mean()) for k, a in v.items()},
            "visits": held.size,
            "held": int(held.sum()),
            "held_by_fit": held.sum(1).tolist() if key not in BASE else [],
            "late_by_fit": v["late"].mean(1).tolist() if key not in BASE else [],
        }
    # Keep all fits together. The two single-fit ablations never enter pooled contrasts.
    indices = np.random.default_rng([49104, m]).integers(N, size=(BOOT, N))
    full = rows["full"]
    gaps = {}
    for key in ("zero", "random", "frozen_input", "rotated"):
        gaps[key] = {}
        for field in ("late", "held"):
            diff = (full[field].astype(float) - rows[key][field]).mean(0)
            interval = np.quantile(diff[indices].mean(1), [0.025, 0.975])
            gaps[key][field] = [float(diff.mean()), *interval.tolist()]
    bounds = data["misses"].min(1)
    return {
        "cases": cases,
        "gaps": gaps,
        "holds_per_start": np.bincount(full["held"].sum(0), minlength=4).tolist(),
        "min_bound": float(bounds.min()),
        "mean_bound": float(bounds.mean()),
        "beat": int((full["late"] < bounds).sum()),
        "min_moved": int(full["n_moved"].min()),
        "max_command": float(rows["witness"]["peak_command"].max()),
        "max_error": float(rows["witness"]["worst"].max()),
    }


def summary(root=ROOT):
    return {"sources": reach_switch._sources(), "arms": {str(m): _panel(m, read(m, root)) for m in STARTS}}


LABELS = {
    "full": "Full feedback",
    "frozen_input": "Frozen input",
    "rotated": "Rotated replay",
    "other_target": "Other target",
    "zero": "Zero",
    "random": "Random",
    "witness": "Feasibility check",
    "no_reward": "Zero reward input",
    "fixed_hand": "Fixed hand readings",
}


def _table(m, panel):
    cases = panel["cases"]
    full = cases["full"]
    by_fit = " / ".join(map(str, full["held_by_fit"]))
    none, one, two, three = panel["holds_per_start"]
    lines = [
        f"## {m} joints",
        "",
        (
            f"Full feedback held in **{full['held']}/{full['visits']} visits** ({full['mean']['held']:.1%}). "
            f"Fits 1240 / 1241 / 1242 held on {by_fit} of {N} starts each. "
            f"All three held on {three} starts, two held on {two}, one held on {one} and none held on {none}."
        ),
        "",
        "| Condition | Touch | Hold | Inside | Late | Reward | Hand travel | Joint travel |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in (*MAIN, *BASE):
        c = cases[key]
        v = c["mean"]
        lines.append(
            f"| {LABELS[key]} | {v['touched']:.1%} | {c['held']}/{c['visits']} | {v['inside']:.2%} | "
            f"{v['late']:.3f} | {v['reward']:+.3f} | {v['hand_path']:.2f} | {v['joint_path']:.2f} |"
        )
    lines += ["", "| Full minus reference | Hold (percentage points) | Late distance |", "|---|---:|---:|"]
    for key in ("zero", "random", "frozen_input", "rotated"):
        gap = panel["gaps"][key]
        d, lo, hi = gap["late"]
        a, b, c = gap["held"]
        lines.append(
            f"| {LABELS[key]} | {100 * a:+.1f} [{100 * b:+.1f}, {100 * c:+.1f}] | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |"
        )
    v = full["mean"]
    lines += [
        "",
        (
            f"At least {panel['min_moved']} joints moved by 0.05 rad in each full visit. "
            f"At the end {v['n_final']:.2f} joints on average still differed by that much. "
            f"Mean net hand displacement was {v['hand_net']:.3f}. Mid-cycle updates changed a command "
            f"in {v['changed']:.1%} of cycles."
        ),
        "",
        (
            f"The single-joint miss bound averaged {panel['mean_bound']:.4f} (minimum {panel['min_bound']:.4f}). "
            f"Late distance beat it in {panel['beat']}/{full['visits']} full visits. "
            f"The feasibility check used commands up to {panel['max_command']:.5f} in magnitude "
            f"and had maximum final-second error {panel['max_error']:.2g}."
        ),
        "",
        "| Fit 1240 only | Hold | Late |",
        "|---|---:|---:|",
    ]
    for k in ("full", *ABLATIONS):
        lines.append(f"| {LABELS[k]} | {cases[k]['held_by_fit'][0]}/{N} | {cases[k]['late_by_fit'][0]:.3f} |")
    return [*lines, ""]


def results(data):
    a, b = (data["arms"][str(m)]["cases"] for m in STARTS)
    lines = [
        "# Can the controller reach with three and five joints?",
        "",
        (
            "[Round 12](README.md) · [Paired forecasts](pair-probe.md) · "
            "[Three-joint records](local-study/reach-many/arm-3.npz) · "
            "[Five-joint records](local-study/reach-many/arm-5.npz)"
        ),
        "",
        (
            "With live feedback, the controllers held the target for the entire final second in "
            f"**{a['full']['mean']['held']:.1%}** of three-joint visits and **{b['full']['mean']['held']:.1%}** "
            "of five-joint visits. Rotating the same commands across the joints yielded "
            f"{a['rotated']['held'] + b['rotated']['held']} holds across both arms. "
            f"On five joints, mean reward over the whole episode was {b['full']['mean']['reward']:+.3f}."
        ),
        "",
        (
            "Three independently trained Longer online fits controlled equal-link arms from rest. Each fit used "
            f"the same {N} public starts per arm, giving {3 * N} visits per layout. Weights stayed fixed and recurrent "
            "state started fresh. The layouts used different targets and wiring, so their difference cannot isolate "
            "the cost of extra joints. This exploratory screen reuses the original starts and fits."
        ),
        "",
        (
            "Touch means any sample within 0.10 arm lengths. Hold requires all 50 samples in the final second inside. "
            "Late averages those distances. Inside and reward average all 400 post-step samples over eight seconds. "
            "Reward per sample is 1 − 2 tanh(distance / 0.4). Hand travel in arm lengths and summed joint travel "
            "in radians use 40 ms endpoints and omit reversals between them."
        ),
        "",
        (
            f"Brackets give pointwise 95% percentile intervals from 4,096 paired resamples of {N} starts per layout "
            "(NumPy seed [49104, joints]). Each draw keeps all fits and controls together. The intervals condition on "
            "these fits and omit retraining and design uncertainty. Lower late distance is better."
        ),
        "",
        *[line for m in STARTS for line in _table(m, data["arms"][str(m)])],
        "## Geometry and feedback",
        "",
        (
            "Starts 4910200–4910255 and 4910300–4910355 use three and five joints respectively. The first and middle "
            "joints start at 0.5 and 1.5 radians and the rest at zero. Each target comes from a uniform in-limit pose "
            "draw (seed [start, 49102]). With only one joint moving the tip traces a circle around its pivot. We keep "
            "the first pose whose target misses every such circle by more than 0.15, even ignoring joint stops. "
            "A hold therefore requires multiple joints to move, without establishing that every joint was necessary. "
            "A separate check drives toward the sampled pose at constant commanded speeds for 3.2 s then coasts. "
            "Only this check receives the pose and wiring."
        ),
        "",
        (
            "Signed, permuted readings carry joint sines, cosines, speeds and two target offsets. Each 80 ms cycle "
            "forces two updates with shared action noise. Each command drives the signed, permuted motors immediately "
            "for two 20 ms steps. The next update gets the new readings and mean step reward, initially zero."
        ),
        "",
        (
            "Zero and uniform random commands in [−1, 1] run once per start. Frozen input repeats initial readings "
            "and zero reward with matched noise and ongoing recurrent updates. Rotated replay shifts decoded commands "
            "one joint cyclically, preserving power. Other target scores the exact movements against the next target "
            "with wraparound. Neither replay tests recovery with fresh feedback. Fit 1240 also ran with only reward "
            "zeroed or only hand offsets fixed at their initial values. These changes can introduce unfamiliar inputs. "
            "They do not identify how the controller uses feedback or establish transfer to moving targets or delays."
        ),
        "",
        "## Reproduction",
        "",
        "The records include per-start poses, targets, circle misses and measurements. "
        "The archived Longer online checkpoints are "
        + ", ".join(f"[{s['fit']} `{s['sha256'][:12]}`]({s['file']})" for s in data["sources"])
        + ".",
        "",
        "Use NumPy to score the records or repeat the visits on one CPU with the archived weights.",
        "",
        "```sh",
        "python -m lab.continual.loop.reach_many",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_many --replay",
        "```",
        "",
    ]
    return "\n".join(lines)


def _run(root, replay):
    headers = {m: _header(m) for m in STARTS}
    nets = {i: capacity.model("longer", i, "online") for i in FITS}
    digests = {}
    for m, header in headers.items():
        data = _measure(m, nets)
        digests[m] = reach_switch._digest(data)
        if replay:
            for key, original in read(m, root).items():
                _check(np.array_equal(data[key], original), f"replay {m} {key}")
        else:
            root.mkdir(exist_ok=True, parents=True)
            with path(m, root).open("xb") as file:
                np.savez_compressed(file, **header, **data, digest=digests[m])
    validate(root)
    print(f"DIGESTS = {digests!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="compare every measurement with a fresh CPU run")
    mode.add_argument("--write", action="store_true", help="measure into a fresh output directory")
    args = parser.parse_args()
    if args.write and args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a fresh output directory")
    if args.write or args.replay:
        _run(args.out, args.replay)
    else:
        print(results(summary(args.out)), end="")
