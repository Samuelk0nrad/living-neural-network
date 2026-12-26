"""Re-score the exploratory LinkWorld reaches offline, or repeat the frozen CPU visits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, capacity, cohort
from lab.continual.loop.rhythm import Rhythm

ROOT = cohort.FOLDER / "local-study" / "reach"
FITS = (1240, 1241, 1242)
STAGES = ("physics", "goals", "online")
BASELINES = ("zero", "random")
CASES = (*BASELINES, *STAGES, "swap", "cut0", "cut1", "freeze", "no_reward")
FIELDS = (
    "start",
    "end",
    "late",
    "gain",
    "reward",
    "net",
    "path",
    "both",
    "swing0",
    "swing1",
    "held",
    "beat",
    "power",
    "peak",
)
SEED, POOL, N, TICKS = 4909000, 4096, 80, 200
LATE, FREEZE, RADIUS, MISS = 25, 25, 0.1, 0.15
BOOT = 8192
LIVE_SHA = "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345"
DIGEST = "363fd3e69d2294a72c1449d5366b0d0bb9299f832b6b46fe3755291cc83f5493"


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid reach probe {label}")


def _sources():
    rows = []
    for fit in FITS:
        for stage in STAGES:
            file = capacity.path("longer", fit, stage)
            digest = archive.digest(file)
            if (fit, stage) == (1240, "online"):
                _check(digest == LIVE_SHA, "viewer checkpoint")
            rows.append(
                {
                    "fit": fit,
                    "stage": stage,
                    "step": capacity.step("longer", fit, stage),
                    "file": file.relative_to(cohort.FOLDER).as_posix(),
                    "sha256": digest,
                }
            )
    return rows


def _header():
    return {
        "version": 1,
        "sources": json.dumps(_sources(), sort_keys=True),
        "fits": FITS,
        "cases": CASES,
        "fields": FIELDS,
        "seed": SEED,
        "pool": POOL,
        "starts": N,
        "ticks": TICKS,
        "ms": 40,
        "late_ticks": LATE,
        "freeze_tick": FREEZE,
        "radius": RADIUS,
        "miss": MISS,
        "noise_base": SEED + 10000,
        "bootstrap_seed": SEED + 30000,
        "resamples": BOOT,
    }


def _select(lower):
    hard = np.flatnonzero(lower[N:] > MISS)[:N] + N
    _check(len(hard) == N, "candidate count")
    return np.concatenate((np.arange(N), hard))


def _world():
    import torch

    from lab.continual.loop.link_world import LinkWorld

    torch.random.default_generator.manual_seed(SEED)
    env = LinkWorld(POOL, TICKS, 6, 2, "cpu", fast=1.0)
    # With one angle fixed, the tip describes a circle around the other joint.
    arms = env.start()[-1]
    pivots = arms[:, :1] - arms
    lower = ((env.goal[:, None] - pivots).norm(dim=-1) - arms.norm(dim=-1)).abs().amin(dim=1).numpy()
    rows = _select(lower)
    selected = torch.from_numpy(rows)
    for name, value in vars(env).items():
        if isinstance(value, torch.Tensor):
            _check(value.shape.count(POOL) == 1, "batch axis")
            setattr(env, name, value.index_select(value.shape.index(POOL), selected))
    env.batch = len(rows)
    _check((env.periods == 0.5).all(), "clock")
    return env, {"lower": lower, "rows": rows, "change": env.change[:, 0].numpy()}


def _visit(env, bounds, seeds, *, net=None, mode="full", tape=None):
    """Run from rest on a common event tape, with either feedback or imposed commands."""
    import torch

    state = env.start()
    tip = [state[-1][:, 0]]
    angle = [state[0]]
    moving, rewards, commands = [], [], []
    if net is not None:
        driver = Rhythm(net, env.sensors, env.motors, seeds, score_intervals=TICKS // 2)
        always = np.ones(env.batch, bool)
        feedback = np.zeros(env.batch, np.float32)
    for t in range(TICKS):
        if net is not None:
            x = env.observe(state, t).numpy()
            if mode == "freeze":
                if t == FREEZE:
                    fixed = x.copy(), feedback.copy()
                if t >= FREEZE:
                    x, feedback = fixed
            if mode == "no_reward":
                feedback = np.zeros_like(feedback)
            action = driver.middle(x, feedback) if t % 2 else driver.start(x, feedback, requests=always)
            action = torch.from_numpy(action)
        else:
            action = tape[t]
        commands.append(action)
        state, reward = env.step(state, action, t)
        rewards.append(reward[:, 0])
        tip.append(state[-1][:, 0])
        angle.append(state[0])
        moving.append((state[1].abs() > 0.01).all(dim=1).float())
        if net is not None:
            feedback = reward[:, 0].numpy()
            if t % 2:
                _, feedback = driver.complete(feedback)
    commands = torch.stack(commands)
    tip, angle = torch.stack(tip), torch.stack(angle)
    distance = (tip - env.goal).norm(dim=-1)
    late = distance[-LATE:]
    peak = late.max(0).values
    swing = (angle - angle[:1]).abs().amax(0)
    out = torch.stack(
        (
            distance[0],
            distance[-1],
            late.mean(0),
            distance[0] - late.mean(0),
            torch.stack(rewards).mean(0),
            (tip[-1] - tip[0]).norm(dim=1),
            tip.diff(dim=0).norm(dim=-1).sum(0),
            torch.stack(moving).mean(0),
            swing[:, 0],
            swing[:, 1],
            (peak <= RADIUS).float(),
            (late.mean(0) < bounds - 1e-6).float(),
            commands.square().mean((0, 2)),
            peak,
        ),
        dim=1,
    )
    return out.numpy(), commands


def _measure():
    import torch

    env, data = _world()
    bounds = torch.from_numpy(data["lower"][data["rows"]])
    seeds = (SEED + 10000 + data["rows"]).tolist()

    def visit(**args):
        return _visit(env, bounds, seeds, **args)

    cases = {k: [] for k in CASES}
    for key, tape in (("zero", torch.zeros_like(env.commands)), ("random", env.commands)):
        cases[key].append(visit(tape=tape)[0])
    for fit in FITS:
        for stage in STAGES:
            net = capacity.model("longer", fit, stage)
            full, commands = visit(net=net)
            cases[stage].append(full)
        # Replay issued online commands on separate starts. The original controller
        # never sees the resulting trajectories. Feedback controls rerun it instead.
        for key, replay in {
            "swap": commands.flip(2),
            "cut0": commands * torch.tensor([0.0, 1.0]),
            "cut1": commands * torch.tensor([1.0, 0.0]),
        }.items():
            cases[key].append(visit(tape=replay)[0])
        for mode, prefix in (("freeze", FREEZE + 1), ("no_reward", 1)):
            values, tape = visit(net=net, mode=mode)
            _check(torch.equal(tape[:prefix], commands[:prefix]), f"{mode} prefix")
            cases[mode].append(values)
        print(f"Measured Longer {fit}", flush=True)
    return data | {key: np.stack(rows) for key, rows in cases.items()}


def _digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(np.ascontiguousarray(data[key], dtype="<i8" if key == "rows" else "<f4"))
    return digest.hexdigest()


def path(root=ROOT):
    return root / "link-world.npz"


def _run(root, replay):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    header = _header()
    with torch.inference_mode():
        data = _measure()
    if replay:
        for key, original in read(root).items():
            _check(np.array_equal(data[key], original), f"replay {key}")
        print("Replayed all reach records")
    else:
        root.mkdir(exist_ok=True, parents=True)
        with path(root).open("xb") as file:
            np.savez_compressed(file, **header, **data)
        validate(root)
        print(f"Verified records at {path(root)}")


def read(root=ROOT):
    """Check all public checkpoint identities and the per-start records with NumPy alone."""
    header = _header()
    shapes = {"lower": (POOL,), "rows": (2 * N,), "change": (2 * N,)}
    for key in CASES:
        shapes[key] = (1 if key in BASELINES else len(FITS), 2 * N, len(FIELDS))
    with np.load(path(root), allow_pickle=False) as file:
        _check(sorted(file.files) == sorted(header.keys() | shapes.keys()), "inventory")
        for key, value in header.items():
            _check(np.array_equal(file[key], value), key)
        data = {key: file[key] for key in shapes}
    for key, shape in shapes.items():
        a = data[key]
        dtype = np.int64 if key == "rows" else np.float32
        _check(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(), key)
    _check(np.array_equal(data["rows"], _select(data["lower"])), "selection")
    bounds = data["lower"][data["rows"]]
    for key in CASES:
        row = dict(zip(FIELDS, data[key].transpose(2, 0, 1), strict=True))
        _check((row["start"] == data["zero"][..., 0]).all(), "matched starts")
        _check((row["gain"] == row["start"] - row["late"]).all(), "gain")
        _check((row["held"] == (row["peak"] <= RADIUS)).all(), "hold")
        _check((row["beat"] == (row["late"] < bounds - 1e-6)).all(), "bound")
    power = FIELDS.index("power")
    _check(np.allclose(data["swap"][..., power], data["online"][..., power], atol=2e-6, rtol=0), "swap power")
    _check(not data["zero"][..., FIELDS.index("path")].any(), "zero movement")
    _check(_digest(data) == DIGEST, "evidence digest")
    return data


def validate(root=ROOT):
    _check({p for p in root.rglob("*") if p.is_file()} == {path(root)}, "record set")
    read(root)
    return {path().relative_to(cohort.FOLDER).as_posix(): archive.digest(path(root))}


def _panel(data, selection, counts):
    rows = {key: data[key][:, selection].astype(float) for key in CASES}
    indices = data["rows"][selection]
    cases = {}
    for key, a in rows.items():
        held = a[..., FIELDS.index("held")]
        gain = a[..., FIELDS.index("gain")]
        cases[key] = {
            "mean": dict(zip(FIELDS, a.mean((0, 1)).tolist(), strict=True)),
            "by_fit": {field: a[..., FIELDS.index(field)].mean(1).tolist() for field in ("gain", "reward", "held")},
            "visits": held.size,
            "held": int(held.sum()),
            "held_by_fit": held.sum(1).astype(int).tolist(),
            "improved": int((gain > 0).sum()),
            "improved_by_fit": (gain > 0).sum(1).tolist(),
            "beat": int(a[..., FIELDS.index("beat")].sum()),
        }
    # Keep one weight per start. Both baselines broadcast over fits.
    contrasts = [("physics", "zero"), ("goals", "zero"), ("goals", "physics")]
    contrasts.extend(("online", key) for key in CASES if key != "online")
    cols = ("gain", "reward", "held")
    slots = [FIELDS.index(k) for k in cols]
    gaps = {}
    for left, right in contrasts:
        delta = (rows[left] - rows[right])[..., slots]
        # Sum over fits before dividing. This keeps integer hold counts exact in each draw.
        draws = counts @ delta.sum(0) / (N * len(FITS))
        interval = np.quantile(draws, [0.025, 0.975], axis=0)
        gaps.setdefault(left, {})[right] = {
            key: [float(delta[..., i].mean()), *interval[:, i].tolist()] for i, key in enumerate(cols)
        }
    held = rows["online"][..., FIELDS.index("held")]
    return {
        "cases": cases,
        "gaps": gaps,
        "hold_interval": np.quantile(counts @ held.sum(0) / held.size, [0.025, 0.975]).tolist(),
        "initially_close": int((rows["zero"][0, :, 0] <= RADIUS).sum()),
        "bound": float(data["lower"][indices].mean(dtype=float)),
        "events": int((data["change"][selection] >= 0).sum()),
        "first": int(indices[0]),
        "last": int(indices[-1]),
    }


def summary(root=ROOT):
    data = read(root)
    rng = np.random.default_rng(SEED + 30000)
    counts = rng.multinomial(N, np.full(N, 1 / N), size=BOOT).astype(float)
    return {
        "eligible": int((data["lower"] > MISS).sum()),
        "ordinary": _panel(data, slice(0, N), counts),
        "challenge": _panel(data, slice(N, 2 * N), counts),
        "sources": _sources(),
    }


LABELS = {
    "zero": "Zero commands",
    "random": "Random commands",
    "physics": "Physics",
    "goals": "Goals",
    "online": "Online",
    "swap": "Swap ports",
    "cut0": "Cut port 0",
    "cut1": "Cut port 1",
    "freeze": "Freeze feedback",
    "no_reward": "Zero reward input",
}


def _table(panel):
    cases = panel["cases"]
    online = cases["online"]
    visits = online["visits"]
    lo, hi = panel["hold_interval"]
    lines = [
        (
            f"Mean initial distance was {online['mean']['start']:.5f}. "
            f"The tip began within 0.10 on {panel['initially_close']} of {N} starts. "
            f"The online checkpoints improved in {online['improved']}/{visits} visits and "
            f"held the target in **{online['held']}/{visits}** "
            f"({online['mean']['held']:.1%}, 95% interval {lo:.2%}–{hi:.2%})."
        ),
        "",
        "| Controller or intervention | End | Late | Gain | Reward | Net | Path | Both | Power | Held |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in CASES:
        case = cases[key]
        m = case["mean"]
        lines.append(
            f"| {LABELS[key]} | {m['end']:.3f} | {m['late']:.3f} | {m['gain']:+z.3f} | {m['reward']:+.3f} | "
            f"{m['net']:.3f} | {m['path']:.3f} | {m['both']:.2%} | {m['power']:.3f} | {case['held']}/{case['visits']} |"
        )
    counts = [" / ".join(map(str, cases[k]["held_by_fit"])) for k in STAGES]
    lines += [
        "",
        (
            f"Holds by fit (1240 / 1241 / 1242), each out of {N}, were {counts[0]} for physics, "
            f"{counts[1]} for goals and {counts[2]} for online."
        ),
        "",
        "| Online minus reference | Gain | Reward | Holds (percentage points) |",
        "|---|---:|---:|---:|",
    ]
    for key in CASES:
        if key == "online":
            continue
        row = panel["gaps"]["online"][key]
        cells = []
        for field in ("gain", "reward", "held"):
            point, low, high = row[field]
            if field == "held":
                cells.append(f"{100 * point:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]")
            else:
                cells.append(f"{point:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    return lines


def results(data):
    ordinary, challenge = data["ordinary"], data["challenge"]
    cases = challenge["cases"]
    online = cases["online"]
    m = online["mean"]
    visits = online["visits"]
    last = challenge["last"]
    lines = [
        "# Can the controller steer a coupled two-joint arm?",
        "",
        "[Round 12](README.md) · [Paired forecasts](pair-probe.md) · [Per-start records](local-study/reach/link-world.npz)",
        "",
        (
            f"On targets requiring both joint angles to change, the online checkpoints held the fingertip "
            f"within 0.10 arm lengths for the entire last second in **{online['held']}/{visits} visits**. "
            f"Swapping the same commands between ports reduced that to {cases['swap']['held']} holds. "
            f"With zero reward input there were {cases['no_reward']['held']} holds. Cutting either port or "
            f"freezing feedback eliminated them. Each comparison uses the same {N} starts and three trained controllers."
        ),
        "",
        (
            "This exploratory development screen shows that the controllers can steer this simulated arm "
            "using feedback. The earlier paired forecast screen supplied the commands on a different arm. "
            "Here the controller chooses both commands throughout an eight-second reach. The results leave "
            "open how it uses individual readings, whether it plans explicitly and how well it transfers to other bodies."
        ),
        "",
        "## What counts as a reach?",
        "",
        (
            "Distances use full arm extension as one unit. End is final distance to the target. Late averages "
            "the last 25 post-step distances. Gain subtracts late distance from initial distance, so positive "
            "values mean the tip got closer. A hold requires all 25 distances to be at most 0.10. Reward averages "
            "all 200 post-step scores, each 2 / (1 + (distance / scale)²) − 1 with scale drawn from 0.25–0.70."
        ),
        "",
        (
            "Net measures displacement from the starting tip position and path sums all tip travel. Both gives "
            "the fraction of steps when both absolute joint speeds exceeded 0.01 rad/s. Power averages squared "
            "raw commands over ticks and ports. It carries no reward penalty. Zero and random commands run once "
            "per start and pair with every fit. Other rows weight all three fits equally."
        ),
        "",
        (
            "Brackets give pointwise 95% percentile intervals over starts. Each panel uses the same 8,192 "
            "bootstrap draws of 80 starts with replacement (NumPy seed 4939000). Each draw keeps all fits, "
            "conditions and scores of a start together. These intervals condition on the three fits and omit "
            "uncertainty from retraining, exploratory design choices and multiple comparisons."
        ),
        "",
        "## Targets requiring both angles to change",
        "",
        (
            f"The best possible one-joint miss averaged {challenge['bound']:.5f}. In {online['beat']}/{visits} "
            "online visits, late distance fell more than 10⁻⁶ below that start’s bound. Mean maximum absolute "
            f"excursions from the two starting angles were {m['swing0']:.3f} and {m['swing1']:.3f} radians."
        ),
        "",
        *_table(challenge),
        "",
        "## Ordinary starts",
        "",
        *_table(ordinary),
        "",
        "## How the starts were selected",
        "",
        (
            "One CPU LinkWorld batch of 4,096 candidates used Torch seed 4909000. The ordinary sample takes "
            "rows 0–79 without filtering. For the challenge we kept the first 80 later rows where the target "
            "misses both one-joint circles by more than 0.15. With one angle fixed at its initial value, the other "
            "can move the tip along a circle. For each pivot, take the absolute difference between its distance "
            "to the target and its distance to the initial tip. The smaller of these two misses is the bound. "
            "Reaching within 0.10 then requires both angles to change, although drag can move an unpowered joint."
        ),
        "",
        (
            f"Across the entire pool {data['eligible']} candidates passed. The first challenge start was row "
            f"{challenge['first']} and the last was row {last}. We skipped {last + 1 - 2 * N} rows in the scan "
            f"from row 80 through {last}. The remaining {POOL - last - 1:,} "
            f"rows were unused. The ordinary and challenge panels included {ordinary['events']} and "
            f"{challenge['events']} programmed motor changes respectively. Selection used geometry before any "
            "controller ran. No failures or motor changes were excluded. The challenge favors longer initial distances "
            "and difficult geometry. Its rates apply only to that filter. This is a replay of the original public "
            "screen with a single generator seed, without independent confirmation."
        ),
        "",
        "## What the controller saw",
        "",
        (
            "Each arm starts at rest with two freely rotating joints, variable link lengths, rotor inertia, "
            "damping and tip drag that couples the joints. A second pose supplies the reachable target. Six "
            "readings encode target minus fingertip in x and y, two phase-shifted sine encoders and two signals "
            "sampled from cosine encoders, speed and drive. Readings are permuted, signed and scaled by 0.55–1.5. "
            "The two motor ports have random order, polarity, gain, delay and response time. A motor can weaken "
            "or reverse partway through. The controller receives no wiring, pose, selection or event labels."
        ),
        "",
        (
            "All nine Longer checkpoints use fixed weights and fresh recurrent state. Physics had 8,192 "
            "prediction updates with external motor commands. Its own motor output is a diagnostic baseline. "
            "Goals added 24,576 updates. Online names a further 12,288 updates of prior practice. During these "
            "visits only recurrent state evolves. Rhythm forces the second pass at 40 ms in every 80 ms cycle "
            "with price 0.25. Each pass gets the previous step’s reward, initially zero. Per-start seed "
            "4919000 + pool row drives NumPy noise with [seed, 121311], one uniform draw in [−1, 1] per "
            "motor per cycle reused at the second pass. Starts, noise and motor events match across checkpoints."
        ),
        "",
        "## What the controls test",
        "",
        (
            "Zero leaves the arm at rest. Random uses independent uniform commands in [−1, 1] every 40 ms "
            "with no power matching. Swap exchanges the online command sequence between raw ports, preserving "
            "power. Each cut zeros one raw port. All three replays preserve the other dynamics and event timing. "
            "They measure delivery effects at fixed issued commands and cannot assess recovery after a failure."
        ),
        "",
        (
            "Freeze repeats the readings and reward observed after 25 steps. Clock, noise and recurrent updates "
            "continue. Such atypical feedback can drive unstable movement. Zero reward input instead keeps readings "
            "fresh and supplies zero reward from the start. Both interventions still score true rewards. Replay "
            "checks the first 26 issued commands under freeze and the first command under zero reward against online."
        ),
        "",
        "## Sources and reproduction",
        "",
        (
            "The archive records all candidate bounds, selected rows, change times, per-visit measurements "
            "and full checkpoint SHA-256 digests. The links show the first 12 digest characters. Fit 1240 online "
            "matches the viewer’s `r12-long` weights."
        ),
        "",
        "| Fit | Physics | Goals | Online |",
        "|---|---|---|---|",
    ]
    for fit in FITS:
        files = [s for s in data["sources"] if s["fit"] == fit]
        links = [f"[`{s['sha256'][:12]}`]({s['file']})" for s in files]
        lines.append(f"| {fit} | " + " | ".join(links) + " |")
    lines += [
        "",
        (
            "From the repository root, the first command checks and scores the records with NumPy and the "
            "archived checkpoints. The second requires the original Torch CPU environment and compares every "
            "measurement with a fresh run. Neither needs a local training cache."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.reach_probe",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_probe --replay",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="compare all records with a fresh CPU run")
    mode.add_argument("--write", action="store_true", help="measure into a fresh output directory")
    args = parser.parse_args()
    if args.write and path(args.out).exists():
        parser.error("Choose a fresh output directory")
    if args.replay or args.write:
        _run(args.out, args.replay)
    else:
        print(results(summary(args.out)), end="")


if __name__ == "__main__":
    main()
