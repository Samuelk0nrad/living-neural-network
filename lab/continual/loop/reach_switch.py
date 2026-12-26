"""Re-score the public mid-reach switch screen or repeat the frozen CPU visits."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, capacity, cohort
from lab.continual.loop.rhythm import Rhythm

ROOT = cohort.FOLDER / "local-study" / "reach-switch"
SEED, POOL, N, T = 4909100, 4096, 80, 200
SWITCH, WINDOW, RADIUS, DT = T // 2, 25, 0.1, 0.04
MISS, BOOT = 0.15, 8192
FITS = (1240, 1241, 1242)
CASES = ("intact", "reverse1", "swap", "half1", "reverse2")
BRANCHES = ("active", "replay", "at_exit")
FIELDS = ("active_late", "replay_late", "late_advantage", "reward_advantage", "command_shift")
CHECKPOINTS = (
    "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345",
    "5fd844488af353196c89246b30265d6aa203daf9f892fe113d95f87483e9b788",
    "b4172deb2ef8691cac0a9f6f88424190e1b07d4fa11c3c0b3337f5e15f2835d9",
)
DIGEST = "173bcac5d8a3ddd6dc2a60ac63914619031096eea005518a12a6159bb7b9a020"


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid reach switch {label}")


def _sources():
    sources = []
    for fit, expected in zip(FITS, CHECKPOINTS, strict=True):
        file = capacity.path("longer", fit, "online")
        _check(archive.digest(file) == expected, f"checkpoint {fit}")
        sources.append(
            {
                "fit": fit,
                "stage": "online",
                "step": capacity.step("longer", fit, "online"),
                "file": file.relative_to(cohort.FOLDER).as_posix(),
                "sha256": expected,
            }
        )
    return sources


def _header():
    return {
        "version": 1,
        "sources": json.dumps(_sources(), sort_keys=True),
        "fits": FITS,
        "cases": CASES,
        "branches": BRANCHES,
        "fields": FIELDS,
        "seed": SEED,
        "pool": POOL,
        "starts": N,
        "ticks": T,
        "ms": int(DT * 1000),
        "switch": SWITCH,
        "window": WINDOW,
        "radius": RADIUS,
        "miss": MISS,
        "noise_base": SEED + 10000,
        "port_seed": SEED + 20000,
        "bootstrap_seed": SEED + 30000,
        "resamples": BOOT,
    }


def _select(lower):
    hard = np.flatnonzero(lower[N:] > MISS)[:N] + N
    _check(len(hard) == N, "candidate count")
    return np.concatenate((np.arange(N), hard))


def _ports():
    return np.random.default_rng(SEED + 20000).integers(2, size=2 * N)


def _world():
    import torch

    from lab.continual.loop.link_world import LinkWorld

    torch.random.default_generator.manual_seed(SEED)
    env = LinkWorld(POOL, T, 6, 2, "cpu", fast=1.0)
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
    data = {
        "lower": lower,
        "rows": rows,
        "ports": _ports(),
        "change": env.change[:, 0].numpy().copy(),
        "start": (env.goal - env.start()[-1][:, 0]).norm(dim=1).numpy(),
    }
    env.change.fill_(-1)
    env.after.fill_(1)
    return env, data


def _intervene(base, case, ports):
    """Apply changes at delivery, after raw-port delay and before rotor filtering."""
    import torch

    env = copy.copy(base)
    _check((base.change == -1).all() and (base.after == 1).all(), "native events")
    if case == "swap":
        env.motor_order = base.motor_order.flip(1)
    elif case != "intact":
        env.change = torch.full_like(base.change, SWITCH)
        env.after = base.after.clone()
        if case == "reverse2":
            env.after.fill_(-1)
        else:
            _check(case in ("reverse1", "half1"), "intervention")
            env.after[torch.arange(base.batch), ports] = -1 if case == "reverse1" else 0.5
    return env


def _visit(env, state, feedback, start, stop, *, driver=None, tape=None):
    import torch

    _check((driver is None) != (tape is None) and start % 2 == stop % 2 == 0, "visit")
    always = np.ones(env.batch, bool)
    commands, distances, draws, rewards = [], [], [], []
    for t in range(start, stop):
        if driver is not None:
            x = env.observe(state, t).numpy()
            u = driver.middle(x, feedback) if t % 2 else driver.start(x, feedback, requests=always)
            cmd = torch.from_numpy(u)
            draws.append(driver.agent.noise.copy())
        else:
            cmd = tape[t - start]
        state, reward = env.step(state, cmd, t)
        feedback = reward[:, 0].numpy()
        if driver is not None and t % 2:
            _, feedback = driver.complete(feedback)
        commands.append(cmd)
        distances.append((state[-1][:, 0] - env.goal).norm(dim=1))
        rewards.append(reward[:, 0])
    d, r = torch.stack(distances, dim=1).numpy(), torch.stack(rewards, dim=1).numpy()
    _check(np.isfinite(d).all() and np.isfinite(r).all(), "visit outcomes")
    return state, feedback, torch.stack(commands), d, r, np.asarray(draws)


def _experiment(base, seeds, ports, fit):
    import torch

    net = capacity.model("longer", fit, "online")
    _check(all(not a.flags.writeable for a in net.arrays), "frozen weights")
    driver = Rhythm(net, base.sensors, base.motors, seeds, score_intervals=T // 2)
    # Share a real prefix, including the pending command, feedback and recurrent state.
    state, feedback, _, past, _, _ = _visit(
        base, base.start(), np.zeros(base.batch, np.float32), 0, SWITCH, driver=driver
    )
    snapshot = [v.clone() for v in state]
    old_feedback = feedback.copy()
    rows = {"pre": past}
    for case in CASES:
        env = _intervene(base, case, ports)
        fork = copy.deepcopy(driver, {id(net): net})
        _check(np.array_equal(fork.agent.h, driver.agent.h) and fork.agent.net is net, "driver fork")
        _, _, commands, live, reward, noise = _visit(env, state, feedback, SWITCH, T, driver=fork)
        if case == "intact":
            tape, samples = commands, noise
        _check(torch.equal(tape[0], commands[0]) and np.array_equal(samples, noise), "first command or noise")
        _, _, issued, replay, reward_replay, _ = _visit(env, state, feedback, SWITCH, T, tape=tape)
        _check(torch.equal(issued, tape) and np.array_equal(live[:, 0], replay[:, 0]), "replay")
        if case == "intact":
            _check(np.array_equal(live, replay) and np.array_equal(reward, reward_replay), "intact replay")
        rows[case] = live
        rows[case + "_replay"] = replay
        rows[case + "_reward_delta"] = reward - reward_replay
        rows[case + "_command_delta"] = (commands - tape).abs().mean(dim=(0, 2)).numpy()

        # Keep active actions through the first out-of-radius state per visit.
        # Then deliver its intact continuation, preserving clock and command queue.
        outside = live > RADIUS
        first = np.where(outside.any(-1), outside.argmax(-1), T - SWITCH)
        keep = np.arange(T - SWITCH)[None, :] <= first[:, None]
        matched = torch.where(torch.from_numpy(keep.T[:, :, None]), commands, tape)
        _, _, _, rescue, _, _ = _visit(env, state, feedback, SWITCH, T, tape=matched)
        _check(np.array_equal(rescue[keep], live[keep]), "active prefix through exit")
        _check(all(torch.equal(x, y) for x, y in zip(state, snapshot, strict=True)), "branch state")
        _check(np.array_equal(old_feedback, feedback), "branch feedback")
        rows[case + "_at_exit"] = rescue
    print(f"Measured Longer {fit}", flush=True)
    return rows


def _pack(rows):
    # Keep every threshold crossing for all three continuations. Compute paired
    # differences before averaging to preserve the original float32 reductions.
    outside, diagnostics = [], []
    for case in CASES:
        live, replay = rows[case], rows[case + "_replay"]
        flags = np.stack((live, replay, rows[case + "_at_exit"])) > RADIUS
        outside.append(np.packbits(flags, axis=-1))
        diagnostics.append(
            np.stack(
                (
                    live[..., -WINDOW:].mean(-1),
                    replay[..., -WINDOW:].mean(-1),
                    (replay - live)[..., -WINDOW:].mean(-1),
                    rows[case + "_reward_delta"].mean(-1),
                    rows[case + "_command_delta"],
                ),
                axis=-1,
            )
        )
    return {
        "pre": rows["pre"][..., -WINDOW:],
        "outside": np.stack(outside),
        "diagnostics": np.stack(diagnostics),
    }


def _measure():
    import torch

    env, data = _world()
    seeds = (SEED + 10000 + data["rows"]).tolist()
    ports = torch.from_numpy(data["ports"])
    trials = [_experiment(env, seeds, ports, fit) for fit in FITS]
    return data | _pack({k: np.stack([r[k] for r in trials]) for k in trials[0]})


def path(root=ROOT):
    return root / "link-world.npz"


def _digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        a = data[key]
        digest.update(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")))
    return digest.hexdigest()


def _outside(data):
    return np.unpackbits(data["outside"], count=T - SWITCH, axis=-1).astype(bool)


def _validate(data):
    visits = (len(FITS), 2 * N)
    shapes = {
        "lower": (POOL,),
        "rows": (2 * N,),
        "ports": (2 * N,),
        "change": (2 * N,),
        "start": (2 * N,),
        "pre": (*visits, WINDOW),
        "outside": (len(CASES), len(BRANCHES), *visits, (T - SWITCH + 7) // 8),
        "diagnostics": (len(CASES), *visits, len(FIELDS)),
    }
    _check(data.keys() == shapes.keys(), "inventory")
    for key, shape in shapes.items():
        a = data[key]
        dtype = {"rows": np.int64, "ports": np.int64, "outside": np.uint8}.get(key, np.float32)
        _check(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(), key)
    _check(np.array_equal(data["rows"], _select(data["lower"])), "selection")
    _check(np.array_equal(data["ports"], _ports()), "port selection")
    flags = _outside(data)
    _check(np.array_equal(np.packbits(flags, axis=-1), data["outside"]), "bit padding")
    active, replay, matched = flags.transpose(1, 0, 2, 3, 4)
    _check(np.array_equal(active[..., 0], replay[..., 0]), "first tick")
    _check(np.array_equal(active.any(-1), matched.any(-1)), "matched exits")
    _check(np.array_equal(active.argmax(-1), matched.argmax(-1)), "first exit")
    _check(np.array_equal(active[0], replay[0]) and np.array_equal(active[0], matched[0]), "intact replay")
    diag = data["diagnostics"]
    _check(not diag[0, ..., 2:].any() and np.array_equal(diag[0, ..., 0], diag[0, ..., 1]), "intact deltas")
    _check(np.allclose(diag[..., 1] - diag[..., 0], diag[..., 2], atol=1e-6, rtol=0), "distance delta")
    _check(_digest(data) == DIGEST, "evidence digest")


def read(root=ROOT):
    """Check all public checkpoint identities and the per-start records with NumPy alone."""
    header = _header()
    with np.load(path(root), allow_pickle=False) as file:
        _check(len(file.files) == len(set(file.files)) and header.keys() <= set(file.files), "inventory")
        for key, value in header.items():
            _check(np.array_equal(file[key], value), key)
        data = {key: file[key] for key in file.files if key not in header}
    _validate(data)
    return data


def validate(root=ROOT):
    _check({p for p in root.rglob("*") if p.is_file()} == {path(root)}, "record set")
    read(root)
    return {path().relative_to(cohort.FOLDER).as_posix(): archive.digest(path(root))}


def _run(root, replay):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    header = _header()
    original = read(root) if replay else None
    with torch.inference_mode():
        data = _measure()
    if replay:
        for key, values in original.items():
            _check(np.array_equal(data[key], values), f"replay {key}")
        print("Replayed all reach switch records")
    else:
        _validate(data)
        root.mkdir(exist_ok=True, parents=True)
        with path(root).open("xb") as file:
            np.savez_compressed(file, **header, **data)
        print(_digest(data))


def _estimate(weights, values, mask):
    """Resample starts, carrying all three fits and the conditional denominator together."""
    if not mask.any():
        return None
    totals = weights @ mask.sum(0).astype(float)
    partial = weights @ (values * mask).sum(0).astype(float)
    ok = totals > 0
    interval = np.quantile(partial[ok] / totals[ok], [0.025, 0.975])
    return {"mean": float(values[mask].mean()), "interval": interval.tolist(), "valid": int(ok.sum())}


def _outcomes(outside, late, pre, weights):
    lost = outside.any(-1)
    held = ~outside[..., -WINDOW:].any(-1)
    exits = pre & lost
    recovered = exits & held
    first = outside.argmax(-1)
    last = outside.shape[-1] - 1 - outside[..., ::-1].argmax(-1)
    # Certify at the end of the first full second of the final uninterrupted run.
    certify = (last + WINDOW - first) * DT
    since_event = (last + WINDOW + 1) * DT
    _check((certify[recovered] >= 1).all() and (since_event[recovered] <= 4).all(), "certification time")
    _check(np.array_equal(pre & held, (pre & ~lost) | recovered), "recovery partition")
    return {
        "all_held": int(held.sum()),
        "held": int((pre & held).sum()),
        "held_by_fit": (pre & held).sum(1).tolist(),
        "held_rate": _estimate(weights, held, pre),
        "uninterrupted": int((pre & ~lost).sum()),
        "exits": int(exits.sum()),
        "exits_by_fit": exits.sum(1).tolist(),
        "recovered": int(recovered.sum()),
        "recovered_by_fit": recovered.sum(1).tolist(),
        "failed": int((exits & ~held).sum()),
        "recovery_rate": _estimate(weights, held, exits),
        "from_exit": _estimate(weights, certify, recovered),
        "from_event": _estimate(weights, since_event, recovered),
        "late": _estimate(weights, late, pre),
        "seconds_out": _estimate(weights, outside.sum(-1) * DT, pre),
    }


def _paired(active, reference, mask, weights):
    return {
        "visits": int(mask.sum()),
        "active": int((mask & active).sum()),
        "reference": int((mask & reference).sum()),
        "active_by_fit": (mask & active).sum(1).tolist(),
        "reference_by_fit": (mask & reference).sum(1).tolist(),
        "active_only": int((mask & active & ~reference).sum()),
        "reference_only": int((mask & ~active & reference).sum()),
        "advantage": _estimate(weights, active.astype(float) - reference, mask),
    }


def _panel(data, section, weights):
    prefix = data["pre"][:, section]
    pre = (prefix <= RADIUS).all(-1)
    outside = _outside(data)[..., section, :]
    held = ~outside[..., -WINDOW:].any(-1)
    intact = held[0, 0]
    stable = pre & ~outside[0, 0].any(-1)
    cases = {}
    for i, case in enumerate(CASES):
        active, replay, after = held[i]
        a_lost, r_lost, _ = outside[i].any(-1)
        joint = pre & a_lost & r_lost
        diag = dict(zip(FIELDS, data["diagnostics"][i, :, section].transpose(2, 0, 1), strict=True))
        cases[case] = {
            "active": _outcomes(outside[i, 0], diag["active_late"], pre, weights),
            "replay": _outcomes(outside[i, 1], diag["replay_late"], pre, weights),
            "at_switch": _paired(active, replay, pre, weights),
            "at_exit": _paired(active, after, pre & a_lost, weights),
            "stable_exit": _paired(active, after, stable & a_lost, weights),
            "stable_replay_exits": int((stable & r_lost).sum()),
            "stable_replay_recovered": int((stable & r_lost & replay).sum()),
            "both_left": int(joint.sum()),
            "both_active_recovered": int((joint & active).sum()),
            "both_replay_recovered": int((joint & replay).sum()),
            "versus_intact": _estimate(weights, active.astype(float) - intact, pre),
            **{name: _estimate(weights, diag[name], pre) for name in FIELDS[2:]},
        }
    indices = data["rows"][section]
    return {
        "cases": cases,
        "first": int(indices[0]),
        "last": int(indices[-1]),
        "bound": float(data["lower"][indices].mean()),
        "start": float(data["start"][section].mean()),
        "suppressed": int((data["change"][section] >= 0).sum()),
        "port1": int(data["ports"][section].sum()),
        "visits": pre.size,
        "pre": int(pre.sum()),
        "pre_by_fit": pre.sum(1).tolist(),
        "pre_distinct": int(pre.any(0).sum()),
        "pre_rate": _estimate(weights, pre, np.ones_like(pre)),
        "pre_distance": float(prefix[pre].mean()),
        "stable": int(stable.sum()),
    }


def summary(root=ROOT):
    data = read(root)
    rng = np.random.default_rng(SEED + 30000)
    weights = rng.multinomial(N, np.full(N, 1 / N), size=BOOT).astype(float)
    return {
        "eligible": int((data["lower"] > MISS).sum()),
        "sources": _sources(),
        "ordinary": _panel(data, slice(0, N), weights),
        "challenge": _panel(data, slice(N, 2 * N), weights),
    }


LABELS = {
    "intact": "None",
    "reverse1": "Reverse one",
    "swap": "Swap",
    "half1": "Half strength",
    "reverse2": "Reverse both",
}
PANELS = (("challenge", "Challenge"), ("ordinary", "Ordinary"))


def _interval(estimate, *, seconds=False, signed=True):
    if estimate is None:
        return "—"
    values = (estimate["mean"], *estimate["interval"])
    if seconds:
        cells = [f"{v:.2f}" for v in values]
    else:
        cells = [f"{100 * v:+.2f}" if signed else f"{100 * v:.2f}" for v in values]
    return f"{cells[0]} [{cells[1]}, {cells[2]}]"


def _rows(data):
    for key, label in PANELS:
        for case in CASES:
            yield f"| {label} | {LABELS[case]} |", data[key]["cases"][case]


def _exits(data, comparison):
    lines = [
        (
            "| Starts | Change | Same exits | Active recovered | Active failed | Replay recovered | Replay failed | "
            "Active − replay (pp) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, case in _rows(data):
        row = case[comparison]
        lines.append(
            f"{label} {row['visits']} | {row['active']} | {row['visits'] - row['active']} | "
            f"{row['reference']} | {row['visits'] - row['reference']} | {_interval(row['advantage'])} |"
        )
    return lines


def _holds(data):
    lines = [
        "| Starts | Change | Never left | Active final | Replay final | Active − replay (pp) | Late distance A / R |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, case in _rows(data):
        a, r = case["active"], case["replay"]
        lines.append(
            f"{label} {a['uninterrupted']} | {a['held']} | {r['held']} | "
            f"{_interval(case['at_switch']['advantage'])} | {a['late']['mean']:.3f} / {r['late']['mean']:.3f} |"
        )
    return lines


def _timing(data):
    lines = [
        "| Starts | Change | Recovered / exited | Recovery % | Seconds from exit | From switch | Seconds outside |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, case in _rows(data):
        a = case["active"]
        lines.append(
            f"{label} {a['recovered']}/{a['exits']} | {_interval(a['recovery_rate'], signed=False)} | "
            f"{_interval(a['from_exit'], seconds=True)} | {a['from_event']['mean']:.2f} | "
            f"{a['seconds_out']['mean']:.2f} |"
        )
    return lines


def results(data):
    ordinary, challenge = data["ordinary"], data["challenge"]
    cases = challenge["cases"]
    reverse, swap = (cases[k]["stable_exit"] for k in ("reverse1", "swap"))
    half = cases["half1"]["at_switch"]
    lines = [
        "# Can the arm recover when its motors change mid-reach?",
        "",
        (
            "[Round 12](README.md) · [Reaching](reach-probe.md) · "
            "[Per-start records](local-study/reach-switch/link-world.npz)"
        ),
        "",
        (
            f"On the two-joint challenge, the fingertip stayed on target throughout the last four seconds in "
            f"**{challenge['stable']} visits** with intact motors and a successful first half. Reversing one motor "
            f"knocked it out of range in {reverse['visits']} of those visits. With feedback the controller "
            f"recovered in **{reverse['active']}/{reverse['visits']}**. Replaying the intact commands after the same "
            f"exit recovered in **{reverse['reference']}/{reverse['visits']}**. Swapping the motor destinations gave "
            f"**{swap['active']} versus {swap['reference']} recoveries in {swap['visits']} exits**."
        ),
        "",
        (
            "This exploratory development screen tests whether continuing to respond after a deviation helps "
            "more than following an old command sequence. The three frozen controllers often recovered after "
            "reversals and swaps. The comparison cannot tell whether they inferred the wiring, which feedback "
            "signals mattered, or whether the response would persist in another visit."
        ),
        "",
        "## What counts as a recovery?",
        "",
        (
            "Each visit lasts eight seconds. A successful first half requires every 40 ms sample from 3.04 through "
            "4.00 s to put the tip within 0.10 arm lengths of the target. An exit is any sample over 0.10 from "
            "4.04 through 8.00 s, even a single tick. A final hold requires all 25 samples from 7.04 through 8.00 s "
            "within range. A recovery requires both an exit and a final hold."
        ),
        "",
        (
            "| Starts | Visits | Successful first half | Failed | By fit (1240 / 1241 / 1242) | "
            "Distinct starts with success | Success % |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in PANELS:
        p = data[key]
        counts = " / ".join(map(str, p["pre_by_fit"]))
        lines.append(
            f"| {label} | {p['visits']} | {p['pre']} | {p['visits'] - p['pre']} | {counts} | "
            f"{p['pre_distinct']}/{N} | {_interval(p['pre_rate'], signed=False)} |"
        )
    lines += [
        "",
        (
            "All visits remain in the archive. The following comparisons condition on first-half success, measured "
            "before any intervention. Brackets give pointwise 95% bootstrap intervals. Differences in hold or "
            "recovery rates use percentage points (pp). A dash marks an empty comparison."
        ),
        "",
        "## What happened after the same deviation?",
        "",
        (
            "The active controller keeps receiving fresh readings and reward. Its paired control issues exactly "
            "the same commands through that visit’s first exit. Starting on the next tick, it uses open-loop "
            "commands from the intact visit at the same clock times. Both branches retain the changed motors, "
            "identical state at the exit, the command in flight and the same time to recover. After a wiring "
            "change the intact tape comes from a different trajectory. This measures ongoing control against that "
            "fallback and cannot separate new feedback from the resulting command differences."
        ),
        "",
        (
            f"Even with intact motors, {cases['intact']['active']['exits']} of {challenge['pre']} challenge visits "
            "left the target. To isolate departures absent under intact delivery, the next table restricts the "
            f"comparison to the {challenge['stable']} challenge and {ordinary['stable']} ordinary visits that "
            "never left with intact motors. Within that subset, each row counts visits that exited under "
            "active control with the indicated change. This selection differs for each change."
        ),
        "",
        *_exits(data, "stable_exit"),
        "",
        "### All active exits, including visits that also left with intact motors",
        "",
        *_exits(data, "at_exit"),
        "",
        "## What if replay starts at the switch?",
        "",
        (
            "Here the control starts its intact command sequence at 4.00 s, before any deviation. This comparison "
            "includes both prevention and recovery. Each row uses every successful first half in its panel. Never "
            "left counts uninterrupted active holds. Active final adds recoveries. Late distance averages the last "
            "second for active (A) and replay (R), including failures."
        ),
        "",
        *_holds(data),
        "",
        (
            f"Halving one motor on the challenge gave {half['active']} active versus {half['reference']} replay "
            f"holds out of {half['visits']}. The interval spans zero. Better recovery on selected exits did not "
            "establish an overall advantage here. Reversing both motors is a severity check. The size of an "
            "intervention alone does not determine how often the controller leaves the target."
        ),
        "",
        "## How long did recovery take?",
        "",
        (
            "For active recoveries, time runs from the first exit or the 4.00 s switch to the 25th sample "
            "of the final uninterrupted run in range. Repeated exits restart the one-second check. These "
            "retrospective means omit failures at 8.00 s and favor earlier, successful exits. Seconds outside "
            "averages time beyond the radius over every successful first half, including failures and zeroes."
        ),
        "",
        *_timing(data),
        "",
        "## How the screen was run",
        "",
        (
            f"A fresh CPU LinkWorld pool of {POOL:,} starts used Torch seed {SEED}. Ordinary starts were "
            "rows 0–79 without filtering. Moving one joint alone from the initial pose traces a circle. "
            "The challenge took the first 80 later rows where the target missed both such circles by over 0.15. "
            f"Across the pool {data['eligible']} qualified. Selected challenge rows ran from {challenge['first']} "
            f"to {challenge['last']}. Both angles must change to get within 0.10, though drag can move an "
            "unpowered joint. This filter favors harder geometry."
        ),
        "",
        (
            f"Mean initial distances were {ordinary['start']:.3f} ordinary and {challenge['start']:.3f} challenge. "
            f"Mean one-joint bounds were {ordinary['bound']:.3f} and {challenge['bound']:.3f}. "
            f"We suppressed {ordinary['suppressed']} and {challenge['suppressed']} native events before the first tick. "
            f"NumPy seed {SEED + 20000} selected one raw port per start for reversal or halving, shared across "
            f"fits and changes. Port 1 was selected on {ordinary['port1']} and {challenge['port1']} starts."
        ),
        "",
        (
            "Longer online denotes the prior training stage. Weights stay frozen. Rhythm processes six anonymous "
            "readings and previous reward and issues two motor commands every 40 ms, forcing the second pass of "
            f"each 80 ms cycle. Exploration uses seed {SEED + 10000} plus pool row. Only recurrent state evolves. "
            "The controller receives no event cue, wiring labels or privileged simulator state."
        ),
        "",
        (
            "Each fit runs one common 100-tick prefix. At 4.00 s each branch inherits the same angles, velocities, "
            "filtered drives, command queue, feedback, observation history and recurrent state. Permanent changes "
            "act after raw-port delay and before rotor filtering, with no impulse or pose jump. Replay verifies "
            "equal first commands, exploration draws, first-step distances, intact distances and rewards, and "
            "identical distances through the first active exit for the delayed replay."
        ),
        "",
        (
            f"Each panel uses {BOOT:,} resamples of 80 starts with replacement (NumPy seed {SEED + 30000}). "
            "Resampling keeps all three fits and conditions together and recomputes conditional denominators. "
            "Empty resamples are omitted. Sparse comparisons can be unstable. Intervals condition on these "
            "three fits and omit retraining uncertainty and adjustments for multiple comparisons. Repeating "
            "this single public screen checks reproducibility and supplies no independent confirmation."
        ),
        "",
        "## Sources and reproduction",
        "",
        (
            "The archive includes candidate bounds, selected rows, original event times, port choices, starting "
            "distances, the last second before the switch, and one out-of-range bit per post-switch tick and "
            "branch. Per-visit diagnostics retain late distances, paired distance and reward differences and mean "
            "absolute command shift. `summary()` returns all comparisons, per-fit counts and valid resample counts."
        ),
        "",
        "| Fit | Longer online checkpoint (SHA-256) |",
        "|---|---|",
    ]
    for source in data["sources"]:
        lines.append(f"| {source['fit']} | [`{source['sha256']}`]({source['file']}) |")
    lines += [
        "",
        (
            "From the repository root, the first command verifies the archive and checkpoints and recomputes "
            "the report with NumPy. The second uses the original Torch CPU environment to repeat every visit "
            "and compare all stored measurements. Neither needs a local training cache."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.reach_switch",
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_switch --replay",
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
