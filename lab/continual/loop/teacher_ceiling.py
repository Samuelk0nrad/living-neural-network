"""Public ColdLesson lookahead diagnostic. Only --write and --replay run the simulator."""

import argparse
import gzip
import hashlib
import io
import itertools
import json
import math
import re
import zlib
from pathlib import Path
from statistics import fmean

from lab.continual.loop import flight_transfer

ROOT = flight_transfer.panel.ROUND / "teacher-ceiling"
FILE = "visits.json.gz"
SEED, BATCH, TAPE = 5013500, 128, 157
PACKETS, PREFIX, STRIDE, HZ = 125, 16, 4, 50
ONLINE = "longer-1240-online"
CASES = ("online", "zero", "h8", "h16", "tied", "rotated", "online16")
LIMITS = {"distance_m_lt": 0.4, "vertical_m": 0.2, "speed_mps": 0.5, "tilt_deg": 15}


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid public teacher {label}")


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _protocol():
    return {
        "seed": SEED,
        "batch": BATCH,
        "tape": TAPE,
        "packets": PACKETS,
        "prefix": PREFIX,
        "refresh": STRIDE,
        "world": "ColdLesson",
        "sensors": 38,
        "motors": 4,
        "tick_hz": HZ,
        "goal": "generated",
        "limits": LIMITS,
        "online": ONLINE,
        "checkpoint_sha256": flight_transfer.SHA[ONLINE],
        "cases": list(CASES),
        "horizons": [8, 16],
        "iterations": 1,
        "start": "zero",
        "rotate": 1,
    }


def _flags(state):
    """Four bits per real 20 ms endpoint. Contact is recorded separately."""
    p, v, q, _, rest, goal, _ = state
    gap = p - goal
    upright = 1 - 2 * q[:, 1:3].square().sum(1)
    bits = (
        (gap.norm(dim=1) < LIMITS["distance_m_lt"]).int()
        + 2 * (gap[:, 2].abs() <= LIMITS["vertical_m"])
        + 4 * (v.norm(dim=1) <= LIMITS["speed_mps"])
        + 8 * (upright >= math.cos(math.radians(LIMITS["tilt_deg"])))
    )
    return rest[:, 0], bits


def _rollout(source, net):
    import torch

    from lab.continual.loop import pulse, teacher

    n = len(source.u)
    actual = pulse.replicate(source, len(CASES))
    # Keep search branches free of instrumentation. Only the real flights count.
    searches = {k: pulse.replicate(source, k) for k in (3, 4)}
    advance = actual._tick
    ticks, commands, rewards = [], [], []

    def record(*args):
        state, reward = advance(*args)
        ticks.append(_flags(state))
        return state, reward

    actual._tick = record
    world = actual.start()
    x = previous_x = source.observe(source.start())
    r = previous_r = torch.zeros_like(source.elapsed)
    last = source.u
    h = net.start(x, last)
    for t in range(PACKETS):
        # The frozen online controller follows its own packets for the entire visit.
        packet = (
            x,
            x - previous_x,
            r,
            r - previous_r,
            last,
            source.noise[t - t % 2],
            source.elapsed * (0.5 if t else 1.0),
            source.elapsed * 0.25,
        )
        h, out = net(h, *packet)
        online = net.motor(out)
        if t % STRIDE == 0:
            short = teacher.target(source, tuple(a[2 * n : 3 * n] for a in world), t, horizon=8)
            count = 3 if t < PREFIX else 4
            states = tuple(a[3 * n : (3 + count) * n] for a in world)
            labels = teacher.target(searches[count], states, t, horizon=16).chunk(count)
            full = labels[0]
            tied = labels[1].mean(1, keepdim=True).expand_as(full)
            rotated = labels[2].roll(1, dims=1)
        handoff = online if t < PREFIX else labels[3]
        command = torch.cat((online, source.u, short, full, tied, rotated, handoff))
        world, result = actual.step(world, command, t)
        commands.append(command)
        rewards.append(result[:, 0])
        last, previous_x, previous_r = online, x, r
        x = source.observe(tuple(a[:n] for a in world), t + 1)
        r = source.feedback(result[:n], t + 1)

    rest, flags = (torch.stack(a, dim=1) for a in zip(*ticks, strict=True))
    _require(rest.shape == (len(CASES) * n, 2 * PACKETS), "tick clock")
    _require(torch.isfinite(rest).all(), "downtime")
    hits = (rest > 0) & (torch.cat((rest[:, :1] * 0, rest[:, :-1]), 1) == 0)
    actions, scores = torch.stack(commands, dim=1), torch.stack(rewards, dim=1)
    visits = []
    for i in range(n):
        trials = {}
        for j, case in enumerate(CASES):
            k = j * n + i
            contacts = hits[k].nonzero().flatten().tolist()
            end = contacts[0] if contacts else 2 * PACKETS
            start = PACKETS if case == "online" else PREFIX if case == "online16" else 0
            held = actions[k, start::STRIDE]
            _require(torch.equal(actions[k, start:], held.repeat_interleave(STRIDE, 0)[: PACKETS - start]), "hold")
            trials[case] = {
                "contacts": contacts,
                "flags": "".join(format(b, "x") for b in flags[k, :end].tolist()),
                "rewards": scores[k].tolist(),
                "commands": torch.cat((actions[k, :start], held)).tolist(),
            }
        order = source.motor_order[i]
        cable = ((order + 1) * source.flip[i, order].int()).tolist()
        visits.append({"index": i, "motors": cable, "delay_ms": round(source.lag[i].item() * 1000), "trials": trials})
    return visits


def _collect():
    import torch

    from lab.continual.loop import interference, pulse
    from lab.continual.loop.cold_lesson import ColdLesson

    with torch.no_grad(), torch.autograd.set_multithreading_enabled(False), torch.random.fork_rng(devices=[]):
        raw = flight_transfer._weights(ONLINE)
        net = pulse.Packed([interference.network(io.BytesIO(raw))]).eval()
        torch.random.default_generator.manual_seed(SEED)
        source = ColdLesson(BATCH, TAPE, 38, 4, "cpu")
        draws = hashlib.sha256()
        for key, value in sorted(vars(source).items()):
            if isinstance(value, torch.Tensor):
                draws.update(_json([key, list(value.shape), str(value.dtype)]))
                draws.update(value.numpy().tobytes())
        return {"protocol": _protocol(), "draws_sha256": draws.hexdigest(), "visits": _rollout(source, net)}


def _bounded(x):
    return type(x) is float and -1 <= x <= 1


def _check_trial(row, case):
    _require(isinstance(row, dict) and row.keys() == {"contacts", "flags", "rewards", "commands"}, "trial")
    hits = row["contacts"]
    _require(isinstance(hits, list) and all(type(t) is int and 0 <= t < 2 * PACKETS for t in hits), "contact")
    _require(all(b > a + HZ for a, b in itertools.pairwise(hits)), "relaunch time")
    end = hits[0] if hits else 2 * PACKETS
    flags = row["flags"]
    _require(isinstance(flags, str) and len(flags) == end and re.fullmatch("[0-9a-f]*", flags), "flight ticks")
    rewards = row["rewards"]
    _require(isinstance(rewards, list) and len(rewards) == PACKETS and all(map(_bounded, rewards)), "reward")
    # Contact and the next 50 ticks score -1. Ignore packets straddling a boundary.
    for t in hits:
        _require(all(v == -1 for v in rewards[(t + 1) // 2 : (t + HZ + 1) // 2]), "downtime reward")
    actions = row["commands"]
    count = PACKETS if case == "online" else PREFIX if case == "online16" else 0
    count += math.ceil((PACKETS - count) / STRIDE)
    _require(isinstance(actions, list) and len(actions) == count, "command count")
    for u in actions:
        _require(isinstance(u, list) and len(u) == 4 and all(map(_bounded, u)), "command")
        if case in ("zero", "tied"):
            _require(len(set(u)) == 1 and (case != "zero" or u[0] == 0), "matched motors")


def _check(study):
    _require(isinstance(study, dict) and study.keys() == {"protocol", "draws_sha256", "visits"}, "inventory")
    _require(_json(study["protocol"]) == _json(_protocol()), "protocol")
    digest = study["draws_sha256"]
    _require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "draws digest")
    visits = study["visits"]
    _require(isinstance(visits, list) and len(visits) == BATCH, "start count")
    for i, visit in enumerate(visits):
        _require(isinstance(visit, dict) and visit.keys() == {"index", "motors", "delay_ms", "trials"}, "visit")
        _require(type(visit["index"]) is int and visit["index"] == i, "start index")
        cable, delay = visit["motors"], visit["delay_ms"]
        _require(type(delay) is int and delay in (0, 40), "queue")
        _require(
            isinstance(cable, list) and all(type(m) is int for m in cable) and sorted(map(abs, cable)) == [1, 2, 3, 4],
            "motor signs",
        )
        rows = visit["trials"]
        _require(isinstance(rows, dict) and rows.keys() == set(CASES), "cases")
        for case in CASES:
            _check_trial(rows[case], case)
        online, handoff = rows["online"], rows["online16"]
        for field in ("rewards", "commands", "flags"):
            end = 2 * PREFIX if field == "flags" else PREFIX
            _require(online[field][:end] == handoff[field][:end], "online prefix")
        first = rows["h16"]["commands"][0]
        _require(rows["rotated"]["commands"][0] == first[-1:] + first[:-1], "rotation")
        _require(abs(rows["tied"]["commands"][0][0] - fmean(first)) < 2e-7, "tied mean")
    return study


def validate(out=ROOT):
    """Validate all matched rows and the frozen model without importing Torch."""
    try:
        raw = gzip.decompress((Path(out) / FILE).read_bytes())
        doc = json.loads(raw)
    except (gzip.BadGzipFile, EOFError, zlib.error, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid public teacher archive") from exc
    _require(isinstance(doc, dict) and doc.keys() == {"study", "sha256"}, "envelope")
    _require(raw == _json(doc) and _sha(_json(doc["study"])) == doc["sha256"], "checksum")
    flight_transfer._weights(ONLINE)
    return _check(doc["study"])


def write(out=ROOT):
    path = Path(out) / FILE
    if path.exists():
        raise FileExistsError(path)
    study = _check(_collect())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(gzip.compress(_json({"study": study, "sha256": _sha(_json(study))}), mtime=0))
    return validate(out)


def replay(out=ROOT):
    study = validate(out)
    _require(_json(_collect()) == _json(study), "replay")
    return study


def _metrics(row):
    # The archive ends this string just before contact, including at the final tick.
    flags = row["flags"]
    longest = max((len(run) for run in re.findall("f+", flags)), default=0)
    held = flags[HZ:].count("f")
    total = 2 * PACKETS
    return {
        "contacts": len(row["contacts"]),
        "clear_prefix": len(flags) >= 2 * PREFIX,
        "clear_2s": len(flags) >= 2 * HZ,
        "clear_5s": len(flags) == total,
        "first_s": min(len(flags) + 1, total) / HZ,
        "stable_s": flags.count("f") / HZ,
        "longest_s": longest / HZ,
        "streak_1s": longest >= HZ,
        "streak_5s": longest >= 5 * HZ,
        "score": held / (total - HZ),
        "sustained": held == total - HZ,
        "reward": fmean(row["rewards"]),
        "after_prefix": fmean(row["rewards"][PREFIX:]),
    }


def summary(study):
    """Report each cell on its observed starts. The queue is drawn once per start."""
    groups = {}
    for visit in study["visits"]:
        signs = "uniform" if len({m > 0 for m in visit["motors"]}) == 1 else "mixed"
        delay = f"{visit['delay_ms']} ms"
        measures = {case: _metrics(row) for case, row in visit["trials"].items()}
        for name in ("all", signs, delay, f"{signs}, {delay}"):
            groups.setdefault(name, []).append(measures)

    counts = {"contacts", "clear_prefix", "clear_2s", "clear_5s", "streak_1s", "streak_5s", "sustained"}
    cells = {}
    for name, visits in groups.items():
        cells[name] = {}
        for case in CASES:
            rows = [v[case] for v in visits]
            stats = {k: (sum if k in counts else fmean)(r[k] for r in rows) for k in rows[0]}
            cells[name][case] = dict(n=len(rows), **stats)
    return {"sha256": _sha(_json(study)), "draws_sha256": study["draws_sha256"], "cells": cells}


def results(data):
    from lab.continual.loop.tables import table

    cells = data["cells"]
    full = cells["all"]["h16"]
    prefix = cells["all"]["online16"]
    online = cells["all"]["online"]
    report = [
        "# Can a simulator teacher keep a cold launch stable?",
        (
            f"With 16 packets of lookahead, the teacher avoided contact for five seconds on "
            f"**{full['clear_5s']}/{BATCH}** launches. It met all four stability limits continuously "
            f"from one to five seconds on **{full['sustained']}/{BATCH}**."
        ),
        (
            f"The frozen online controller reached the handoff without contact on {online['clear_prefix']}/{BATCH} "
            f"starts. After those 16 packets the teacher kept {prefix['clear_5s']}/{BATCH} clear from launch "
            f"through five seconds, compared with {online['clear_5s']}/{BATCH} under continued online control. "
            f"Mean reward over the remaining {PACKETS - PREFIX} packets was {prefix['after_prefix']:.4f} "
            f"and {online['after_prefix']:.4f}, respectively. All starts count."
        ),
        (
            "These are on-policy simulator trajectories. Each teacher replans from states reached under its own "
            "commands, with access to differentiable physics and native reward. Only the handoff prefix follows "
            "the frozen policy. This measures privileged control and recovery. No student was trained, and "
            "these flights cannot establish that the anonymous readings suffice to infer the targets."
        ),
        (
            f"One public ColdLesson batch (seed {SEED}) pairs all methods on the same {BATCH} generated goals, "
            "dynamics, wiring, noise and motor queues. Each start has 38 readings and four motors. The visit "
            f"uses {PACKETS} of {TAPE} allocated 40 ms packets. H8 and H16 take one normalized gradient step "
            "from zero with the default line search over a held command for 8 or 16 packets. They issue the "
            "winner for four packets, then replan. The final hold lasts one scored packet."
        ),
        (
            "Tied broadcasts the H16 winner’s mean and rotated shifts its wires cyclically by one. Both act "
            "after search on each arm’s own trajectory. Zero sends neutral commands, which still provide lift. "
            f"Online runs `{ONLINE}` every packet. Online16 switches to H16 at 0.64 s, retaining the reached "
            "state, including any queued command."
        ),
        (
            "Clear requires no contact. Every 20 ms, stability requires distance to the fixed generated goal "
            "<0.4 m, absolute vertical error ≤0.2 m, speed ≤0.5 m/s and tilt ≤15°. First contact ends credit "
            "permanently. Streaks can begin at launch. Hold requires every tick from just after one second "
            "through five seconds. Score divides qualifying ticks in this window by all 200 ticks. Reward "
            "averages every packet, including contacts, downtime and relaunches."
        ),
        (
            "First is mean time to first contact including the contact tick, capped at five seconds. Stable "
            "and longest give the mean total stable duration and the mean longest streak per start. Contacts "
            "counts all impacts. The other event counts refer to starts."
        ),
    ]
    for name, arms in cells.items():
        report.append(f"## {name.capitalize()} ({arms['h16']['n']} starts)")
        rows = []
        for case, r in arms.items():
            rows.append(
                (
                    case,
                    r["clear_2s"],
                    r["clear_5s"],
                    r["streak_1s"],
                    r["streak_5s"],
                    r["sustained"],
                    f"{r['score']:.2%}",
                    f"{r['first_s']:.3f}",
                    f"{r['stable_s']:.3f}",
                    f"{r['longest_s']:.3f}",
                    r["contacts"],
                    f"{r['reward']:.4f}",
                )
            )
        report.append(
            table(
                "Method|Clear 2 s|Clear 5 s|Streak ≥1 s|Streak 5 s|Hold|Score|First s|Stable s|Longest s|Contacts|Reward",
                rows,
            )
        )
        if name == "all":
            report.append(
                "The remaining tables split the same visits by uniform or mixed motor signs and by the "
                "randomly assigned queue. These small groups are descriptive. No start is retested with "
                "a different queue or sign pattern."
            )
    report.extend(
        (
            "## Reproduction",
            (
                "Run `python -m lab.continual.loop.teacher_ceiling` to validate the [matched rows]"
                "(teacher-ceiling/visits.json.gz) offline and print this report. Use `--json` for all summaries, "
                "`--replay` for an exact CPU comparison or `--write --out DIR` to collect a fresh copy. "
                "Use the same Torch build and one CPU thread for exact replay."
            ),
            (
                "Each row stores zero-based contact ticks, all packet rewards and commands at issue times. "
                "Each hexadecimal digit before contact records the distance, vertical, speed and tilt checks "
                "in bits 0 through 3. Only `f` passes all four. Signed one-based motor indices map physical "
                "rotors to anonymous wires."
            ),
            (
                f"Study SHA-256 `{data['sha256']}` • Draws SHA-256 `{data['draws_sha256']}` • "
                f"Online SHA-256 `{flight_transfer.SHA[ONLINE]}`"
            ),
        )
    )
    return "\n\n".join(report) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.write or args.replay:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    run = write if args.write else replay if args.replay else validate
    data = summary(run(args.out))
    print(json.dumps(data, indent=2, allow_nan=False) if args.json else results(data), end="\n" if args.json else "")


if __name__ == "__main__":
    main()
