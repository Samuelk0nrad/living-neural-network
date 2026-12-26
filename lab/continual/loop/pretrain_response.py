"""One hidden motor reversal, paired with unchanged wiring in each generated life."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np

from . import archive, cohort, pretrain_probe
from . import pretrain_scale as study

ROOT = cohort.FOLDER / "local-study" / "response"
FILE = "paired.npz"
SHAPES = (("arm", 9, 3), ("flight", 8, 2))
BATCH = 48
AT = 16
PACKETS = (0, 4, 8, 16, 32)
STEPS = AT + PACKETS[-1] + 1
FIRST = 5013600
RESAMPLE = 5013620
DRAWS = 20000
AMPLITUDE = 0.7
TOTALS = ("count", "nonzero", "weight", "correct", "actual2", "predicted2", "error2")
BRANCHES = ("reversed", "unchanged", "reversed_replay")


def _sources(fit):
    with np.load(study.trial(fit), allow_pickle=False) as data:
        if data["fit"] != fit or tuple(data["cases"]) != study.CASES or tuple(data["stages"]) != study.STAGES:
            raise ValueError("Wrong physics budget pair")
        sources = [[archive.digest(study.path(c, fit, s)) for s in study.STAGES] for c in study.CASES]
        if not np.array_equal(data["sources"], sources):
            raise ValueError("Checkpoint bytes differ from the original training study")
    return sources


def protocol():
    return {
        k: np.asarray(v)
        for k, v in {
            "version": 1,
            "fits": study.FITS,
            "stages": study.STAGES,
            "cases": study.CASES,
            "physics": study.PHYSICS,
            "families": [s[0] for s in SHAPES],
            "layouts": [s[1:] for s in SHAPES],
            "batch": BATCH,
            "at": AT,
            "steps": STEPS,
            "packets": PACKETS,
            "ms": 40,
            "price": 0.25,
            "amplitude": AMPLITUDE,
            "intervention": "one new signal reversed",
            "history": "white",
            "sides": BRANCHES[:2],
            "branches": BRANCHES,
            "fields": TOTALS,
            "draws": DRAWS,
            "resample": RESAMPLE,
            "seeds": FIRST + np.arange(len(study.FITS) * len(SHAPES)).reshape(len(study.FITS), -1),
            "sources": [_sources(fit) for fit in study.FITS],
        }.items()
    }


def _twins(shape, seed):
    import torch

    from . import actuator_lesson, pulse

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        source = pulse.generate(pulse.Shape(*shape), BATCH, STEPS, "cpu")
        # Remove unrelated events. Keep physical lag, queued commands, crashes and recovery.
        if shape[0] == "arm":
            source.change.fill_(-1)
        else:
            source.switch.fill_(-1)
        env = actuator_lesson.apply_strength(source, "reverse", at=AT, paired=True)
    mask = env._after[:BATCH].lt(0)
    if not (mask.sum(-1) == 1).all() or not (env._after[BATCH:] == 1).all():
        raise ValueError("Expected one reversed port and an unchanged twin")
    return env, mask.repeat(2, 1) * AMPLITUDE


def _forecast(net, env, axis):
    """Reuse the very same command tape and state trajectory at all five queries."""
    import torch

    from . import pulse, pulse_eval

    def feed(value):
        return pulse_eval._input(net, value)

    world = env.start()
    x, reward, u = env.observe(world), torch.zeros_like(env.elapsed), env.u
    h = net.start(feed(x), feed(u))
    last_x, last_r = x, reward
    half, fee = torch.full_like(reward, 0.5), torch.full_like(reward, 0.25)
    rows = []
    tape = hashlib.sha256()
    for v in (axis, env.commands, env.noise):
        tape.update(v.numpy().tobytes())
    for t in range(STEPS):
        noise = env.noise[t - t % 2]
        packet = x, x - last_x, reward, reward - last_r, u, noise, half if t else env.elapsed, fee
        for v in (x, reward):
            tape.update(v.numpy().tobytes())
        h, _ = net(h, *map(feed, packet))
        if t - AT in PACKETS:
            a, b = pulse.shared_queries(net, h, *map(feed, (x, reward, noise, fee, axis, -axis)), None)
            p = ((a[0] - b[0]) / 5).reshape(net.groups, 2, BATCH, -1)
            hi, _ = pulse.consequence(env, world, axis, t, 1)
            lo, _ = pulse.consequence(env, world, -axis, t, 1)
            y = (hi - lo).reshape(2, BATCH, -1)
            tape.update(y.numpy().tobytes())
            if t == AT:
                if not all(torch.equal(*v.chunk(2)) for v in world) or not torch.equal(p[:, 0], p[:, 1]):
                    raise ValueError("Different worlds or forecasts before any reversed response")
                if not torch.equal(y[0], -y[1]):
                    raise ValueError("First pulse did not reverse the true response")
            sides = [pulse_eval._totals(p[:, i, None], y[i])[:, 0] for i in range(2)]
            rows.append(torch.stack(sides, 1))
        if t < STEPS - 1:
            last_x, last_r, u = x, reward, env.commands[t]
            world, result = env.step(world, u, t)
            x, reward = env.observe(world, t + 1), env.feedback(result, t + 1)
    return torch.stack(rows).numpy(), tape.hexdigest()


class _Recorder:
    """Capture full commands from pulse_shift without altering the policy or its state."""

    def __init__(self, net):
        self.net = net
        self.groups, self.mix_weight, self.start = net.groups, net.mix_weight, net.start
        self.commands = []

    def __call__(self, *args):
        return self.net(*args)

    def motor(self, output):
        u = self.net.motor(output)
        self.commands.append(u.clone())
        return u


def _control(net, env):
    """Issue live actions separately. Replay unchanged actions on both physical branches."""
    import torch

    from . import pulse, pulse_shift

    trace = _Recorder(net)
    active = pulse_shift._play(trace, env, AT)
    # _play calls the reversed twin first, then the unchanged twin, at each step.
    if len(trace.commands) != 2 * len(active):
        raise ValueError("Expected two command blocks per step")
    replay = pulse.replicate(env, net.groups)
    world = replay.start()
    results = []
    for t, u in enumerate(trace.commands[1::2]):
        if t <= AT and not torch.equal(u, trace.commands[2 * t]):
            raise ValueError("Actions differ before receipt of a reversed response")
        command = u.reshape(net.groups, BATCH, -1).repeat_interleave(2, dim=0).reshape_as(replay.u)
        world, r = replay.step(world, command, t)
        results.append(r.reshape(net.groups, 2, BATCH))
    tape = torch.stack(results).double()
    if not torch.equal(tape[:, :, 1], active[:, :, 1]) or not torch.equal(tape[: AT + 1], active[: AT + 1]):
        raise ValueError("Unchanged replay or shared prefix differs")
    reward = torch.stack((active[:, :, 0], active[:, :, 1], tape[:, :, 0]), 2).numpy()
    return np.stack([reward[AT + a : AT + b].mean(0) for a, b in itertools.pairwise(PACKETS)])


def measure():
    import torch

    data = protocol()
    n, m = data["seeds"].shape
    totals = np.empty((n, m, len(study.STAGES), len(PACKETS), 2, 2, len(TOTALS)))
    rewards = np.empty((n, m, len(PACKETS) - 1, 2, len(BRANCHES), BATCH))
    tapes = np.empty((n, m), dtype="U64")
    with torch.no_grad():
        for i, fit in enumerate(study.FITS):
            for k, stage in enumerate(study.STAGES):
                net, _ = pretrain_probe.load_pair(fit, stage)
                for j, shape in enumerate(SHAPES):
                    env, axis = _twins(shape, data["seeds"][i, j])
                    totals[i, j, k], digest = _forecast(net, env, axis)
                    if k and digest != tapes[i, j]:
                        raise ValueError("Changed commands, observations, noise, port or labels across stages")
                    tapes[i, j] = digest
                    if stage == "online":
                        rewards[i, j] = _control(net, env)
            print("Measured reversal pair", fit, flush=True)
    return dict(data, totals=totals, rewards=rewards, tapes=tapes)


def check(data):
    """Check inputs, matched labels and branch identities without the training runtime."""
    expected = protocol()
    if set(data) != {*expected, "totals", "rewards", "tapes"}:
        raise ValueError("Wrong response record fields")
    for key, value in expected.items():
        if data[key].dtype != value.dtype or not np.array_equal(data[key], value):
            raise ValueError(f"Changed response protocol or source: {key}")
    n, m = expected["seeds"].shape
    tapes = data["tapes"]
    if tapes.shape != (n, m) or tapes.dtype != "U64" or np.unique(tapes).size != n * m:
        raise ValueError("Missing or repeated history fingerprints")
    if any(len(s) != 64 or len(bytes.fromhex(s)) != 32 for s in tapes.flat):
        raise ValueError("Invalid history fingerprint")
    rewards = data["rewards"]
    if rewards.shape != (n, m, len(PACKETS) - 1, 2, len(BRANCHES), BATCH) or rewards.dtype != np.float64:
        raise ValueError("Invalid control panel")
    if not np.isfinite(rewards).all() or (np.abs(rewards) > 1).any():
        raise ValueError("Invalid physical rewards")
    x = data["totals"]
    if x.shape != (n, m, len(study.STAGES), len(PACKETS), 2, 2, len(TOTALS)) or x.dtype != np.float64:
        raise ValueError("Invalid forecast axes")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid forecast sums")
    count, nonzero, weight, correct, actual, predicted, error = np.moveaxis(x, -1, 0)
    sizes = BATCH * expected["layouts"][:, 0]
    if (count != sizes[None, :, None, None, None, None]).any():
        raise ValueError("Invalid sensor count")
    if (nonzero != np.floor(nonzero)).any() or (nonzero > count).any() or (nonzero == 0).any():
        raise ValueError("Invalid nonzero count")
    if (actual == 0).any() or (weight == 0).any() or (correct > weight).any():
        raise ValueError("Invalid target energy or signed credit")
    if (weight**2 > nonzero * actual + 1e-8).any() or (weight**2 < actual - 1e-8).any():
        raise ValueError("Inconsistent target magnitudes")
    if (np.abs(actual + predicted - error) > 2 * np.sqrt(actual * predicted) + 1e-8).any():
        raise ValueError("Impossible forecast error")
    for target in (nonzero, weight, actual):
        if (target != target[:, :, :1, :, :1]).any() or (target[:, :, :, 0, :, 0] != target[:, :, :, 0, :, 1]).any():
            raise ValueError("Mismatched paired pulse targets")
    # At onset the forecasts are identical and the true effects are exact opposites.
    for values, expected_sum in ((correct, weight), (error, 2 * (actual + predicted))):
        if not np.allclose(values[:, :, :, 0].sum(-1), expected_sum[:, :, :, 0, :, 0], rtol=1e-12, atol=1e-12):
            raise ValueError("Inconsistent first reversed pulse")
    if not np.array_equal(predicted[:, :, :, 0, :, 0], predicted[:, :, :, 0, :, 1]):
        raise ValueError("First forecasts should match")


def write(data, root=ROOT):
    check(data)
    root.mkdir(exist_ok=True, parents=True)
    with (root / FILE).open("xb") as stream:
        np.savez_compressed(stream, **data)


def read(root=ROOT):
    with np.load(root / FILE, allow_pickle=False) as record:
        if len(set(record.files)) != len(record.files):
            raise ValueError("Duplicate response fields")
        data = dict(record)
    check(data)
    return data


def validate(root=ROOT):
    read(root)
    return {str((ROOT / FILE).relative_to(cohort.FOLDER)): archive.digest(root / FILE)}


def _estimate(values, draws):
    low, high = np.quantile(values[draws].mean(1), [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "positive": int((values > 0).sum()),
        "low": float(low),
        "high": float(high),
        "paired": values.tolist(),
    }


def _contrast(v, draws):
    """Input axes are paired fits, budgets and branches. Subtract Long minus Short within each fit."""
    means = v.mean(0)
    changes = v[:, 1] - v[:, 0]
    result = {
        "short": means[0].tolist(),
        "long": means[1].tolist(),
        "delta": _estimate(changes[:, 0], draws),
        "net": _estimate(changes[:, 0] - changes[:, 1], draws),
    }
    if v.shape[2] == 3:
        result["response"] = _estimate(changes[:, 0] - changes[:, 2], draws)
    return result


def summary(root=ROOT):
    data = read(root)
    draws = np.random.default_rng(RESAMPLE).integers(0, len(study.FITS), (DRAWS, len(study.FITS)))
    out = {}
    for j, (name, _, _) in enumerate(SHAPES):
        body = out[name] = {}
        for k, stage in enumerate(study.STAGES):
            x = data["totals"][:, j, k]
            skill = 1 - x[..., 6] / x[..., 4]
            direction = x[..., 3] / x[..., 2]
            gain = np.sqrt(x[..., 5] / x[..., 4])
            body[stage] = {
                key: [_contrast(v[:, t], draws) for t in range(len(PACKETS))]
                for key, v in (("skill", skill), ("direction", direction), ("gain", gain))
            }
        # Each archived reward is a per-life interval mean. Weight intervals by length for the full visit.
        windows = data["rewards"][:, j].mean(-1)
        whole = np.average(windows, weights=np.diff(PACKETS), axis=1)
        body["control"] = [_contrast(v, draws) for v in (*np.moveaxis(windows, 1, 0), whole)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Directory holding the paired archive")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true", help="Validate and print Markdown with NumPy only")
    mode.add_argument("--replay", action="store_true", help="Repeat every visit and compare all stored arrays")
    mode.add_argument("--write", action="store_true", help="Create a new archive without replacing any file")
    args = parser.parse_args()
    if args.report:
        print(results(summary(args.out)), end="")
        return
    if args.write and (args.out / FILE).exists():
        parser.error("Use --out with a new directory or --replay to verify the existing file")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.write:
        write(measure(), args.out)
    else:
        saved = read(args.out)
        fresh = measure()
        check(fresh)
        for key in saved:
            if not np.array_equal(saved[key], fresh[key]):
                raise ValueError(f"Different reversal replay: {key}")
        print("Replayed all paired responses")


def results(data):
    def pair(row, j):
        return f"{row['short'][j]:.3f} / {row['long'][j]:.3f}"

    def interval(stat):
        return f"{stat['mean']:+.4f} [{stat['low']:+.4f}, {stat['high']:+.4f}]"

    labels = {"arm": "Arm", "flight": "Planar flight"}
    early = data["arm"]["physics"]["skill"][2]
    goals = data["arm"]["goals"]["skill"][2]
    final = data["arm"]["online"]["skill"][2]
    lines = [
        "# How quickly does a motor forecast recover after a reversal?",
        "",
        (
            "[Physics budgets](pretrain-scale.md) · [Unchanged forecasts](pretrain-probe.md) · "
            "[Paired records](local-study/response/paired.npz)"
        ),
        "",
        (
            f"After eight new commands (320 ms), arm forecast skill on the reversed motor was **{pair(early, 0)}** "
            "for short and long physics training. Subtracting the advantage on unchanged twins left "
            f"{early['net']['mean']:+.3f} in favor of the longer schedule, positive in "
            f"{early['net']['positive']}/8 pairs. After goal training that net gain was "
            f"{interval(goals['net'])}, with both reversed forecasts below zero. At the final online checkpoints it was "
            f"{final['net']['mean']:+.3f}, positive in {final['net']['positive']}/8. "
            "The final controllers earned similar rewards when they chose their own actions."
        ),
        "",
        "## What the controller saw",
        "",
        (
            "For each fit from 1240 to 1247 we generated 48 arms (9 readings, 3 motors) and 48 planar flight rigs "
            "(8 readings, 2 motors). Short and long used 2,048 and 8,192 physics updates. Both then received "
            "6,144 goal and 3,072 online updates. We tested the frozen weights after each stage. The longer "
            "schedule changes the amount of data, number of optimizer steps and learning rate decay together."
        ),
        "",
        (
            "After 16 commands we secretly reversed one random port on one copy of each body. Its twin retained "
            "the original wiring. The change applied to newly issued commands. The queue, mechanical state and "
            "recurrent memory continued. We disabled unrelated arm wiring changes and flight target jumps, "
            "keeping the ordinary delays, collisions and relaunches. Every packet took 40 ms."
        ),
        "",
        "## Forecasts with identical commands",
        "",
        (
            "Both twins received the same random command sequence across all budgets and stages. Their readings "
            "and rewards could diverge after the reversal. At each listed time we queried only the affected port, "
            "using +0.7 and −0.7 with other commands zero. Queries branched from the current state without "
            "advancing it. We compared the forecast difference to the next sensor difference from two physical "
            "branches. At packet zero the controller has seen no changed response. Its forecasts must match across "
            "twins while the true responses have opposite signs."
        ),
        "",
        (
            "Pairs show **short / long**. Skill is one minus squared error divided by squared physical response. "
            "Zero matches forecasting no effect. Direction weights sign agreement by absolute response, with half "
            "credit for ties. We pool readings within each fit, then average the fits equally. Rig crashes and "
            "delays can produce a zero immediate response. Errors on those rows still count toward squared error."
        ),
        "",
        (
            "The net gain is (long − short on reversed bodies) − (long − short on unchanged bodies). "
            "It compares disruption at a given time. The larger initial error of a stronger model can give it "
            "more room to recover. Intervals are pointwise 95% percentiles from 20,000 resamples of the eight "
            "paired fits. Wins count strictly positive net differences. These exploratory comparisons share "
            "training fits with earlier studies and cover multiple times and outcomes."
        ),
    ]
    for name, label in labels.items():
        lines += [
            "",
            f"### {label}",
            "",
            (
                "| Stage | Packets | Reversed skill | Unchanged skill | Net skill gain [95% interval] | Wins | "
                "Reversed direction | Unchanged direction |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for stage in study.STAGES:
            rows = data[name][stage]
            for t, skill, direction in zip(PACKETS, rows["skill"], rows["direction"], strict=True):
                lines.append(
                    f"| {stage.title()} | {t} | {pair(skill, 0)} | {pair(skill, 1)} | "
                    f"{interval(skill['net'])} | {skill['net']['positive']}/8 | "
                    f"{pair(direction, 0)} | {pair(direction, 1)} |"
                )
    lines += [
        "",
        "## What happened when the final controllers acted?",
        "",
        (
            "We restarted the same worlds with fresh memory and let each final controller act every 40 ms. "
            "The reversed and unchanged twins received identical actions up to and including the first changed "
            "command. A third branch replayed the unchanged twin’s complete commands through the reversed wiring. "
            "We verified that the tape reproduces the unchanged twin exactly on intact wiring. All lives count, "
            "including time spent grounded."
        ),
        "",
        (
            "Entries show mean physical reward, **short / long**. Each window counts transitions after the "
            "reversal. The last row per body includes all 32 transitions (1.28 seconds). The net gain subtracts "
            "the long advantage on unchanged twins from its advantage on reversed twins."
        ),
        "",
        (
            "| Body | Packets | Reversed | Unchanged | Reversed with replay | Reversed gain [95% interval] | "
            "Net gain [95% interval] |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    windows = [f"{a + 1}–{b}" for a, b in itertools.pairwise(PACKETS)] + ["1–32"]
    for name, label in labels.items():
        for window, row in zip(windows, data[name]["control"], strict=True):
            lines.append(
                f"| {label} | {window} | {pair(row, 0)} | {pair(row, 1)} | {pair(row, 2)} | "
                f"{interval(row['delta'])} | {interval(row['net'])} |"
            )
    arm, flight = (data[key]["control"][-2] for key in labels)
    lines += [
        "",
        (
            "Over packets 17–32, the long-minus-short difference in the benefit of live control over replay "
            f"was {interval(arm['response'])} on arms and {interval(flight['response'])} in flight. "
            "The long controller’s replay alone did better on arms and worse in flight. A large advantage "
            "over its own replay can reflect a poor tape. This control measures the value of continuing "
            "to respond relative to that fallback. It cannot establish that the controller identified the "
            "wiring or used its sensor forecast to steer."
        ),
        "",
        (
            "The forced and closed-loop visits follow different trajectories. The imposed histories show how "
            "the existing forecast output changes with experience. They cannot establish why the training "
            "stages differ, how much information other readouts could recover, or a causal effect on control."
        ),
        "",
        "## Reproduction",
        "",
        (
            "For fit index i starting at zero, seed 5013600 + 2i draws the arm batch and the next seed draws "
            "the rig batch. Resampling uses NumPy default_rng(5013620). The record includes all 48 checkpoint "
            "digests, history and label fingerprints, pooled sensor totals and per-life interval rewards."
        ),
        "",
        (
            "The first command validates the archive and prints this page with NumPy alone. The second runs "
            "the measurements on CPU and checks every field. For a fresh archive use `--write --out fresh-directory` "
            "in place of `--replay`. Exact replay can depend on numerical libraries."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.pretrain_response --report",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "python -m lab.continual.loop.pretrain_response --replay",
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
