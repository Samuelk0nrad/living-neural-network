"""Replay public LinkWorld motor-identification experiments on CPU."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import (
    archive,
    capacity,
    cohort,
    flight_budget,
    motor_count,
    phase_retention,
    pulse,
    pulse_eval,
)
from .cell import Loop
from .rhythm import Rhythm

RESULTS = cohort.FOLDER / "probes" / "excitation"
JOINTS = (2, 4, 6)
PATTERNS = ("white", "balanced", "renew")
STAGES = ("physics", "goals")
FITS = (1240, 1241, 1242)
HISTORY = 24
AMPLITUDE = pulse_eval.AMPLITUDE


def patterns(commands):
    """Draw both Walsh schedules from the same RNG state, including gain and first block."""
    with torch.random.fork_rng(devices=[]):
        repeat = pulse.signals(commands, "balanced")
    return {
        "white": pulse.signals(commands, "white"),
        "balanced": repeat,
        "renew": pulse.signals(commands, "renew"),
    }


def equal_energy(tapes):
    """One positive scale per life and schedule, keeping every command within [-1, 1]."""
    unit = {k: u / u.square().sum(2, keepdim=True).mean(0, keepdim=True).sqrt() for k, u in tapes.items()}
    peak = torch.stack([u.abs().amax((0, 2), keepdim=True) for u in unit.values()]).amax(0)
    if not torch.isfinite(peak).all():
        raise ValueError("Every life needs finite, nonzero command energy")
    scale = peak.reciprocal().clamp_max(AMPLITUDE)
    return {k: u * scale for k, u in unit.items()}


def schedules(commands):
    """P018. Each tensor is time by life by motor. Draw 48 commands before taking prefixes."""
    n, b, m = commands.shape
    if n != 2 * HISTORY or m not in JOINTS:
        raise ValueError("Expected 48 commands for a two-, four- or six-joint arm")
    raw = patterns(commands)
    native = {k: u.double() for k, u in raw.items()}
    yield n, "equal", equal_energy(native)
    short = {k: u[:HISTORY] for k, u in native.items()}
    yield HISTORY, "native", short

    # Each 2M block uses both polarities of each axis once, in random order.
    axes = torch.cat((torch.eye(m), -torch.eye(m)))
    order = torch.rand(n // (2 * m), b, 2 * m).argsort(2)
    hot = axes[order].transpose(1, 2).reshape(n, b, m) * AMPLITUDE
    short = dict(short, onehot=hot[:HISTORY].double(), signs=short["white"].sign())
    matched = equal_energy(short)

    # Hold the entire multiset of simultaneous motor vectors fixed in every block.
    period = 1 << m.bit_length()
    blocks = HISTORY // period
    rows = matched["balanced"][:period].transpose(0, 1).expand(blocks, b, period, m)
    order = torch.rand(blocks, b, period).argsort(2)
    shuffled = rows.gather(2, order[..., None].expand_as(rows)).transpose(1, 2).reshape(HISTORY, b, m)
    matched["fixed_order"] = shuffled[:period].repeat(blocks, 1, 1)
    matched["new_order"] = shuffled
    yield HISTORY, "equal", matched


def lag(x):
    """One interval back, with zero prehistory at rest."""
    return torch.cat((torch.zeros_like(x[:1]), x[:-1]))


def ridge(x, y, penalty):
    scale = x.norm(dim=-2, keepdim=True).clamp_min(1e-12)
    z = x / scale
    gram = z.mT @ z + penalty * torch.eye(z.shape[-1], dtype=z.dtype, device=z.device)
    return torch.linalg.solve(gram, z.mT @ y) / scale.mT


def identify(commands, readings, *, penalty=1e-4):
    """Fit each life and sensor separately. Only the current input differs in a one-step fork."""
    n, b, m = commands.shape
    if readings.shape[:2] != (n + 1, b) or readings.ndim != 3 or penalty <= 0:
        raise ValueError("Expected initial and post-command readings, and a positive penalty")
    dy = readings.diff(dim=0)
    previous = lag(dy)
    inputs = torch.cat((commands, lag(commands)), -1).transpose(0, 1)
    x = torch.cat(
        (
            inputs[:, None].expand(b, dy.shape[-1], n, 2 * m),
            previous.permute(1, 2, 0).unsqueeze(-1),
            lag(previous).permute(1, 2, 0).unsqueeze(-1),
        ),
        -1,
    )
    beta = ridge(x, dy.permute(1, 2, 0).unsqueeze(-1), penalty)
    return beta[:, :, :m, 0].mT


def truth(env, state, t):
    """Finite differences at this endpoint, retaining velocity, filtered drives and the queue."""
    effects = []
    for axis in torch.eye(env.motors, dtype=state[0].dtype):
        command = AMPLITUDE * axis.expand_as(env.u)
        high, _ = pulse.consequence(env, state, command, t, 1)
        low, _ = pulse.consequence(env, state, -command, t, 1)
        effects.append((high - low).double() / (2 * AMPLITUDE))
    return torch.stack(effects, 1)


def cosine(predicted, actual):
    """Give every motor equal weight, even those with small effects."""
    return torch.nn.functional.cosine_similarity(predicted, actual, dim=-1, eps=1e-14).mean(-1)


def scores(predicted, actual, order):
    tip = (order < 2)[:, None]
    return {
        "cosine": cosine(predicted, actual),
        "tip_cosine": cosine(predicted * tip, actual * tip),
        "sse": (predicted - actual).square().sum((-1, -2)),
        "signal": actual.square().sum((-1, -2)),
    }


def start(env):
    state = tuple(x.double() for x in env.start())
    return (*state[:-1], env.arms(state[0]))


def replay(env, actions):
    state = start(env)
    history = [env.observe(state)]
    for t, u in enumerate(actions):
        state, _ = env.step(state, u, t)
        history.append(env.observe(state, t + 1))
    return state, torch.stack(history)


def measure(env, tapes, *, policy_readings=None):
    """Common target is the starting state for imposed pulses or the original policy endpoint."""
    policy = policy_readings is not None
    common = None if policy else truth(env, start(env), 0)
    results = {}
    for name, u in tapes.items():
        state, x = replay(env, u)
        pred = identify(u, x)
        target = truth(env, state, len(u))
        if common is None:
            if name != "policy" or not torch.equal(x, policy_readings):
                raise ValueError("Policy replay failed to reproduce the sensory history")
            common = target
        data = scores(pred, target, env.order)
        data["common_cosine"] = cosine(pred, common)
        if policy:
            centered = u - u.mean(0)
            data["weakest_sd"] = torch.linalg.svdvals(centered.transpose(0, 1))[:, -1] / len(u) ** 0.5
            data["min_port_sd"] = centered.square().mean(0).sqrt().amin(1)
            strong = identify(u, x, penalty=0.01)
            data["strong_cosine"] = cosine(strong, target)
            data["strong_sse"] = (strong - target).square().sum((1, 2))
        else:
            inputs = torch.cat((u, lag(u)), -1).transpose(0, 1)
            rank = (torch.linalg.svdvals(inputs) > 1e-9).sum(1)
            data["lag_rank"] = rank.double()
            data["full_rank"] = (rank == inputs.shape[-1]).double()
            data["power"] = u.square().sum(2).mean(0)
            instant = ridge(u.transpose(0, 1), x.diff(dim=0).transpose(0, 1), 1e-4)
            data["instant_cosine"] = cosine(instant, target)
        results[name] = data
    return results


def summarize(batches, *, policy=False):
    """Pool skill over effects. Pair cosine by life for imposed tapes and by fit for policies."""
    for name in batches[0]:
        data = {k: torch.stack([batch[name][k] for batch in batches]) for k in batches[0][name]}
        row = {k: float(v.mean()) for k, v in data.items()}
        signal = row.pop("signal")
        row["skill"] = 1 - row.pop("sse") / signal
        if policy:
            row["strong_skill"] = 1 - row.pop("strong_sse") / signal
        ref = {"new_order": "fixed_order", "independent_shift": "shared_shift"}.get(
            name, "policy" if policy else "white"
        )
        delta = data["cosine"] - torch.stack([batch[ref]["cosine"] for batch in batches])
        delta = delta.mean(1) if policy else delta.flatten()
        change = float(delta.mean())
        half = (2.365 if policy else 1.96) * float(delta.std()) / len(delta) ** 0.5
        yield {
            "pattern": name,
            "lives": data["cosine"].numel(),
            **row,
            "reference": ref,
            "cosine_delta": change,
            "low": change - half,
            "high": change + half,
            "pairs": len(delta),
            "wins": int((delta > 0).sum()),
        }


def world(seed, m, batch, steps, *, stable_through=None):
    torch.random.default_generator.manual_seed(seed)
    env = pulse.generate(pulse.Shape("arm", 2 * m + 2, m), batch, steps, "cpu")
    if stable_through is not None and ((env.change >= 0) & (env.change <= stable_through)).any():
        raise ValueError("Unexpected early wiring event")
    return env


def scheduled_rows(m):
    groups = defaultdict(list)
    for i in range(8):
        env = world(2218000 + 100 * JOINTS.index(m) + i, m, 128, 208, stable_through=48)
        for n, mode, tapes in schedules(env.commands[:48]):
            groups[n, mode].append(measure(env, tapes))
    for (n, mode), batches in groups.items():
        for row in summarize(batches):
            yield {"joints": m, "steps": n, "energy": mode, **row}


def drive(env, net, seed):
    """P030. Record actual commands under full-rate feedback, then replay without feedback."""
    stream = Rhythm(net, env.sensors, env.motors, range(seed, seed + env.batch), score_intervals=HISTORY // 2)
    state = start(env)
    readings = [env.observe(state)]
    commands = []
    feedback = np.zeros(env.batch, np.float32)
    for t in range(HISTORY):
        x = readings[-1].numpy()
        if t % 2:
            action = stream.middle(x, feedback)
        else:
            action = stream.start(x, feedback, requests=np.ones(env.batch, bool))
        commands.append(torch.from_numpy(action).double())
        state, reward = env.step(state, commands[-1], t)
        readings.append(env.observe(state, t + 1))
        feedback = reward[:, 0].numpy()
        if t % 2:
            _, feedback = stream.complete(feedback)
    return torch.stack(commands), torch.stack(readings)


def permute(commands, seed):
    """Keep each port's values exactly. Circular shifts also preserve its Fourier magnitudes."""
    n, b, m = commands.shape
    gen = torch.Generator().manual_seed(seed + 2000)
    rows = torch.rand(b, n, 1, generator=gen).argsort(1)
    cols = torch.rand(b, n, m, generator=gen).argsort(1)
    shifts = torch.randint(n, (b, 1, m), generator=gen.manual_seed(seed + 4000))
    times = torch.arange(n)[None, :, None]

    def reorder(index):
        return commands.gather(0, index.transpose(0, 1).expand_as(commands))

    return {
        "policy": commands,
        "rows": reorder(rows),
        "columns": reorder(cols),
        "shared_shift": reorder((times + shifts[:, :, :1]) % n),
        "independent_shift": reorder((times + shifts) % n),
    }


def policy_rows():
    groups = defaultdict(list)
    for i, fit in enumerate(flight_budget.FITS):
        seed = 2231000 + 100 * i
        env = world(seed, 4, 96, 112, stable_through=HISTORY)
        for name, net in (
            ("longer_online", capacity.model("longer", fit, "online")),
            ("flight_long", flight_budget.model("long_run", fit)),
        ):
            u, x = drive(env, net, seed)
            groups[name].append(measure(env, permute(u, seed), policy_readings=x))
    for name, group in groups.items():
        for row in summarize(group, policy=True):
            yield {"model": name, "joints": 4, "steps": HISTORY, **row}


def frozen_models():
    """Pack the public Longer checkpoints in stage-major, then fit-major order."""
    models = []
    for stage in STAGES:
        for fit in FITS:
            w = capacity.model("longer", fit, stage)
            if w.query != "single":
                raise ValueError("This comparison uses native single-call forecasts")
            with torch.device("meta"):
                model = Loop(w.width, attention=w.attention, change=w.change, time_feature=w.time_feature)
            state = {k: torch.tensor(a) for k, a in zip(model.state_dict(), w.arrays, strict=True)}
            model.load_state_dict(state, assign=True)
            models.append(model)
    return pulse.Packed(models).eval()


def neural_batch(net, env, actions):
    """P027. Retain the single-motor vectors before pulse_eval pools their coordinates."""
    state, h, x, reward, noise, price = pulse_eval._history(net, env, actions, HISTORY)
    inputs = tuple(pulse_eval._input(net, v) for v in (x, reward, noise, price))
    effects = []
    for axis in torch.eye(env.motors):
        u = pulse_eval._input(net, AMPLITUDE * axis.expand_as(env.u))
        high, low = pulse.shared_queries(net, h, *inputs, u, -u, None)
        effects.append(high[0] - low[0])
    # Training predicts five times the sensor increment. Commit all queries before branching.
    pred = torch.stack(effects, 1).unflatten(0, (net.groups, env.batch)) / 5
    target = truth(env, state, HISTORY)
    return scores(pred.double() / (2 * AMPLITUDE), target, env.order)


def neural_rows(net, m, rng):
    batches = defaultdict(list)
    changed = 0
    for i in range(6):
        env = world(2227000 + 100 * JOINTS.index(m) + i, m, 16, 28)
        changed += int(((env.change >= 0) & (env.change < HISTORY)).sum())
        for name, u in patterns(env.commands).items():
            batches[name].append(neural_batch(net, env, u))

    n = sum(len(batch["signal"]) for batch in batches["white"])
    # All fits see identical targets within a life. Resample whole lives across all conditions.
    draws = rng.multinomial(n, np.full(n, 1 / n), size=4000) / n
    summary, detail = [], []
    for stage_index, stage in enumerate(STAGES):
        group = slice(stage_index * len(FITS), (stage_index + 1) * len(FITS))
        for name in PATTERNS:
            runs = batches[name]
            label = {"joints": m, "stage": stage, "pattern": name, "lives": n, "changed": changed}
            values = {k: torch.cat([run[k] for run in runs], -1).numpy() for k in runs[0]}
            energy = values["signal"]
            metrics = {k: values[k][group].mean(1) for k in ("cosine", "tip_cosine")}
            metrics["skill"] = 1 - values["sse"][group].sum(1) / energy.sum()
            for j, fit in enumerate(FITS):
                detail.append({**label, "fit": fit, **{k: v[j] for k, v in metrics.items()}})
            mean = {k: v.mean() for k, v in metrics.items()}
            sampled = {k: draws @ values[k][group].mean(0) for k in ("cosine", "tip_cosine")}
            sampled["skill"] = 1 - (draws @ values["sse"][group].mean(0)) / (draws @ energy)
            if name == "white":
                base, reference = mean, sampled
            row = {**label, **mean}
            for k, v in sampled.items():
                lo, hi = np.quantile(v - reference[k], (0.025, 0.975))
                row.update({k + "_vs_white": mean[k] - base[k], k + "_low": lo, k + "_high": hi})
            summary.append(row)
    return summary, detail


def checkpoints():
    files = [capacity.path("longer", fit, stage) for stage in STAGES for fit in FITS]
    for fit in flight_budget.FITS:
        files.extend((capacity.path("longer", fit, "online"), flight_budget.path("long_run", fit)))
    return [{"file": str(path.relative_to(cohort.FOLDER)), "sha256": archive.digest(path)} for path in files]


@torch.inference_mode()
def evaluate():
    scheduled, neural, detail = [], [], []
    rng = np.random.default_rng(2227300)
    with torch.random.fork_rng(devices=[]):
        net = frozen_models()
        for m in JOINTS:
            scheduled.extend(scheduled_rows(m))
            means, fits = neural_rows(net, m, rng)
            neural.extend(means)
            detail.extend(fits)
            print(f"Measured scheduled and neural responses for {m} joints", flush=True)
        policies = list(policy_rows())
    return {"scheduled.csv": scheduled, "policy.csv": policies, "neural.csv": neural, "neural_by_fit.csv": detail}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSVs to a new directory instead of checking the archive")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error("--out must be a new directory")
    sources = checkpoints()
    if args.out is None:
        phase_retention.check(RESULTS / "checkpoints.csv", sources)
        for name, rows in evaluate().items():
            phase_retention.check(RESULTS / name, rows)
        print(f"Matched {RESULTS}")
    else:
        motor_count.save(args.out, {"checkpoints.csv": sources, **evaluate()})
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
