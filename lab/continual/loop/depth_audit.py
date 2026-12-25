"""Compare Metered's actual request gradients with the three realized continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from . import archive, cohort, interference, private_timing, statistics

ROOT = cohort.FOLDER / "depth-audit"
LAYOUTS = ((4, 2), (6, 3), (5, 1), (8, 2))
POSITIONS = (0, 15, 32, 49, 60, 63)
PATHS = ("sampled", "zero", "one", "two")
DECISIONS = ("first", "second")
MAX_MOTORS = max(m for _, m in LAYOUTS)


def seeds(i):
    start = 896000 + len(LAYOUTS) * cohort.FITS.index(i)
    return tuple(range(start, start + len(LAYOUTS)))


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered depth audit fit")
    return ROOT / f"{i}.npz"


def identity(i):
    private_timing.model(i)
    cfg = private_timing.schedule(i)
    if (cfg.clock, cfg.variety, cfg.steps, cfg.batch, cfg.fast, cfg.bound) != ("metered", 4, 64, 48, 1.0, 4.0):
        raise ValueError("Changed Metered clock or training distribution")
    return {
        "fit": i,
        "source": archive.digest(private_timing.path(i)),
        "seeds": seeds(i),
        "layouts": LAYOUTS,
        "positions": POSITIONS,
        "paths": PATHS,
        "decisions": DECISIONS,
        "batch": cfg.batch,
        "steps": cfg.steps,
        "bound": cfg.bound,
        "rate": cfg.cost,
        "variety": cfg.variety,
    }


def trajectory(net, cfg, layout, seed, at, forced=None):
    """Keep live(), its clamp hooks and the discrete extra() update intact.

    All lives are independent. Changing one draw per row lets us run all
    queries in a batch without ever intervening twice on the same history.
    """
    import torch

    from . import online
    from .practice import Practice

    torch.random.default_generator.manual_seed(int(seed))
    env = Practice(cfg.batch, cfg.steps, *layout, "cpu", variety=cfg.variety, fast=cfg.fast)
    step, extra = env.step, online.extra
    gates, calls, rewards, commands, draws = [], [], [], [], []
    times = torch.as_tensor(at)

    def move(world, u, t):
        state, reward = step(world, u, t)
        if t != len(rewards):
            raise ValueError("Unexpected simulator branch")
        rewards.append(reward.detach())
        commands.append(u.detach())
        return state, reward

    def observe(actor, h, out, x, r, u, noise, price, draw, cap):
        nonlocal quote
        quote = price
        draws.append(draw)
        if forced is not None:
            draw = torch.where((times == len(calls))[:, None], forced, draw)
        # The second logit comes from the first silent forward pass, even
        # when this particular life ends up making no private call.
        outputs = []
        with actor.register_forward_hook(lambda _n, _args, pair: outputs.append(pair[1])):
            state, count = extra(actor, h, out, x, r, u, noise, price, draw, cap)
        one, _ = outputs
        for gate in (out, one):
            gate.retain_grad()
            gates.append(gate)
        calls.append(count.detach())
        return state, count

    quote = None
    net.zero_grad(set_to_none=True)
    with patch.object(env, "step", move), patch.object(online, "extra", observe):
        loss, _ = online.live(net, env, cfg)
        loss.backward()
    if len(calls) != cfg.steps or len(rewards) != cfg.steps:
        raise ValueError("Incomplete trajectory")
    # Each wire receives 1 / (sensors * motors) of the scalar logit gradient.
    # Their sum across all visits must account for the whole shared bias.
    derivative = torch.stack([o.grad[..., 4].double().sum((1, 2)) for o in gates], 1)
    error = abs(derivative.sum() - net.read.bias.grad[4])
    if error > 1.0e-8 + 5.0e-5 * derivative.abs().sum():
        raise ValueError("Request gradients do not reproduce the shared bias gradient")
    prob = torch.stack([o.detach()[..., 4].mean((1, 2)).sigmoid() for o in gates], 1)
    idx = torch.arange(cfg.batch), times
    scale = -cfg.batch * cfg.steps  # ascent on the sum for one life
    return {
        "prob": prob.view(cfg.batch, cfg.steps, 2)[idx].numpy(),
        "gradient": (scale * derivative.view(cfg.batch, cfg.steps, 2)[idx]).numpy(),
        "draw": torch.cat(draws, 1)[idx].numpy(),
        "price": quote[:, 0].numpy(),
        "calls": torch.cat(calls, 1).to(torch.uint8).numpy(),
        "reward": torch.cat(rewards, 1).numpy(),
        "commands": torch.stack(commands, 1).numpy(),
    }


def experiment(net, cfg, layout, seed, positions=POSITIONS):
    import torch

    at = np.resize(positions, cfg.batch)
    base = trajectory(net, cfg, layout, seed, at)
    prob = torch.from_numpy(base["prob"])
    # extra() tests draw < p and draw < p*q. Equality to p*q selects
    # exactly one call. The substitute draws have no gradient.
    pq = prob[:, :1] * prob[:, 1:]
    paths = [base]
    for draw in (torch.ones_like(pq), pq, torch.zeros_like(pq)):
        arm = trajectory(net, cfg, layout, seed, at, draw)
        for k in ("prob", "draw", "price"):
            np.testing.assert_array_equal(base[k], arm[k], err_msg=k)
        paths.append(arm)
    result = {k: base[k] for k in ("prob", "draw", "price")}
    for k in ("gradient", "calls", "reward", "commands"):
        result[k] = np.stack([a[k] for a in paths], axis=1)
    check_replay(result, at)
    return result


def measure(job):
    import torch

    i, layout, seed = job
    with torch.random.fork_rng(devices=[]):
        net = interference.network(private_timing.path(i))
        if net.read.weight.dtype != torch.float32:
            raise ValueError("The Metered audit uses float32")
        data = experiment(net, private_timing.schedule(i), layout, seed)
    data["commands"] = np.pad(data["commands"], ((0, 0), (0, 0), (0, 0), (0, MAX_MOTORS - layout[1])))
    return data


def check_replay(data, at):
    """Verify all paths through issue and the sampled branch through the final backward pass."""
    i = np.arange(len(at))
    p, q = data["prob"].T
    u = data["draw"]
    actual = data["calls"][i, 0, at]
    expected = (u < p).astype(int) + (u < p * q)
    if not np.array_equal(actual, expected) or not np.all(data["calls"][i, 1:, at] == np.arange(3)):
        raise ValueError("Unexpected sampled or forced depth")
    before = np.arange(data["reward"].shape[-1])[None, :] - at[:, None]
    for key in ("commands", "reward", "calls", "gradient"):
        a = data[key]
        np.testing.assert_array_equal(a[i, 1 + actual], a[:, 0], err_msg=key)
        if key != "gradient":
            prefix = before < (0 if key == "calls" else 1)
            for d in range(1, 4):
                np.testing.assert_array_equal(a[:, d][prefix], a[:, 0][prefix], err_msg=key)


def slopes(prob, values):
    """Two partial derivatives of the expected value at fixed branch outcomes."""
    p, q = np.moveaxis(prob, -1, 0)
    a, b = np.moveaxis(np.diff(values, axis=-1), -1, 0)
    return np.stack((p * (1 - p) * (a + q * b), p * q * (1 - q) * b), axis=-1)


def measures(data):
    """Use float64 to sum the remaining rewards and determine conditional expectations."""
    prob = data["prob"].astype(float)
    p, q = np.moveaxis(prob, -1, 0)
    mass = np.stack((1 - p, p * (1 - q), p * q), axis=-1)
    rate = float(data["rate"]) * data["price"].astype(float)
    at = np.resize(data["positions"], int(data["batch"]))
    future = np.arange(int(data["steps"])) > at[:, None, None]
    net = data["reward"][..., 1:, :] - rate[..., None, None] * data["calls"][..., 1:, :]
    gross = np.where(future, net, 0).sum(-1)
    paid = gross - rate[..., None] * np.arange(3)
    estimated = data["gradient"]
    sampled = estimated[..., 0, :]
    averaged = (mass[..., None] * estimated[..., 1:, :]).sum(-2)
    fee = slopes(prob, rate[..., None] * np.arange(3))
    return {
        "paid": (sampled, averaged, slopes(prob, paid)),
        "without_local": (sampled + fee, averaged + fee, slopes(prob, gross)),
        "mass": mass,
        "values": paid,
    }


def check(data, meta):
    n, b, t = len(meta["layouts"]), meta["batch"], meta["steps"]
    schema = {
        "prob": ((2,), np.float32),
        "draw": ((), np.float32),
        "price": ((), np.float32),
        "gradient": ((4, 2), np.float64),
        "calls": ((4, t), np.uint8),
        "reward": ((4, t), np.float32),
        "commands": ((4, t, MAX_MOTORS), np.float32),
    }
    if set(data) != set(meta) | set(schema) or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Changed training source or depth audit protocol")
    for name, (shape, dtype) in schema.items():
        v = data[name]
        if v.shape != (n, b, *shape) or v.dtype != dtype or not np.isfinite(v).all():
            raise ValueError(f"Invalid depth audit {name}")
    if (
        any(np.any((data[k] < 0) | (data[k] > 1)) for k in ("price", "draw", "prob"))
        or np.any(data["calls"] > 2)
        or np.any(abs(data["commands"]) > 1)
        or np.any(abs(data["reward"]) > 1.00001)
    ):
        raise ValueError("Out-of-range depth audit values")
    at = np.resize(meta["positions"], b)
    for j, (_, motors) in enumerate(meta["layouts"]):
        if np.any(data["commands"][j, ..., motors:]):
            raise ValueError("Unexpected padded commands")
        check_replay({k: data[k][j] for k in schema}, at)
    last = at == t - 1
    _, _, truth = measures(data)["paid"]
    residual = data["gradient"][:, last] - truth[:, last, None, :]
    if not last.any() or np.max(abs(residual)) > 1.0e-8:
        raise ValueError("The last request can only incur its fee")


def read(i):
    with np.load(trial(i), allow_pickle=False) as records:
        data = dict(records)
    check(data, identity(i))
    return data


def collect(pool, i, *, resume, replay):
    dst = trial(i)
    if replay or dst.exists():
        recorded = read(i)
        if not replay:
            if resume:
                return
            raise FileExistsError(dst)
    meta = identity(i)
    jobs = [(i, layout, seed) for layout, seed in zip(LAYOUTS, seeds(i), strict=True)]
    batches = list(pool.map(measure, jobs))
    data = {**meta, **{k: np.stack([v[k] for v in batches]) for k in batches[0]}}
    check(data, meta)
    if replay:
        for k, v in data.items():
            np.testing.assert_array_equal(v, recorded[k], err_msg=k)
    else:
        archive.output(dst, **data)
        read(i)
    print("Replayed" if replay else "Recorded", "depth audit", i, flush=True)


def validate():
    files = set()
    for i in cohort.FITS:
        read(i)
        files.add(trial(i))
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Unexpected depth audit archives")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def mean_interval(values):
    """Keep blocks with zero-length directions visible. No interval from incomplete blocks."""
    valid = np.isfinite(values)
    if valid.all():
        return {**statistics.effect(values, np.zeros_like(values)), "undefined": 0}
    return {
        "gain": float(values[valid].mean()) if valid.any() else None,
        "low": None,
        "high": None,
        "undefined": int((~valid).sum()),
        "blocks": [float(x) if ok else None for x, ok in zip(values, valid, strict=True)],
    }


def alignment(estimate, truth):
    """One sign comparison, cosine and ratio per fit, before averaging across fits."""
    n = len(cohort.FITS)
    x, y = estimate.reshape(n, -1), truth.reshape(n, -1)
    length = np.linalg.norm(y, axis=1)
    scale = np.linalg.norm(x, axis=1)

    def divide(a, b):
        return np.divide(a, b, where=b > 0, out=np.full(n, np.nan))

    weight = abs(y).sum(1)
    agreement = 0.5 + 0.5 * divide((np.sign(x) * y).sum(1), weight)
    smaller = divide(np.maximum(-y, 0).sum(1), weight)
    return {
        "agreement": mean_interval(agreement),
        "smaller": mean_interval(smaller),
        "over_smaller": mean_interval(agreement - smaller),
        "cosine": mean_interval(divide((x * y).sum(1), length * scale)),
        "ratio": mean_interval(divide(scale, length)),
        "reference_rms": mean_interval(np.sqrt((y**2).mean(1))),
        "estimate_rms": mean_interval(np.sqrt((x**2).mean(1))),
        "zeros": int((y == 0).sum()),
    }


def summarize(rows):
    if tuple(int(d["fit"]) for d in rows) != cohort.FITS:
        raise ValueError("Expected one depth audit per training block in order")
    data = [measures(row) for row in rows]
    at = np.resize(POSITIONS, int(rows[0]["batch"]))
    last = at == int(rows[0]["steps"]) - 1
    mass, values = (np.stack([v[k] for v in data]) for k in ("mass", "values"))
    n = int(np.prod(values.shape[:2]))  # fits × layouts
    paid = (mass * values).sum(-1)
    baseline = values[..., 0]
    exchanged = np.empty_like(paid)
    for pos in POSITIONS:
        ix = at == pos
        average = mass[:, :, ix].mean(axis=2, keepdims=True)
        exchanged[:, :, ix] = (average * values[:, :, ix]).sum(-1)

    def comparisons(sampled, averaged, truth):
        return {
            key: {name: alignment(x[:, :, ~last, j], truth[:, :, ~last, j]) for j, name in enumerate(DECISIONS)}
            for key, x in (("sampled", sampled), ("averaged", averaged))
        }

    def signals(cost):
        return tuple(map(np.stack, zip(*(v[cost] for v in data), strict=True)))

    sampled, averaged, truth = signals("without_local")
    return {
        "histories": int(n * (~last).sum()),
        "terminal": int(n * last.sum()),
        "terminal_error": float(
            max(
                np.max(abs(r["gradient"][:, last] - v["paid"][2][:, last, None, :]))
                for r, v in zip(rows, data, strict=True)
            )
        ),
        "paid": comparisons(*signals("paid")),
        "without_local": comparisons(sampled, averaged, truth),
        "decision": {
            "over_zero": statistics.effect(paid[:, :, ~last], baseline[:, :, ~last]),
            "over_reassigned": statistics.effect(paid[:, :, ~last], exchanged[:, :, ~last]),
            "hindsight_over_zero": statistics.effect(values.max(-1)[:, :, ~last], baseline[:, :, ~last]),
        },
        "positions": {
            str(pos): {
                "over_zero": statistics.effect(paid[:, :, at == pos], baseline[:, :, at == pos]),
                "over_reassigned": statistics.effect(paid[:, :, at == pos], exchanged[:, :, at == pos]),
                "sampled": [
                    alignment(sampled[:, :, at == pos, j], truth[:, :, at == pos, j])["agreement"] for j in range(2)
                ],
            }
            for pos in POSITIONS
            if pos != int(rows[0]["steps"]) - 1
        },
    }


def summary():
    return summarize([read(i) for i in cohort.FITS])


def results(study):
    from .tables import estimate, number, table

    def rows():
        for cost, title in (("paid", "Paid"), ("without_local", "Local fee removed")):
            for key in ("sampled", "averaged"):
                for name, result in study[cost][key].items():
                    yield title, key.capitalize(), name.capitalize(), result

    parts = [
        "# Does the training gradient point toward useful private updates?",
        "[Protocol and equations](depth-audit-design.md) · [Whole visits](private-timing.md) · [Overview](README.md)",
        (
            f"We compared {study['histories']:,} separate decisions on fresh training worlds across twelve frozen Metered files. "
            "Each decision has three measured outcomes. The first logit controls whether to update memory at all. The second controls a further update conditional on taking the first."
        ),
        "## Direction and size",
        (
            "Agreement gives more weight to larger conditional derivatives. Smaller always suggests lowering the logit. "
            "Cosine compares directions across all probes within a training block. Length divides the training gradient norm by the measured derivative norm. "
            "Brackets give descriptive 95% resampling intervals over training blocks. Undefined counts cover zero lengths in the cosine comparison."
        ),
        table(
            "Charge|Gradient|Logit|Agreement|Smaller|Over smaller|Cosine|Length|Undefined",
            (
                (
                    title,
                    key,
                    name,
                    *(estimate(v[k], 3) for k in ("agreement", "smaller", "over_smaller", "cosine", "ratio")),
                    v["cosine"]["undefined"],
                )
                for title, key, name, v in rows()
            ),
        ),
        (
            "Sampled uses the depth drawn in the actual training calculation. Averaged integrates that gradient over the three possible depths at this instant. "
            "The second half removes the known fee for the current choice on both sides. All later charges remain. "
            "Disagreement after averaging can reflect the approximation for a finite memory change, later request gradients and gradient clamps."
        ),
        (
            f"At {study['terminal']:,} final packets the extra updates could only incur fees. "
            f"The largest absolute difference from that known gradient across all four passes was {study['terminal_error']:.3g}."
        ),
        "## What did a request buy?",
        (
            "These changes use the sum of rewards minus call charges through the end of the training life. Each history has one intervention. "
            "A positive result favors the learned distribution over a fixed stop or reassignment across same-age lives. Prices vary across lives. "
            "Hindsight uses information unavailable to the controller."
        ),
        table(
            "Comparison|Mean change [95% interval]|Positive blocks",
            (
                (label, estimate(study["decision"][k], 6), f"{study['decision'][k]['positive']}/12")
                for k, label in (
                    ("over_zero", "Requested − stop"),
                    ("over_reassigned", "Requested − reassigned"),
                    ("hindsight_over_zero", "Hindsight best − stop"),
                )
            ),
        ),
        "The agreement columns below use the sampled gradient after removing the initial fee. The value changes include all fees.",
        table(
            "Packet|First agreement|Second agreement|Requested − stop|Requested − reassigned",
            (
                (
                    pos,
                    *(number(v["gain"]) for v in row["sampled"]),
                    estimate(row["over_zero"], 6),
                    estimate(row["over_reassigned"], 6),
                )
                for pos, row in study["positions"].items()
            ),
        ),
        (
            "The logits are local to one decision. Changing shared weights affects many decisions and can change which histories occur. "
            "This test cannot establish that a replacement gradient improves training, that extra updates generalize to unfamiliar bodies or that the network plans."
        ),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or args.replay and args.resume or len(set(args.fits)) != len(args.fits):
        parser.error("Use positive process counts, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
