"""Optional CPU diagnostic of motor polarity after 16 public ColdLesson commands."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("research/round-12")
COLD = Path("lab/.cache/r12/sprint/cold-plain-a")
RESULT = ROOT / "probes/polarity.npz"
HASHES = {
    "physics": "bbdd36f1251dc5a0625d8154f89e9fc5ec9b25d9bf1285e37dc15158d3dc4425",
    "online": "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345",
    "reward": "c53118145c7bcdf80bd22acb84779dd9d86e020b6a2b5087dde898fe9f534e2d",
    "both": "be9f115d8b50f4ce4735fee8e6545e52d36a804388e7baf0b81c81bb3f40f007",
}
PUBLIC = ("physics", "online")
MODES = ("balanced", "auto")
START, BATCH, STEPS, HALF = 5011300, 32, 16, 16
RIDGE = 1e-4
HEADS = {
    "pool": ("attn",),
    "moments": ("attn", "mean", "std"),
    "external": ("first_external",),
    "priv": ("flow_known",),
}
SCORES = ("raw", "command", "forecast", "command_donor", "forecast_donor") + tuple(
    name + suffix for name in HEADS for suffix in ("", "_donor", "_label_perm")
)


def checkpoint(name, cold=COLD):
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cell import Loop

    file = ROOT / f"capacity/models/longer-1240-{name}.npz" if name in PUBLIC else cold / f"control-{name}.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Different weights for {name}")
    net = Loop(128, attention=1, change=40)
    with np.load(file, allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    return pulse.Packed([net]).eval()


def identify(xs, actions):
    """External physical prior. Fit the largest initial delta to filtered commands under both queues."""
    import torch

    z = torch.stack(actions, 1).double()
    dx = torch.stack(xs, 1).diff(dim=1).double()
    i = torch.arange(len(z))
    axis = dx[:, 0].abs().argmax(1)
    orient = -dx[i, 0, axis].sign()
    flow = dx[i, :, axis] * orient[:, None]
    t = torch.arange(STEPS, dtype=torch.double)
    dt = t[:, None] - t[None, :]
    c = (-torch.arange(1, 9, dtype=torch.double) / 12).exp().mean()
    decay = c * ((-2 * (dt - 1) / 3).exp() - (-2 * dt / 3).exp())
    kernel = torch.where(dt == 0, 1 - c, torch.where(dt > 0, decay, 0.0))
    nuisance = torch.stack((torch.ones_like(t), (-2 * t / 3).exp(), t / STEPS), 1)
    fits, errors = [], []
    for command in (z, torch.cat((0 * z[:, :1], z[:, :-1]), 1)):
        design = torch.cat((kernel @ command, nuisance.expand(len(z), -1, -1)), 2)
        gram = design.mT @ design + RIDGE * torch.eye(7)
        beta = torch.linalg.solve(gram, design.mT @ flow.unsqueeze(-1))
        fits.append(beta[:, :4, 0])
        errors.append(((design @ beta).squeeze(-1) - flow).square().sum(1))
    lag = torch.stack(errors, 1).argmin(1)
    return torch.stack(fits, 1)[i, lag], axis, orient.float(), lag


def simulate(net, seed, mode, *, test):
    """CPU inference only. Swap prior memory before processing the unchanged terminal packet."""
    import torch

    from lab.continual.loop import pulse
    from lab.continual.loop.cold_lesson import ColdLesson

    if mode not in MODES:
        raise ValueError("Unknown command history")
    torch.random.default_generator.manual_seed(seed)
    env = ColdLesson(BATCH, STEPS + 1, 38, 4, "cpu")
    tape = pulse.signals(env.commands, "balanced")
    world = env.start()
    x = last_x = env.observe(world)
    r = last_r = 0 * env.elapsed
    h, u = net.start(x, env.u), env.u
    xs, actions = [x], []
    for t in range(STEPS + 1):
        noise, price = env.noise[t - t % 2], 0.25 * env.elapsed
        packet = x, x - last_x, r, r - last_r, u, noise, env.elapsed * (0.5 if t else 1), price
        before = h
        h, out = net(before, *packet)
        if t == STEPS:
            break
        last_x, last_r = x, r
        u = tape[t] if mode == "balanced" else net.motor(out)
        world, reward = env.step(world, u, t)
        x, r = env.observe(world, t + 1), env.feedback(reward, t + 1)
        xs.append(x)
        actions.append(u)

    states = {"normal": (h, out)}
    result = {}
    if test:
        states["donor"] = net(before.roll(1, 0), *packet)
        commands = [axis.expand_as(u) for axis in 0.7 * torch.eye(4)]
        forecasts = {}
        for key, (state, read) in states.items():
            result[key + "_command"] = net.motor(read)
            delta = []
            for a in commands:
                high, low = pulse.shared_queries(net, state, x, r, noise, price, a, -a, None)
                delta.append((high[0] - low[0]) / 5)
            forecasts[key] = torch.stack(delta, 1)

    # No model calls below here. Privileged rows and simulator forks are for scoring only.
    i = torch.arange(BATCH)
    axis = (env.order == 5).int().argmax(1)
    sign = env.sign[i, axis]
    raw, first, orient, lag = identify(xs, actions)
    result["labels"] = env.flip
    for key, (state, read) in states.items():
        mean = state.mean(1)
        result[key + "_attn"] = (state * read[..., 7:].softmax(1)).sum(1)
        result[key + "_mean"] = mean
        result[key + "_std"] = state.std(1, unbiased=False)
        result[key + "_first_external"] = (state[i, first] - mean) * orient[:, None, None]
        result[key + "_flow_known"] = (state[i, axis] - mean) * sign[:, None, None]
    if test:

        def fork(a):
            return pulse.consequence(env, world, a, STEPS, 1)[0]

        truth = torch.stack([fork(a) - fork(-a) for a in commands], 1)
        result.update(
            ids=raw,
            first_correct=first == axis,
            lag_guess=lag,
            lag=env.lag[:, 0] > 0,
            active=world[4][:, 0] == 0,
            normal_true_flow=truth[i, :, axis] * sign[:, None],
        )
        for key, estimate in forecasts.items():
            result[key + "_predicted_flow"] = estimate[i, :, axis] * sign[:, None]
            result[key + "_cos"] = torch.nn.functional.cosine_similarity(estimate, truth, dim=-1)
    return {k: v.numpy() for k, v in result.items()}


def fit(x, y):
    """One shared affine map. All statistics are computed on fitting lives."""
    a = x.reshape(-1, x.shape[-1]).astype(float)
    center, scale = a.mean(0), a.std(0).clip(1e-7)
    a = (a - center) / scale
    b = y.reshape(-1).astype(float)
    gram = a.T @ a / len(a) + RIDGE * np.eye(a.shape[1])
    beta = np.linalg.solve(gram, a.T @ (b - b.mean()) / len(a))
    return lambda v: ((v - center) / scale) @ beta + b.mean()


def encode(x):
    """Keep signs, ties and all within-body orderings in one byte per port."""
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite polarity score")
    magnitude = np.abs(x)
    rank = 1 + (magnitude[:, :, None] > magnitude[:, None, :]).sum(2)
    return (np.sign(x) * rank).astype(np.int8)


def decode(train, test):
    """The controller never sees these diagnostics. Shuffle whole fitting lives only."""
    row = {k: test[k] for k in ("labels", "lag", "active", "first_correct", "lag_guess", "normal_true_flow")}
    row["raw"] = encode(test["ids"])
    for kind, suffix in (("normal", ""), ("donor", "_donor")):
        row["command" + suffix] = encode(test[kind + "_command"])
        row["forecast" + suffix] = encode(test[kind + "_predicted_flow"])
        row["cos" + suffix] = test[kind + "_cos"].mean(1)
    y = train["labels"]
    permutation = np.random.default_rng(5011399).permutation(len(y))

    def features(data, cols, kind="normal"):
        return np.concatenate([data[kind + "_" + col] for col in cols], -1)

    for name, cols in HEADS.items():
        x, v = features(train, cols), features(test, cols)
        model = fit(x, y)
        row[name] = encode(model(v))
        row[name + "_donor"] = encode(model(features(test, cols, "donor")))
        row[name + "_label_perm"] = encode(fit(x, y[permutation])(v))
    return row


def protocol(start, cases):
    if type(start) is not int or not 0 <= start <= 2**32 - 2 * HALF:
        raise ValueError("Invalid launch seed range")
    return {
        "cases": list(cases),
        "sha256": [HASHES[n] for n in cases],
        "modes": list(MODES),
        "steps": STEPS,
        "batch": BATCH,
        "fit": list(range(start, start + HALF)),
        "test": list(range(start + HALF, start + 2 * HALF)),
        "ridge": RIDGE,
        "permutation": 5011399,
    }


def collect(config, cold):
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for name in config["cases"]:
            net = checkpoint(name, cold)
            for mode in MODES:
                print("Measuring", name, mode, file=sys.stderr, flush=True)

                def batch(split, net=net, mode=mode):
                    parts = [simulate(net, s, mode, test=split == "test") for s in config[split]]
                    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}

                yield decode(batch("fit"), batch("test"))


def pack(config, rows):
    rows = list(rows)
    return {"protocol": json.dumps(config), **{k: np.stack([r[k] for r in rows]) for k in rows[0]}}


def validate(data):
    """Offline checks use NumPy alone. Conditions are paired on every test wiring and queue."""
    cfg = json.loads(str(data["protocol"]))
    names = tuple(cfg["cases"])
    if names not in (PUBLIC, tuple(HASHES)) or cfg != protocol(cfg["fit"][0], names):
        raise ValueError("Unexpected checkpoint, split or protocol")
    columns = ("lag", "active", "first_correct", "lag_guess", "cos", "cos_donor")
    if set(data) != {"protocol", "labels", "normal_true_flow", *columns, *SCORES}:
        raise ValueError("Unexpected polarity fields")
    for k in set(data) - {"protocol"}:
        a = data[k]
        expected = (len(names) * len(MODES), BATCH * HALF) + (() if k in columns else (4,))
        if a.shape != expected or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k}")
        if k in SCORES and (a.dtype != np.int8 or a.min() < -4 or a.max() > 4):
            raise ValueError("Invalid rank")
        if k in ("lag", "active", "first_correct") and a.dtype != np.bool_:
            raise ValueError("Expected a boolean indicator")
        if k == "lag_guess" and not np.isin(a, (0, 1)).all():
            raise ValueError("Invalid indicator")
    y, lag, truth = data["labels"], data["lag"], data["normal_true_flow"]
    if not np.isin(y, (-1, 1)).all() or not (y == y[0]).all() or not (lag == lag[0]).all():
        raise ValueError("Unpaired launches")
    if not np.all(truth[lag] == 0) or not np.allclose(truth[::2], truth[0]):
        raise ValueError("Unexpected queued effect or unmatched balanced fork")
    if not np.array_equal(data["raw"][::2], np.broadcast_to(data["raw"][0], data["raw"][::2].shape)):
        raise ValueError("Unmatched balanced histories")
    if (np.abs(data["cos"]) > 1.00001).any() or (np.abs(data["cos_donor"]) > 1.00001).any():
        raise ValueError("Invalid cosine")
    return cfg


def accuracy(v, y):
    return (0.5 + 0.5 * np.sign(v * y)).mean(1)


def paired(v, y):
    """One vote per mixed-sign life. Ties count half."""
    pick = y[:, :, None] > y[:, None, :]
    count = pick.sum((1, 2))
    credit = 0.5 + 0.5 * np.sign(v[:, :, None] - v[:, None, :])
    return (credit * pick).sum((1, 2))[count > 0] / count[count > 0]


def summary(data):
    cfg = validate(data)
    for i, name in enumerate(cfg["cases"]):
        for j, mode in enumerate(MODES):
            d = {k: a[2 * i + j] for k, a in data.items() if k != "protocol"}
            y, truth = d["labels"], d["normal_true_flow"]
            use = ~d["lag"] & d["active"] & (np.abs(truth) > 1e-8).all(1)
            if not (truth[use] * y[use] > 0).all():
                raise ValueError("Fork contradicts motor polarity")
            metrics = {
                "majority": 0.5 + 0.5 * np.abs(y.mean(1)),
                "first": d["first_correct"],
                "queue": d["lag_guess"] == d["lag"],
                "cos": d["cos"][use],
                "cos_gain": (d["cos"] - d["cos_donor"])[use],
            }
            for key in ("raw", "command", "forecast", *HEADS):
                select = use if key == "forecast" else slice(None)
                v, target = d[key][select], y[select]
                score = accuracy(v, target)
                metrics[key] = score
                metrics[key + "_pair"] = paired(v, target)
                rotated = accuracy(np.roll(v, 1, axis=1), target)
                metrics[key + "_rotated"] = rotated
                metrics[key + "_rotation_gap"] = score - rotated
                if key != "raw":
                    donor = d[key + "_donor"][select]
                    metrics[key + "_donor"] = accuracy(donor, target)
                    metrics[key + "_gain"] = score - metrics[key + "_donor"]
                    metrics[key + "_pair_gain"] = metrics[key + "_pair"] - paired(donor, target)
                if key in HEADS:
                    metrics[key + "_label_perm"] = accuracy(d[key + "_label_perm"], target)
            for key, values in metrics.items():
                if len(values) < 2:
                    raise ValueError("Insufficient evaluable lives")
                yield name, mode, key, len(values), values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULT)
    parser.add_argument("--run", action="store_true", help="generate a new archive, otherwise validate and report")
    parser.add_argument("--public", action="store_true", help="run only the committed physics and online weights")
    parser.add_argument("--cold", type=Path, default=COLD)
    parser.add_argument("--seed", type=int, default=START)
    args = parser.parse_args()
    if args.run:
        if args.out.exists():
            parser.error("Choose a new --out path to keep the archived results intact")
        cfg = protocol(args.seed, PUBLIC if args.public else tuple(HASHES))
        data = pack(cfg, collect(cfg, args.cold))
        list(summary(data))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(args.out, allow_pickle=False) as archive:
        rows = list(summary(dict(archive)))
    print("checkpoint,history,measure,lives,mean,half_width")
    for name, mode, key, n, mean, half in rows:
        print(f"{name},{mode},{key},{n},{mean:.5f},{half:.5f}")


if __name__ == "__main__":
    main()
