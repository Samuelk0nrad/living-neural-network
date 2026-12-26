"""Measure useful reversal history and wrong-wire controls on the public history-switch panel."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from lab.continual.loop import history_switch as hs

OUT = hs.OUT.with_name("wire-specificity.npz")
MARKS = (6, 12)
S, A, B, F = range(4)  # steady, first wire reversed, different wire reversed, frozen at switch
# Each tuple gives the packet, recipient, donor and future. Reuse every available P170 cell.
ARMS = tuple((k, S, d, f) for k in MARKS for d, f in ((B, A), (A, B), (B, B), (S, B))) + tuple(
    (12, r, F, f) for r in (S, A) for f in (S, A)
)


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid wire specificity {label}")


def _header(base):
    # Bind to every validated P170 array, independent of ZIP order or compression.
    digest = hashlib.sha256()
    for key in sorted(base):
        digest.update(base[key].tobytes())
    return np.array(
        json.dumps(
            {
                "study": "wire-specificity-v1",
                "history_sha256": digest.hexdigest(),
                "history": json.loads(str(base["panel"])),
                "modes": ["steady", "first wire", "second wire", "pre-event donor"],
                "arms": ARMS,
                "arm_fields": ["mark", "recipient", "donor", "future"],
                "axes": ["launch", "model", "arm", "tick_or_motor"],
                "eligibility": "Require both models contact-free through the mark on S,A and also B for wire controls.",
            },
            sort_keys=True,
        )
    )


def _batch(net, index, base):
    """Repeat the short prefixes to recover full physical states. Only roll out new cells."""
    import torch

    from lab.continual.loop import pulse

    seed, n, at = hs.SEEDS[index], hs.BATCH, hs.AT
    rows = slice(index * n, (index + 1) * n)
    src = hs.cold_scan._make(seed, n, hs.STEPS, 12, "cpu")
    env = pulse.replicate(src, net.groups)
    lag = env.lag[:, 0] > 0
    _require(np.array_equal(src.flip.numpy(), base["flip"][rows]), "motor polarity")
    _require(np.array_equal(lag[:n].numpy(), base["lag"][rows]), "queue flag")
    wires = torch.from_numpy(hs.change._ports(seed, n)).repeat(net.groups, 1)
    signs = [torch.ones_like(env.u)] + [torch.ones_like(env.u).scatter_(1, w[:, None], -1.0) for w in wires.T]
    half, fee = torch.full_like(env.elapsed, 0.5), torch.full_like(env.elapsed, 0.25)
    ticks = []
    physical = env._tick

    def record(state, *args):
        after, value = physical(state, *args)
        p, v, q, _, rest, goal, _ = after
        d = p - goal
        stable = (
            (d.norm(dim=1) < 0.4)
            & (d[:, 2].abs() <= 0.2)
            & (v.norm(dim=1) <= 0.5)
            & (1 - 2 * q[:, 1:3].square().sum(1) >= math.cos(math.radians(15)))
        )
        code = torch.where(state[4][:, 0] > 0, 3, stable.byte())
        ticks.append(torch.where(rest[:, 0] > 0, 2, code))
        return after, value

    def packed(x):
        return x.unflatten(0, (net.groups, n)).transpose(0, 1).numpy()

    def roll(ctx, start, count, future, save=None):
        world, h, x, lx, r, lr, u = ctx
        ticks.clear()
        for t in range(start, start + count):
            h, out = net(h, x, x - lx, r, r - lr, u, env.noise[t - t % 2], half if t else env.elapsed, fee)
            u = net.motor(out)
            sent = u * signs[future]
            if t == start:
                first = packed(u), packed(sent)
            world, score = env.step(world, sent, t)
            lx, lr = x, r
            x, r = env.observe(world, t + 1), env.feedback(score, t + 1)
            _require(torch.isfinite(u).all() and torch.isfinite(x).all() and torch.isfinite(r).all(), "flight")
            if save is not None and t + 1 - at in (1, 2, *MARKS):
                _require(torch.equal(world[7], sent), "pending signal")
                save[t + 1 - at] = (world, h, x, lx, r, lr, u)
        return (world, h, x, lx, r, lr, u), packed(torch.stack(ticks, -1)), first

    env._tick = record
    try:
        w = env.start()
        x = env.observe(w)
        r = torch.zeros_like(env.elapsed)
        fork, prefix, _ = roll((w, net.start(x, env.u), x, x, r, r, env.u), 0, at, S)
        saves = [{}, {}, {}]
        suffix = [roll(fork, at, max(MARKS), f, saves[f])[1] for f in (S, A, B)]
        for f in (S, A):
            y = np.concatenate((prefix, suffix[f]), axis=-1)
            _require(np.array_equal(y, base["natural"][rows, :, f, : y.shape[-1]]), "natural history")
            for k in MARKS:
                ref = base["anchors"][index, hs.MARKS.index(k), f]
                _require(np.array_equal(hs._signatures(saves[f][k]), ref), "history boundary")
        for f in (A, B):
            a, b = saves[S][1], saves[f][1]
            _require(torch.equal(a[-1], b[-1]), "initial command")
            for i, j in zip((*a[0][:7], *a[1:]), (*b[0][:7], *b[1:]), strict=True):
                _require(torch.equal(i[lag], j[lag]), "initial queue")
            _require(torch.equal(saves[S][2][1][lag], saves[f][2][1][lag]), "early donor")

        sources, branch, issued, sent = [], [], [], []
        for k, recipient, donor, future in ARMS:
            ctx = saves[recipient][k]
            h = fork[1] if donor == F else saves[donor][k][1]
            combo = (ctx[0], h, *ctx[2:])
            sources.append(hs._signatures(combo))
            _, trace, commands = roll(combo, at + k, hs.WINDOW, future)
            branch.append(trace)
            issued.append(commands[0])
            sent.append(commands[1])
    finally:
        del env._tick
    return {
        "port_b": wires[:n, 1].numpy().astype(np.int8),
        "natural_b": suffix[B],
        "donor_b": np.stack([hs._signatures(saves[B][k])[1] for k in MARKS])[None],
        "frozen": hs._signatures(fork)[None, 1],
        "sources": np.stack(sources)[None],
        "branch": np.stack(branch, 2),
        "issued": np.stack(issued, 2),
        "sent": np.stack(sent, 2),
    }


def measure(base, directory=hs.ROOT / "students"):
    import torch

    from lab.continual.loop.pulse import Packed

    meta = hs.validate(base)
    _require(meta["torch"] == str(torch.__version__), "history torch version")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        net = Packed([hs.cold_scan._loop(p) for p in hs._paths(directory)]).eval()
        rows = [_batch(net, i, base) for i in range(len(hs.SEEDS))]
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    data["panel"] = _header(base)
    validate(data, base)
    return data


def validate(data, base):
    hs.validate(base)
    batches = len(hs.SEEDS)
    n = batches * hs.BATCH
    shape = n, 2, len(ARMS)
    specs = {
        "port_b": ((n,), np.int8),
        "natural_b": ((n, 2, 2 * max(MARKS)), np.uint8),
        "donor_b": ((batches, len(MARKS), 32), np.uint8),
        "frozen": ((batches, 32), np.uint8),
        "sources": ((batches, len(ARMS), 2, 32), np.uint8),
        "branch": ((*shape, 2 * hs.WINDOW), np.uint8),
        "issued": ((*shape, 4), np.float32),
        "sent": ((*shape, 4), np.float32),
    }
    _require(set(data) == {*specs, "panel"}, "inventory")
    for key, (dims, dtype) in specs.items():
        _require(data[key].shape == dims and data[key].dtype == dtype, f"{key} axes or type")
    _require(np.array_equal(data["panel"], _header(base)), "protocol or history")
    ports = np.concatenate([hs.change._ports(s, hs.BATCH) for s in hs.SEEDS])
    _require(np.array_equal(np.column_stack((base["port"], data["port_b"])), ports), "wiring")
    natural, other, branch = base["natural"], data["natural_b"], data["branch"]
    lag, start = base["lag"], 2 * hs.AT
    _require((other <= 3).all() and (branch <= 3).all(), "tick code")
    _require(np.array_equal(other[lag, :, :2], natural[lag, :, S, start : start + 2]), "initial queue")
    hs._downtime(np.concatenate((natural[:, :, S, :start], other), -1))
    issued, sent = data["issued"], data["sent"]
    _require(np.isfinite(issued).all() and (abs(issued) <= 1).all(), "command")
    _require(data["donor_b"].any(-1).all() and data["frozen"].any(-1).all(), "donor identity")
    for j, k in enumerate(MARKS):
        anchors = base["anchors"][:, hs.MARKS.index(k), :, 1]
        donors = np.concatenate((anchors, data["donor_b"][:, j, None], data["frozen"][:, None]), axis=1)
        _require(all(len({h.tobytes() for h in row}) == 4 for row in donors), "duplicate donor")
    for i, (k, r, d, f) in enumerate(ARMS):
        j = hs.MARKS.index(k)
        anchors = base["anchors"][:, j]
        src = data["sources"][:, i]
        _require(np.array_equal(src[:, 0], anchors[:, r, 0]), "recipient boundary")
        if d in (S, A):
            donor = anchors[:, d, 1]
            ref_cmd = base["issued"][:, :, j, r, d, A]
            ref_trace = base["branch"][:, :, j, r, d, A]
        else:
            donor = data["frozen"] if d == F else data["donor_b"][:, MARKS.index(k)]
            ref = ARMS.index((k, r, d, A))
            ref_cmd, ref_trace = issued[:, :, ref], branch[:, :, ref]
        _require(np.array_equal(src[:, 1], donor), "donor boundary")
        _require(np.array_equal(issued[:, :, i], ref_cmd), "future leaked into command")
        _require(np.array_equal(branch[lag, :, i, :2], ref_trace[lag, :, :2]), "future queue")
        sign = np.ones((n, 4), np.int8)
        if f != S:
            sign[np.arange(n), ports[:, f - 1]] = -1
        _require(np.array_equal(sent[:, :, i], issued[:, :, i] * sign[:, None]), "intervention")
        hs._downtime(np.concatenate((natural[:, :, r, : start + 2 * k], branch[:, :, i]), -1))


def _stable_ms(y):
    """Count only stable ticks before contact, including runs shorter than a full hold."""
    return ((y == 1) & ~np.maximum.accumulate(y == 2, axis=-1)).sum(-1) * hs.change.PROTOCOL["tick_ms"]


def _contrasts(data, base, k):
    j = hs.MARKS.index(k)
    cells = _stable_ms(base["branch"][:, :, j])
    extra = _stable_ms(data["branch"])

    def score(r, d, f):
        if d in (S, A) and f in (S, A):
            return cells[:, :, r, d, f]
        return extra[:, :, ARMS.index((k, r, d, f))]

    def match(d):
        # The four signed contributions include losses caused on unchanged flights.
        return sum(score(r, d, A) - score(r, S, A) + score(r, S, S) - score(r, d, S) for r in (S, A)) / 4

    alive = (base["branch"][:, :, j, A, :, A] != 2).all(-1).astype(int)
    direct = {
        "changed_gain_ms": score(A, A, A) - score(A, S, A),
        "survival_gain_pp": (alive[..., A] - alive[..., S]) * 100,
        "match_ms": match(A),
        "steady_loss_contribution_ms": (score(S, S, S) - score(S, A, S)) / 4,
    }
    if k == 12:
        direct["frozen_match_ms"] = match(F)
        direct["frozen_changed_gain_ms"] = score(A, F, A) - score(A, S, A)
    matching = score(S, A, A) + score(S, B, B)
    wires = {
        "vs_wrong_ms": (matching - score(S, B, A) - score(S, A, B)) / 2,
        "vs_steady_ms": (matching - score(S, S, A) - score(S, S, B)) / 2,
    }
    # Decompose the first command before either future sign has any effect.
    u = base["issued"][:, :, j, :, :, S].astype(float)

    def shift(a, b):
        delta = (a - b) * base["flip"][:, None, :]
        target = np.take_along_axis(delta, base["port"][:, None, None], axis=2)[..., 0]
        return target - (delta.sum(-1) - target) / 3

    commands = {
        "packet_only": shift(u[:, :, A, S], u[:, :, S, S]),
        "history_given_packet": shift(u[:, :, A, A], u[:, :, A, S]),
        "natural": shift(u[:, :, A, A], u[:, :, S, S]),
    }
    return direct, wires, commands


def _paired(values, eligible, group, *, commands=False):
    """Conditional paired estimates plus the gain per launch if failed starts get zero credit."""
    keep = eligible & group
    n, total = int(keep.sum()), int(group.sum())
    draws = np.random.default_rng(hs.BOOT_SEED).integers(max(n, 1), size=(hs.RESAMPLES, n))
    result = {"eligible": n}
    for metric, x in values.items():
        stats = {}
        for label, y in zip((*hs.MODELS, "paired_gap"), (x[:, 0], x[:, 1], x[:, 0] - x[:, 1]), strict=True):
            z = y[keep]
            stats[label] = hs._estimate(z, draws)
            if not commands and n:
                stats[label].update(
                    per_launch=float(z.sum() / total),
                    wins=int((z > 0).sum()),
                    ties=int((z == 0).sum()),
                    losses=int((z < 0).sum()),
                )
        result[metric] = stats
    return result


def summary(data, base):
    validate(data, base)
    natural, lag = base["natural"], base["lag"]
    survived = {k: (natural[..., : 2 * (hs.AT + k)] != 2).all((1, 2, 3)) for k in (0, *hs.MARKS)}
    groups = {"all": np.ones_like(lag), "0ms": ~lag, "40ms": lag}
    report = {
        "launches": len(lag),
        "models": hs.MODELS,
        "survival": {
            name: {
                "launches": int(group.sum()),
                "paired_by_ms": {
                    k * hs.change.PROTOCOL["decision_ms"]: int((group & v).sum()) for k, v in survived.items()
                },
            }
            for name, group in groups.items()
        },
        "marks": [],
    }
    for k in MARKS:
        j = hs.MARKS.index(k)
        both = survived[k]
        three = both & (data["natural_b"][..., : 2 * k] != 2).all((1, 2))
        direct, wires, commands = _contrasts(data, base, k)
        row = {"ms": k * hs.change.PROTOCOL["decision_ms"], "by_delay": {}}
        for label, group in groups.items():
            effects = _paired(direct, both, group)
            keep = both & group
            effects["checks"] = {}
            for i, name in enumerate(hs.MODELS):
                positive = direct["match_ms"][keep, i] > 0
                helpful = direct["changed_gain_ms"][keep, i] > 0
                actual = base["branch"][keep, i, j, A, :, A]
                effects["checks"][name] = {
                    "positive_match": int(positive.sum()),
                    "positive_match_without_gain": int((positive & ~helpful).sum()),
                    "survive_changed_donor": int((actual[:, A] != 2).all(-1).sum()),
                    "survive_steady_donor": int((actual[:, S] != 2).all(-1).sum()),
                }
            row["by_delay"][label] = {
                "changed_recipient": effects,
                "steady_recipient": _paired(wires, three, group),
                "first_command": _paired(commands, both, group, commands=True),
            }
        report["marks"].append(row)
    return report


def read(path, base):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data, base)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=hs.OUT, help="P170 history-switch archive")
    parser.add_argument("--out", type=Path, default=OUT, help="supplement to read, measure or replay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true", help="measure the additional branches on CPU")
    mode.add_argument("--replay", action="store_true", help="repeat and check all additional branches")
    args = parser.parse_args()
    if args.measure and args.out.exists():
        parser.error("Choose a fresh archive for measurement")
    base = hs.read(args.history)
    if args.measure or args.replay:
        import torch

        torch.set_num_threads(1)
        if args.replay:
            hs._compare(read(args.out, base), measure(base))
        else:
            data = measure(base)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("xb") as stream:
                np.savez_compressed(stream, **data)
    print(json.dumps(summary(read(args.out, base), base), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
