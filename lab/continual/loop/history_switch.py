"""Cross recurrent history and future motor wiring on paired public generated flights."""

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from lab.continual.loop import change_flight as change
from lab.continual.loop import cold_scan
from lab.continual.loop.scale import FOLDER

ROOT = FOLDER / "local-study"
OUT = ROOT / "changes" / "history-switch.npz"
MODELS = ("event-reverse-a-plain", "event-steady-a-plain")
WEIGHTS = (
    "0fbd9a682e711ae7138d73b72ed81b35bbc76787fd520b4b239d892fd4ae461d",
    "af7fb0b53e2b9d63bc030d467688f826b0570c9a4b1219762bfb1273541613d6",
)
# Seed-major order of the changed port, queue flag and four original motor signs.
WIRING = "adb6229c686fb727d8bd80cc62b7dd85c6fb9aec239abc2bcde52986e0f6036d"
SEEDS = tuple(range(6017000, 6017007))
BATCH, STEPS, AT, WINDOW = 16, 200, 75, 25
MARKS = (2, 6, 12, 25)
MODES = ("steady", "single")
RESAMPLES, BOOT_SEED = 4000, 6017099


def _header(version):
    return np.array(
        json.dumps(
            dict(
                change.PROTOCOL,
                study="history-switch-v1",
                torch=version,
                device="cpu",
                pack=2,
                models=MODELS,
                weights=WEIGHTS,
                seeds=SEEDS,
                batch=BATCH,
                channels=[12],
                seconds=STEPS // 25,
                at=AT,
                marks=MARKS,
                window_packets=WINDOW,
                modes=MODES,
                wiring_sha256=WIRING,
                axes=["launch", "model", "mark", "recipient", "donor", "future", "tick_or_motor"],
                intervention="Replace only h before the recipient packet. Negate new commands only.",
                eligibility="No contact in either twin of either model before this packet.",
                resamples=RESAMPLES,
                bootstrap_seed=BOOT_SEED,
            ),
            sort_keys=True,
        )
    )


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid history switch {label}")


def _paths(directory):
    paths = [directory / f"{name}.npz" for name in MODELS]
    for path, digest in zip(paths, WEIGHTS, strict=True):
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"checkpoint {path.name}")
    return paths


def _signatures(ctx):
    """Fingerprint a whole packed batch at the branch boundary, before any advance."""
    world, h, *packet = ctx

    def digest(tensors):
        result = hashlib.sha256()
        for x in tensors:
            result.update(x.contiguous().numpy())
        return np.frombuffer(result.digest(), np.uint8)

    return np.stack((digest((*world, *packet)), digest((h,))))


def _batch(net, seed):
    import torch

    from lab.continual.loop import pulse

    src = cold_scan._make(seed, BATCH, STEPS, 12, "cpu")
    env = pulse.replicate(src, net.groups)
    ports = change._ports(seed, BATCH)[:, 0].astype(np.int8)
    wire = torch.from_numpy(ports).long()[:, None].repeat(net.groups, 1)
    signs = [torch.ones_like(env.u), torch.ones_like(env.u).scatter_(1, wire, -1.0)]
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
        return x.unflatten(0, (net.groups, BATCH)).transpose(0, 1).numpy()

    def roll(ctx, start, stop, future, save=None):
        world, h, x, lx, r, lr, u = ctx
        ticks.clear()
        for t in range(start, stop):
            if save is not None and t - AT in MARKS:
                save[t - AT] = (world, h, x, lx, r, lr, u)
            h, out = net(h, x, x - lx, r, r - lr, u, env.noise[t - t % 2], half if t else env.elapsed, fee)
            u = net.motor(out)
            sent = u * signs[future]
            if t == start:
                first = packed(u), packed(sent)
            world, score = env.step(world, sent, t)
            lx, lr = x, r
            x, r = env.observe(world, t + 1), env.feedback(score, t + 1)
            _require(torch.isfinite(u).all() and torch.isfinite(x).all() and torch.isfinite(r).all(), "flight")
        return (world, h, x, lx, r, lr, u), packed(torch.stack(ticks, -1)), first

    arms = (len(MARKS), 2, 2, 2)
    shape = (BATCH, net.groups, *arms)
    branch = np.empty((*shape, 2 * WINDOW), np.uint8)
    issued = np.empty((*shape, 4), np.float32)
    sent = np.empty_like(issued)
    anchors = np.empty((len(MARKS), 2, 2, 32), np.uint8)
    sources = np.empty((*arms, 2, 32), np.uint8)
    env._tick = record
    try:
        w = env.start()
        x = env.observe(w)
        r = torch.zeros_like(env.elapsed)
        fork, prefix, _ = roll((w, net.start(x, env.u), x, x, r, r, env.u), 0, AT, 0)
        saves = [{}, {}]
        suffix = [roll(fork, AT, STEPS, mode, saves[mode])[1] for mode in range(2)]
        natural = np.stack([np.concatenate((prefix, y), -1) for y in suffix], 2)
        lag = env.lag[:, 0] > 0
        _require(torch.equal(saves[0][2][1][lag], saves[1][2][1][lag]), "premature donor divergence")
        for j, k in enumerate(MARKS):
            twins = [s[k] for s in saves]
            for i, ctx in enumerate(twins):
                _require(torch.equal(ctx[0][7], ctx[-1] * signs[i]), "pending signal")
                anchors[j, i] = _signatures(ctx)
            for recipient, donor, future in product(range(2), repeat=3):
                ctx = twins[recipient]
                combo = (ctx[0], twins[donor][1], *ctx[2:])
                key = (j, recipient, donor, future)
                sources[key] = _signatures(combo)
                _, trace, commands = roll(combo, AT + k, AT + k + WINDOW, future)
                idx = (slice(None), slice(None), *key)
                branch[idx] = trace
                issued[idx], sent[idx] = commands
    finally:
        del env._tick
    return {
        "port": ports,
        "lag": lag[:BATCH].numpy(),
        "flip": src.flip.numpy().astype(np.int8),
        "natural": natural,
        "branch": branch,
        "issued": issued,
        "sent": sent,
        "anchors": anchors[None],
        "sources": sources[None],
    }


def measure(directory=ROOT / "students"):
    import torch

    from lab.continual.loop.pulse import Packed

    paths = _paths(directory)
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        net = Packed([cold_scan._loop(p) for p in paths]).eval()
        rows = [_batch(net, seed) for seed in SEEDS]
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    data["panel"] = _header(str(torch.__version__))
    validate(data)
    return data


def _downtime(y):
    down = y == 2
    previous = np.zeros_like(down)
    previous[..., 1:] = down[..., :-1]
    hits = down & ~previous
    release = y == 3
    _require(
        np.array_equal(release, previous & ~down)
        and not release[..., :50].any()
        and np.array_equal(release[..., 50:], hits[..., :-50]),
        "downtime or relaunch",
    )


def validate(data):
    n = len(SEEDS) * BATCH
    shape = (n, 2, len(MARKS), 2, 2, 2)
    specs = {
        "port": ((n,), np.int8),
        "lag": ((n,), bool),
        "flip": ((n, 4), np.int8),
        "natural": ((n, 2, 2, 2 * STEPS), np.uint8),
        "branch": ((*shape, 2 * WINDOW), np.uint8),
        "issued": ((*shape, 4), np.float32),
        "sent": ((*shape, 4), np.float32),
        "anchors": ((len(SEEDS), len(MARKS), 2, 2, 32), np.uint8),
        "sources": ((len(SEEDS), *shape[2:], 2, 32), np.uint8),
    }
    _require(set(data) == {*specs, "panel"}, "inventory")
    for key, (dims, dtype) in specs.items():
        _require(data[key].shape == dims and data[key].dtype == dtype, f"{key} axes or type")
    panel = data["panel"]
    _require(panel.shape == () and panel.dtype.kind == "U", "metadata type")
    meta = json.loads(str(panel))
    version = meta.get("torch") if isinstance(meta, dict) else None
    _require(isinstance(version, str) and version.strip() and np.array_equal(panel, _header(version)), "protocol")
    wiring = b"".join(data[key].tobytes() for key in ("port", "lag", "flip"))
    _require(hashlib.sha256(wiring).hexdigest() == WIRING, "wiring or launch order")
    anchors, sources = data["anchors"], data["sources"]
    _require(anchors.any(-1).all() and (anchors[:, :, 0] != anchors[:, :, 1]).any(), "twin identity")
    _require(np.all(sources[..., 0, :] == anchors[:, :, :, None, None, 0, :]), "recipient boundary")
    _require(np.all(sources[..., 1, :] == anchors[:, :, None, :, None, 1, :]), "donor boundary")

    issued, sent = data["issued"], data["sent"]
    _require(np.isfinite(issued).all() and (abs(issued) <= 1).all(), "command")
    _require(np.array_equal(issued[..., 0, :], issued[..., 1, :]), "future sign leaked into first command")
    sign = np.where(np.arange(4) == data["port"][:, None], -1, 1)
    _require(
        np.array_equal(sent[..., 0, :], issued[..., 0, :])
        and np.array_equal(sent[..., 1, :], issued[..., 1, :] * sign[:, None, None, None, None, :]),
        "intervention",
    )
    y, z, lag = data["natural"], data["branch"], data["lag"]
    _require((y <= 3).all() and (z <= 3).all(), "tick code")
    _require(np.array_equal(y[:, :, 0, : 2 * AT], y[:, :, 1, : 2 * AT]), "natural prefix")
    _require(np.array_equal(y[lag, :, 0, 2 * AT : 2 * AT + 2], y[lag, :, 1, 2 * AT : 2 * AT + 2]), "initial queue")
    _require(np.array_equal(z[lag, ..., 0, :2], z[lag, ..., 1, :2]), "future queue")
    for a in (issued, z):
        _require(np.array_equal(a[lag, :, 0, :, 0], a[lag, :, 0, :, 1]), "early delayed donor")
    _downtime(y)
    for j, k in enumerate(MARKS):
        t = 2 * (AT + k)
        for i in range(2):
            _require(np.array_equal(z[:, :, j, i, i, i], y[:, :, i, t : t + 2 * WINDOW]), "natural replay")
        post = z[:, :, j]
        pre = np.broadcast_to(y[:, :, :, None, None, :t], (*post.shape[:-1], t))
        _downtime(np.concatenate((pre, post), -1))
    return meta


def _estimate(a, draw):
    """Pointwise paired launch bootstrap. No inference across training seeds."""
    if not len(a):
        return None
    low, high = np.percentile(a[draw].mean(1), (2.5, 97.5))
    return {"mean": float(a.mean()), "low": float(low), "high": float(high)}


def summary(data):
    meta = validate(data)
    natural, branch = data["natural"], data["branch"]
    clear = (natural[:, :, 0, : 2 * AT] != 2).all(-1)
    result = {"launches": len(clear), "both_clear": int(clear.all(1).sum()), "natural": {}, "marks": []}
    for i, name in enumerate(MODELS):
        result["natural"][name] = {
            label: change._row(natural[clear[:, i], i, f], None, 2 * AT)[0] for f, label in enumerate(MODES)
        }
    for j, k in enumerate(MARKS):
        valid = (natural[..., : 2 * (AT + k)] != 2).all((1, 2, 3))
        n = int(valid.sum())
        row = {
            "packet": k,
            "ms": k * meta["decision_ms"],
            "paired": n,
            "delayed": int(data["lag"][valid].sum()),
            "models": {},
        }
        draws = np.random.default_rng(BOOT_SEED).integers(max(n, 1), size=(RESAMPLES, n))
        z = branch[valid, :, j]
        scores = ((z == 1) & ~np.maximum.accumulate(z == 2, axis=-1)).sum(-1) / change.HZ
        commands = data["issued"][valid, :, j, :, :, 0]
        paired = []
        for i, name in enumerate(MODELS):
            # Recipient x donor history x subsequent wiring. Keep each launch intact.
            delta = scores[:, i, :, 1] - scores[:, i, :, 0]
            match = (delta[..., 1] - delta[..., 0]) / 2
            paired.append(match.mean(1))
            model = {"match_s": _estimate(paired[-1], draws), "recipients": {}}
            for r, label in enumerate(MODES):
                shift = (commands[:, i, r, 1] - commands[:, i, r, 0]) * data["flip"][valid]
                index = np.arange(n), data["port"][valid]
                target = shift[index]
                shift[index] = 0
                model["recipients"][label] = {
                    "steady_effect_s": _estimate(delta[:, r, 0], draws),
                    "single_effect_s": _estimate(delta[:, r, 1], draws),
                    "target_shift": float(target.mean()) if n else None,
                    "other_shift": float((shift.sum(1) / 3).mean()) if n else None,
                    "target_largest": int((target > abs(shift).max(1)).sum()),
                }
            row["models"][name] = model
        row["paired_gap_s"] = _estimate(paired[0] - paired[1], draws)
        result["marks"].append(row)
    return result


def read(path=OUT):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data)
    return data


def _compare(original, fresh):
    for key in original:
        _require(np.array_equal(original[key], fresh[key]), f"replay mismatch in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="archive to read, measure or replay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true", help="write a new CPU measurement")
    mode.add_argument("--replay", action="store_true", help="repeat and check all raw records")
    args = parser.parse_args()
    if args.measure and args.out.exists():
        parser.error("Choose a fresh archive for measurement")
    if args.measure or args.replay:
        import torch

        torch.set_num_threads(1)
        if args.replay:
            _compare(read(args.out), measure())
        else:
            data = measure()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("xb") as stream:
                np.savez_compressed(stream, **data)
    print(json.dumps(summary(read(args.out)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
