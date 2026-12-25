"""Local interaction of motor and forecast losses at fixed portable checkpoints."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import archive, cohort, policy

ROOT = cohort.FOLDER / "development"
FILE = ROOT / "interference.npz"
DIGEST = "8ac29b04d2c084dcb8abeb767b08336d6c9b10c8b5251f4ff8c8948f7576f1cb"
FILES = (ROOT / "pilot-w/step-3072.npz", *(cohort.MODELS / f"post-physics-{k}.npz" for k in range(1240, 1244)))
SCHEDULE = replace(cohort.recipe("stream", 1200), clock="later_effect", availability=1.0, cost=0.0, batch=48)
LAYOUTS = tuple(dict.fromkeys(SCHEDULE.shapes()))
SEEDS = np.arange(740100, 740100 + 2 * len(LAYOUTS)).reshape(-1, 2)
DIRECTIONS = ("raw", "bounded", "motion", "gap", "forecast", "joint")
FIELDS = ("reward", "motion", "gap", "forecast")
RADII = (0.001, 1.0e-7)
SIGNS = (-1, 1)


def metadata():
    return {
        "files": [str(p.relative_to(cohort.FOLDER)) for p in FILES],
        "sources": [archive.digest(p) for p in FILES],
        "layouts": LAYOUTS,
        "worlds": ("matched", "fresh"),
        "seeds": SEEDS,
        "batch": SCHEDULE.batch,
        "steps": SCHEDULE.steps,
        "bound": SCHEDULE.bound,
        "weight": SCHEDULE.auxiliary,
        "directions": DIRECTIONS,
        "fields": FIELDS,
        "radii": RADII,
        "signs": SIGNS,
    }


def network(path):
    import torch

    from .cell import Loop

    weights, _ = policy.load(path)
    net = Loop(weights.width, attention=weights.attention, change=weights.change)
    with torch.no_grad():
        for p, a in zip(net.parameters(), weights.arrays, strict=True):
            p.copy_(torch.tensor(a))
    return net


def draw(cfg, layout, seed):
    """Match the draw order of the full-rate effect schedule, including unused clock draws."""
    import torch

    from .practice import Practice

    torch.random.default_generator.manual_seed(int(seed))
    env = Practice(cfg.batch, cfg.steps, *layout, "cpu", variety=cfg.variety, fast=cfg.fast)
    price = torch.rand_like(env.elapsed)
    torch.rand(cfg.steps // 2, cfg.batch, 2)
    alternatives = 2 * torch.rand(cfg.steps // 8, 5, *env.u.shape) - 1
    return env, price, alternatives


def rollout(net, env, price, alternatives=None, *, nodes=None, capture=None):
    """Full-rate motor trajectory. Save detached local BO queries only at the reference weights."""
    import torch

    from .effect_learning import continuations, targets

    world, u = env.start(), env.u
    previous = env.observe(world)
    h = net.start(previous, u)
    r = last = torch.zeros_like(price)
    scores, windows = [], []
    for i in range(len(env.noise)):
        x = env.observe(world, i)
        packet = x, x - previous, r, r - last, u, env.noise[i - i % 2], env.since(i), price
        before = h
        h, y = net(h, *packet)
        u = net.motor(y)
        if nodes is not None:
            # online.live clips the midpoint state after lerp, downstream of its readout.
            if i % 2:
                h = h.view_as(h)
            nodes.extend((h, u))
        if alternatives is not None and i % 8 == 0:
            with torch.no_grad():
                commands = torch.cat((u[None], alternatives[i // 8]))
                trace, dx = continuations(net, env, world, i, h, x, r, price, commands)
                change, win = targets(trace, r, 4, True)
                inputs = tuple(z.detach() for z in (before, *packet))
                windows.append((*inputs, win, commands[:3], dx[:3], change))
        next_world, score = env.step(world, u, i)
        if capture is not None:
            with torch.no_grad():
                capture(i, world, before, packet, h, u, score)
        world = next_world
        scores.append(score)
        previous, last, r = x, r, env.feedback(score, i + 1)
    gain = torch.stack(scores).mean()
    # Query tensors have a leading command axis. All other fields start with the life axis.
    tape = tuple(torch.cat(group, dim=int(i >= 10)) for i, group in enumerate(zip(*windows, strict=True)))
    return gain, tape


def forecasts(net, tape, uncertainty_target=None):
    """Replay local packets. The prediction side of every training label stays frozen."""
    import torch

    before, x, dx, r, dr, u, noise, elapsed, price, win, commands, motion, change = tape
    z, y = net(before, x, dx, r, dr, u, noise, elapsed, price)
    blank = torch.zeros_like(r)

    def query(command):
        return net(z, x, torch.zeros_like(x), r, blank, command, noise, blank, price)[1]

    out = torch.vmap(query)(commands)
    displacement = (out[..., 1].mean(3) - 5 * motion).square().mean()
    estimate, spread = out[..., 2:4].mean((2, 3)).chunk(2, -1)
    error = estimate - 5 * change
    gap = 3 * error.var(0, unbiased=False).mean()
    if uncertainty_target is None:
        # A learned mixture of frozen targets can still receive credit.
        uncertainty_target = (estimate.detach() - 5 * change).abs()
    uncertainty = (torch.nn.functional.softplus(spread) - uncertainty_target).square().mean()
    point, chance = y[..., 5:7].mean((1, 2)).chunk(2, -1)
    own = (point - 5 * change[0]).square().mean() + (chance.sigmoid() - win).square().mean()
    total = displacement + error.square().mean() + 0.3 * uncertainty + gap + own
    return (displacement, gap, total), uncertainty_target


def vector_gradient(net, loss, *, keep=False, create_graph=False):
    import torch

    parts = torch.autograd.grad(
        loss, tuple(net.parameters()), retain_graph=keep or create_graph, create_graph=create_graph
    )
    return torch.cat([p.flatten() for p in parts])


def motor_gradients(net, cfg, reward, nodes, *, measure=True):
    """Measure steering at the current parameters before applying the training clamps."""
    raw = vector_gradient(net, -reward, keep=True) if measure else None
    limit = cfg.bound / (cfg.batch * cfg.steps)
    if limit:
        for node in nodes:
            node.register_hook(lambda g: g.clamp(-limit, limit))
    return raw, vector_gradient(net, -reward)


def gradients(net, cfg, sample):
    import torch

    nodes = []
    reward, tape = rollout(net, *sample, nodes=nodes)
    raw, bounded = motor_gradients(net, cfg, reward, nodes)
    terms, target = forecasts(net, tape)
    motion, gap, forecast = (vector_gradient(net, loss, keep=i < 2) for i, loss in enumerate(terms))
    joint = bounded + cfg.auxiliary * forecast
    return (
        torch.stack((raw, bounded, motion, gap, forecast, joint)),
        (tape, target),
        torch.stack((reward, *terms)).detach(),
    )


def trial(net, cfg, layout, seeds):
    """Equal length variations around one point. No optimizer, accumulation or checkpoint writes."""
    import torch
    from torch.nn.utils import parameters_to_vector, vector_to_parameters

    a, b = [draw(cfg, layout, seed) for seed in seeds]
    vectors, fixed, center = gradients(net, cfg, a)
    with torch.no_grad():
        other, tape = rollout(net, *b)
        terms, target = forecasts(net, tape)
        centers = torch.stack((center, torch.stack((other, *terms))))
        tests = ((a, fixed), (b, (tape, target)))
        anchor = parameters_to_vector(net.parameters())
        copy = deepcopy(net)
        rows = []
        for vector in vectors:
            axis = vector / vector.norm()
            for radius in RADII:
                for sign in SIGNS:
                    vector_to_parameters(anchor + sign * radius * axis, copy.parameters())
                    for sample, frozen in tests:
                        reward, _ = rollout(copy, *sample[:2])
                        losses, _ = forecasts(copy, *frozen)
                        rows.append(torch.stack((reward, *losses)))
        scores = torch.stack(rows).reshape(len(vectors), len(RADII), len(SIGNS), 2, len(FIELDS))
        return (vectors @ vectors.T).numpy(), centers.numpy(), scores.numpy()


def recurrent(net, cfg, layout, seeds):
    """Keep only parameters of the recurrent affine map for a second alignment check."""
    vectors, _, center = gradients(net, cfg, draw(cfg, layout, seeds[0]))
    mask = np.concatenate([np.full(p.numel(), name.startswith("mix.")) for name, p in net.named_parameters()])
    shared = vectors[:, mask]
    return (vectors @ vectors.T).numpy(), center.numpy(), (shared @ shared.T).numpy()


def measure(*, gradients_only=False):
    import torch

    case = recurrent if gradients_only else trial
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    dtype = torch.get_default_dtype()
    try:
        # Promote both physical worlds and archived weights for symmetric differences.
        torch.set_default_dtype(torch.float64)
        with torch.random.fork_rng(devices=[]):
            rows = []
            for path in FILES:
                net = network(path)
                rows.append([case(net, SCHEDULE, size, seeds) for size, seeds in zip(LAYOUTS, SEEDS, strict=True)])
                print("Measured", path.name, flush=True)
    finally:
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)
    data = metadata()
    for i, key in enumerate(("gram", "centers", "mix" if gradients_only else "scores")):
        data[key] = np.array([[r[i] for r in fit] for fit in rows])
    return data


def geometry(gram):
    """Lengths and cosines for negative reward, the bounded direction and forecast losses."""
    norms = np.sqrt(np.diagonal(gram, axis1=-2, axis2=-1))
    return norms, gram / norms[..., :, None] / norms[..., None, :]


def response(data):
    """Positive means a higher reward or a smaller error. Keep both signs of the perturbation."""
    effect = data["scores"] - data["centers"][:, :, None, None, None]
    return effect * np.array([1, -1, -1, -1])


def validate(path=FILE):
    """Check the provenance, gradient algebra and numerical replay of fixed targets without PyTorch."""
    if path == FILE and archive.digest(path) != DIGEST:
        raise ValueError("Changed interference archive")
    expected = metadata()
    prefix = (len(FILES), len(LAYOUTS))
    count = len(DIRECTIONS)
    shapes = {
        "gram": (*prefix, count, count),
        "centers": (*prefix, 2, len(FIELDS)),
        "scores": (*prefix, count, len(RADII), len(SIGNS), 2, len(FIELDS)),
    }
    with np.load(path, allow_pickle=False) as src:
        if set(src) != expected.keys() | shapes.keys():
            raise ValueError("Unexpected interference fields")
        for key, value in expected.items():
            if src[key].dtype != np.asarray(value).dtype or not np.array_equal(src[key], value):
                raise ValueError(f"Different interference metadata for {key}")
        data = {k: src[k] for k in shapes}
    for k, shape in shapes.items():
        a = data[k]
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid interference array {k}")
        if k != "gram" and (
            (abs(a[..., 0]) > 1).any() or (a[..., 1:] < 0).any() or (a[..., 3] < a[..., 1] + a[..., 2]).any()
        ):
            raise ValueError("Invalid reward or forecast loss")
    gram = data["gram"]
    if not np.allclose(gram, gram.swapaxes(-1, -2)) or (np.diagonal(gram, axis1=-2, axis2=-1) <= 0).any():
        raise ValueError("Invalid gradient products")
    norms, cosine = geometry(gram)
    joint = gram[..., 1] + SCHEDULE.auxiliary * gram[..., 4]
    if np.linalg.eigvalsh(cosine).min() < -1e-10 or not np.allclose(gram[..., 5], joint, atol=1e-10, rtol=1e-10):
        raise ValueError("Inconsistent gradient directions")
    step = response(data)[:, :, :, 1, :, 0, 1:]
    measured = (step[..., 0, :] - step[..., 1, :]) / (2 * RADII[1])
    if not np.allclose(measured, gram[..., 2:5] / norms[..., None], atol=5e-7, rtol=5e-6):
        raise ValueError("Frozen forecast differences disagree with gradients")
    return data


def summary(data):
    norms, cosine = geometry(data["gram"])
    print("Batches", norms.shape[0] * norms.shape[1])
    print("Median norm", dict(zip(DIRECTIONS, np.median(norms, axis=(0, 1)).round(6).tolist(), strict=True)))
    print("Global clip count", int((norms[..., 5] > 0.5).sum()))
    ratios = SCHEDULE.auxiliary * norms[..., 2:5] / norms[..., 1:2]
    print("Median norm ratio to bounded motor for weighted motion, gap, forecast", np.median(ratios, (0, 1)))
    print("Direction / median cosine with raw and bounded motor / median absolute / negative counts / sign changes")
    for i, name in enumerate(DIRECTIONS):
        values = cosine[..., i, :2].reshape(-1, 2)
        flips = (values[:, 0] * values[:, 1] < 0).sum()
        print(name, np.median(values, 0).round(6), np.median(abs(values), 0).round(6), (values < 0).sum(0), flips)
    benefit = response(data)
    descent = benefit[:, :, :, :, 0]
    symmetric = 0.5 * (descent - benefit[:, :, :, :, 1])
    match = np.sign(symmetric[..., 0, 0]) == np.sign(cosine[..., 0, None])
    print("Matches to the raw reward derivative sign", match.sum((0, 1, 2)), "at radii", RADII)
    print("Positive means improvement", *FIELDS)
    for world, label in enumerate(("matched", "fresh")):
        for i, name in enumerate(DIRECTIONS):
            for kind, array in (("descent", descent), ("symmetric", symmetric)):
                change = array[:, :, i, 0, world]
                print(label, name, kind, "mean", change.mean((0, 1)), "wins", (change > 0).sum((0, 1)))
    for kind, array in (("descent", descent), ("symmetric", symmetric)):
        delta = array[:, :, 5, 0, 1] - array[:, :, 1, 0, 1]
        print("Fresh joint over bounded", kind, "mean", delta.mean((0, 1)), "wins", (delta > 0).sum((0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--out", type=Path, help="Record a new measurement in an unused path")
    action.add_argument("--replay", action="store_true", help="Repeat the CPU measurement without writing")
    action.add_argument("--gradients", action="store_true", help="Check all gradients and isolate the recurrent map")
    args = parser.parse_args()
    if args.out:
        if args.out.exists():
            parser.error("Choose an unused path")
        archive.output(args.out, **measure())
    data = validate(args.out or FILE)
    if args.replay or args.gradients:
        repeated = measure(gradients_only=args.gradients)
        expected = {"gram": data["gram"], "centers": data["centers"][:, :, 0]} if args.gradients else data
        for key, value in expected.items():
            np.testing.assert_allclose(value, repeated[key], rtol=0, atol=1e-8, equal_nan=False, err_msg=key)
        if args.gradients:
            _, cosine = geometry(repeated["mix"])
            values = cosine[..., 1, 2:5]
            print("Checked full gradients and matched baseline scores")
            print("Recurrent map only, bounded motor against motion, gap and whole forecast")
            print("Median cosine", np.median(values, (0, 1)), "negative counts", (values < 0).sum((0, 1)))
        else:
            print("Verified", FILE)
    summary(data)


if __name__ == "__main__":
    main()
