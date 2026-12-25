"""What motor update would follow from the predicted and the real consequences of the same command?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    config,
    consequence,
    domain,
    interference,
    policy,
    statistics,
    teaching,
)

ROOT = cohort.FOLDER / "actor"
TEACHERS = ("real", "forecast", "reassigned")
SPACES = ("command", "parameters")
HISTORIES = ("source", "fresh")
LAYOUTS = ((4, 2), (6, 3), (5, 1), (8, 2))
RADIUS = 0.001
SIGN = (-1, 1)
METHODS = {
    key: tuple(k for k in s.trainable if config.INTERVENTIONS.get(s.methods[k], (0, False))[0] == 4)
    for key, s in consequence.SERIES.items()
}
METHODS["teaching"] = tuple(k for k in teaching.ARMS if k != "motor")
CFG = replace(domain.CFG, batch=48)


def sources(group, i):
    paths = {}
    for k in METHODS[group]:
        if group == "teaching":
            teaching.model(k, i)
            paths[k] = teaching.path(k, i)
        else:
            series = consequence.SERIES[group]
            consequence.model(series, k, i)
            paths[k] = series.path(k, i)
    return paths


def seeds(i):
    start = 892000 + 2 * len(LAYOUTS) * cohort.FITS.index(i)
    return np.arange(start, start + 2 * len(LAYOUTS)).reshape(-1, 2)


def sample(net, layout, seed, cfg=CFG):
    """Freeze real histories, including the state sent forward before any intervention."""
    import torch

    env, price, _ = interference.draw(cfg, layout, seed)
    world = env.start()
    x = env.observe(world)
    previous, u = x, env.u
    h = net.start(x, u)
    last = r = torch.zeros_like(price)
    rows = []
    actual = []
    with torch.no_grad():
        for j in range(cfg.steps):
            x = env.observe(world, j)
            packet = x, x - previous, r, r - last, u, env.noise[j - j % 2], env.since(j), price
            old = h
            h, y = net(old, *packet)
            u = net.motor(y)
            if j % 8 == 0:
                rows.append((j, world, old, packet, h, u))
            world, score = env.step(world, u, j)
            actual.append(score)
            previous, last, r = x, r, env.feedback(score, j + 1)
    return env, rows, torch.stack(actual).reshape(-1, 8, *r.shape)[:, :4]


def gradients(actor, mode, tape):
    """Both signals differentiate only the same immediate output, at the same fixed history."""
    import torch

    from .effect_learning import action_continuations, forecast

    env, rows, expected = tape
    real, pred, issued = [], [], []
    for idx, (j, world, old, packet, h, actual) in enumerate(rows):
        x, _, r, _, _, noise, _, price = packet
        trace, _, slope = action_continuations(actor, env, world, j, h, x, r, price, actual[None])
        torch.testing.assert_close(trace[0], expected[idx], rtol=0, atol=1.0e-12)
        real.append(slope[0])
        u = actual.detach().requires_grad_()
        value = forecast(actor, h, x, r, u, noise, price, mode)[..., 2].mean((1, 2)) / 5
        pred.append(torch.autograd.grad(value.sum(), u)[0])
        now = actor.motor(actor(old, *packet)[1])
        torch.testing.assert_close(actual, now, rtol=0, atol=1.0e-12)
        issued.append(now)
    p = torch.stack(pred)
    commands = torch.stack([torch.stack(real), p, p.roll(1, dims=1)])
    actions = torch.stack(issued)
    loss = (actions[None] * commands).sum(-1).mean((1, 2))
    directions = []
    for j, item in enumerate(loss):
        parts = torch.autograd.grad(item, tuple(actor.parameters()), retain_graph=j + 1 < len(loss))
        directions.append(torch.cat([v.flatten() for v in parts]))
    return commands.flatten(1), torch.stack(directions)


def score(actor, tape, probes):
    """Each probe can change only the issued motor vector. All branches inherit the actual memory."""
    import torch

    from .effect_learning import continuations

    env, rows, expected = tape
    scores = []
    with torch.no_grad():
        for idx, (j, world, old, packet, h, actual) in enumerate(rows):
            x, _, r, _, _, _, _, price = packet
            proposals = [net.motor(net(old, *packet)[1]) for net in probes]
            trace, _ = continuations(actor, env, world, j, h, x, r, price, torch.stack([actual, *proposals]))
            torch.testing.assert_close(trace[0], expected[idx], rtol=0, atol=1.0e-12)
            scores.append(trace.mean((1, 2, 3)))
    return torch.stack(scores).mean(0)


def experiment(net, mode, tapes, radius=RADIUS):
    import torch
    from torch.nn.utils import parameters_to_vector, vector_to_parameters

    commands, params = gradients(net, mode, tapes[0])
    gram = torch.stack([m @ m.T for m in (commands, params)])
    start = parameters_to_vector(net.parameters()).detach()
    probes = []
    for v in params:
        unit = v / v.norm().clamp_min(1.0e-30)
        for sign in SIGN:
            probe = deepcopy(net)
            vector_to_parameters(start + sign * radius * unit, probe.parameters())
            probes.append(probe)
    results = torch.stack([score(net, tape, probes) for tape in tapes])
    base = results[:, 0]
    changes = (results[:, 1:] - base[:, None]).reshape(2, 3, 2)
    return gram.numpy(), base.numpy(), changes.numpy()


def measure(job):
    import torch

    path, layout, pair = job
    old = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_default_dtype(torch.float64)
            actor = interference.network(path)
            mode = policy.load(path)[0].query
            return experiment(actor, mode, [sample(actor, layout, int(seed)) for seed in pair])
        finally:
            torch.set_default_dtype(old)


def location(group, i):
    if group not in METHODS or i not in cohort.FITS:
        raise ValueError("Unregistered actor comparison")
    return ROOT / group / f"credit-{i}.npz"


def identity(group, i, paths):
    return {
        "series": group,
        "fit": i,
        "methods": list(paths),
        "sources": [archive.digest(p) for p in paths.values()],
        "layouts": LAYOUTS,
        "batch": CFG.batch,
        "steps": CFG.steps,
        "moments": domain.CHECKS,
        "seeds": seeds(i),
        "teachers": TEACHERS,
        "spaces": SPACES,
        "histories": HISTORIES,
        "radius": RADIUS,
        "signs": SIGN,
    }


def check(data, meta):
    shape = (len(meta["methods"]), len(LAYOUTS))
    fields = {"gram": (*shape, 2, 3, 3), "base": (*shape, 2), "changes": (*shape, 2, 3, 2)}
    if set(data) != set(meta) | set(fields) or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Mismatched worlds, definitions, or controller files")
    for k, target in fields.items():
        a = data[k]
        if a.shape != target or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k} measurements")
    gram, base, delta = (data[k] for k in fields)
    if (
        not np.allclose(gram, gram.swapaxes(-1, -2), rtol=0, atol=1.0e-12)
        or np.min(np.linalg.eigvalsh(gram)) < -1.0e-10
        or not np.allclose(gram[:, :, 0, 1, 1], gram[:, :, 0, 2, 2], atol=1.0e-14, rtol=1.0e-10)
    ):
        raise ValueError("Invalid inner products or changed command multiset")
    if np.max(abs(base)) > 1.00001 or np.max(abs(base[..., None, None] + delta)) > 1.00001:
        raise ValueError("Invalid actual reward")


def read(group, i):
    with np.load(location(group, i), allow_pickle=False) as entries:
        data = dict(entries)
    check(data, identity(group, i, sources(group, i)))
    return data


def collect(pool, group, i, resume, replay):
    dst = location(group, i)
    if dst.exists() or replay:
        recorded = read(group, i)
        if not replay:
            if resume:
                return
            raise ValueError(f"Existing measurements at {dst}")
    paths = sources(group, i)
    meta = identity(group, i, paths)
    jobs = [(path, layout, pair) for path in paths.values() for layout, pair in zip(LAYOUTS, seeds(i), strict=True)]
    batches = list(pool.map(measure, jobs))
    data = {k: np.asarray(v) for k, v in meta.items()}
    for key, rows in zip(("gram", "base", "changes"), zip(*batches, strict=True), strict=True):
        data[key] = np.stack(rows).reshape(len(paths), len(LAYOUTS), *rows[0].shape)
    check(data, meta)
    if replay:
        for field, values in data.items():
            np.testing.assert_array_equal(values, recorded[field], err_msg=field)
    else:
        archive.output(dst, **data)
        read(group, i)
    print("Replayed" if replay else "Recorded", "motor gradients", group, i, flush=True)


def validate():
    inventory = set()
    for group, i in product(METHODS, cohort.FITS):
        read(group, i)
        inventory.add(location(group, i))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected motor measurements")
    return {str(path.relative_to(cohort.FOLDER)): archive.digest(path) for path in sorted(inventory)}


def geometry(gram):
    """Output axes include the two spaces, then the three teaching signals."""
    norms = np.sqrt(np.maximum(np.diagonal(gram, axis1=-2, axis2=-1), 0.0))
    dot = gram[..., 0, :]
    scale = norms[..., 0, None] * norms
    ok = scale > 0
    cosine = np.divide(dot, scale, out=np.zeros_like(dot), where=ok)
    ratio = np.divide(norms, norms[..., 0, None], out=np.zeros_like(dot), where=norms[..., 0, None] > 0)
    return norms, dot, cosine, ratio, ok


def summarize(rows, methods):
    if len(rows) != len(cohort.FITS) or any(tuple(r["methods"]) != tuple(methods) for r in rows):
        raise ValueError("Expected complete and correctly indexed comparison")
    norms, dots, cos, ratios, valid = geometry(np.stack([r["gram"] for r in rows]))
    changes = np.stack([r["changes"] for r in rows])
    out = {}
    for m, key in enumerate(methods):

        def stats(data):
            return statistics.effect(data, np.zeros_like(data))

        def direction(t, m=m):
            fields = {}
            for j, space in enumerate(SPACES):
                mask = valid[:, m, :, j, t]

                def average(data, m=m, j=j, t=t, mask=mask):
                    return float(data[:, m, :, j, t][mask].mean()) if mask.any() else None

                fields[space] = {
                    "cosine": average(cos),
                    "relative_length": average(ratios),
                    "dot": average(dots),
                    "length": float(norms[:, m, :, j, t].mean()),
                    "undefined": int((~mask).sum()),
                }
            motion = changes[:, m, :, :, t]
            for j, stage in enumerate(HISTORIES):
                step = motion[:, :, j]
                fields[stage] = {"positive": stats(step[..., 1]), "symmetric": stats((step[..., 1] - step[..., 0]) / 2)}
            n = norms[:, m, :, 1, t]
            estimate = RADIUS * np.divide(dots[:, m, :, 1, t], n, out=np.zeros_like(n), where=n > 0)
            fields["linear"] = float(estimate.mean())
            fields["mean_abs_residual"] = float(abs(estimate - (motion[:, :, 0, 1] - motion[:, :, 0, 0]) / 2).mean())
            return fields

        fresh = changes[:, m, :, 1, :, 1]
        out[key] = {
            **{name: direction(t) for t, name in enumerate(TEACHERS)},
            "forecast_minus_reassigned": statistics.effect(fresh[..., 1], fresh[..., 2]),
            "forecast_minus_real": statistics.effect(fresh[..., 1], fresh[..., 0]),
        }
    return out


def summary():
    return {g: summarize([read(g, i) for i in cohort.FITS], methods) for g, methods in METHODS.items()}


def results(studies):
    from .tables import label, number, table

    def rows():
        for group, cases in studies.items():
            for case, row in cases.items():
                yield group.capitalize() + " · " + (case.capitalize() if group == "teaching" else label(case)), row

    def units(x):
        return number(1.0e6 * x, 3)

    def estimate(q):
        return f"{units(q['gain'])} [{units(q['low'])}, {units(q['high'])}]"

    parts = [
        "# Would predicted consequences teach the same movement?",
        "[Protocol and interpretation](actor-design.md) · [Loss comparison](interference.md) · [Overview](README.md)",
        "Ordinary generated practice worlds, four layouts and twelve training blocks. Both teaching signals pass through the same command at the same time. Only one motor decision can change. Every physical measurement here is the mean over the four events beginning at that decision. These tiny probes never alter the installed models.",
        "## Does the suggested update generalize to fresh practice worlds?",
        "Reward changes are in millionths. A positive change favors a small step along the named direction compared with no change. Reassigned gives the predicted motor direction to the next life before computing the parameter update. The last two columns compare forecast and reassignment with paired intervals and counts over training blocks. The controller's earlier history and subsequent policy stay fixed in both tests.",
        table(
            "Training|Real|Forecast|Reassigned|Forecast − reassigned|Positive",
            (
                (
                    k,
                    *(estimate(row[t]["fresh"]["positive"]) for t in TEACHERS),
                    estimate(row["forecast_minus_reassigned"]),
                    str(row["forecast_minus_reassigned"]["positive"]) + "/12",
                )
                for k, row in rows()
            ),
        ),
        "## How closely do the directions agree?",
        "Command compares derivatives of reward with respect to the motor vector. Parameters compares the updates after passing those signals through the current decision. A cosine of one indicates the same direction. Lengths are relative to the simulator direction. Reassignment is a check on agreement due to shared biases. Undefined counts cover zero lengths across the 48 layout and run combinations and are excluded from ratios and cosines.",
        table(
            "Training|Space|Cosine|Relative length|Reassigned cosine|Reassigned length|Undefined forecast|Undefined reassigned",
            (
                (
                    k,
                    space.capitalize(),
                    *(number(row[t][space][f]) for t in TEACHERS[1:] for f in ("cosine", "relative_length")),
                    *(row[t][space]["undefined"] for t in TEACHERS[1:]),
                )
                for k, row in rows()
                for space in SPACES
            ),
        ),
        "## Does the derivative describe a small actual step?",
        "The expected linear change on the original histories is the dot product of the true and proposed parameter gradients, divided by the proposed length and multiplied by 0.001. The symmetric measurement takes half the difference between the positive and negative steps. All values are again in millionths of reward.",
        table(
            "Training|Teacher|Linear|Source symmetric|Mean absolute difference|Source positive|Fresh symmetric",
            (
                (
                    k,
                    t.capitalize(),
                    units(r["linear"]),
                    units(r["source"]["symmetric"]["gain"]),
                    units(r["mean_abs_residual"]),
                    units(r["source"]["positive"]["gain"]),
                    units(r["fresh"]["symmetric"]["gain"]),
                )
                for k, row in rows()
                for t in TEACHERS
                for r in (row[t],)
            ),
        ),
        "Each controller generates its own visits. Different controls change the states visited. Differences between rows reflect both learning and the questions asked by those visits. These measurements cannot establish the advantage of a new deployed policy, ongoing adaptation or actual use of the forecast by the live network.",
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--groups", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--jobs", type=int, default=2)
    a = parser.parse_args()
    if a.jobs < 1 or a.replay and a.resume or any(len(set(k)) != len(k) for k in (a.fits, a.groups)):
        parser.error("Use positive process counts, distinct groups and fits and --resume only with --evaluate")
    with ProcessPoolExecutor(a.jobs) as pool:
        for group, i in product(a.groups, a.fits):
            collect(pool, group, i, a.resume, a.replay)


if __name__ == "__main__":
    main()
