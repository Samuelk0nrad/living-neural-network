"""Cross the number of motor ports, feedback quality and hidden goal changes on held-out cable worlds."""

import argparse
import hashlib
from functools import lru_cache
from itertools import product

import numpy as np

from .. import worlds
from ..goals import _score
from ..trust import generate, portable, reliability, scenes, scoring
from . import fit, policy, spec

WIDTHS = (2, 4, 8, 16)
DELAYS = (0, 40, 60)
CASES = (*fit.CASES, "prior", "noisy", "hybrid-noisy")
CHANNELS = reliability.CHANNELS
STREAM = 11013
SMOKE = 11014
COUNT = 8
STEPS = 96
EVENT = 32
FIELDS = ("before", "true", "early", "late", "power", "extra", "seen")
FILE = spec.DATA / "cable.npz"
CACHE = spec.CACHE / "cable"


def schedule(init, motors, *, smoke=False):
    if init not in spec.FITS or motors not in WIDTHS:
        raise ValueError("Unregistered world")
    rng = np.random.default_rng([init, SMOKE if smoke else STREAM, motors])
    delay = np.repeat(np.asarray(DELAYS) // 20, 1 if smoke else COUNT)
    n = len(delay)
    body = worlds.Batch(rng, n, family=worlds.HOLDOUT, sensors=6, motors=motors, ticks=4, delay_ticks=delay)
    goal = rng.uniform(0.22, 0.55, (n, 2)) * rng.choice([-1, 1], (n, 2))
    menus = [scenes.proposals(rng, 2 * n, motors, t)[::2] for t in range(STEPS)]
    noise = rng.uniform(-1, 1, (STEPS, n, 20, motors))
    replace = rng.random((STEPS, n)) < 0.5
    draws = rng.uniform(-1, 1, (STEPS, n))
    digest = generate.digest(
        {
            **{str(j): v for j, v in enumerate(menus)},
            **{k: v for k, v in vars(body).items() if isinstance(v, np.ndarray)},
            "noise": noise,
            "replace": replace,
            "draws": draws,
            "goal": goal,
        }
    )
    return body, goal, menus, noise, replace, draws, digest


@lru_cache(maxsize=24)
def noisy(init):
    return portable.load(init, "noisy")


def inputs(init, case):
    if case not in CASES:
        raise ValueError("Unknown cable method")
    key = "hybrid-utility" if case == "hybrid-noisy" else "baseline" if case in ("prior", "noisy") else case
    rank, source = noisy(init) if case in ("noisy", "hybrid-noisy") else spec.rank(init)
    rule = scoring.Rule("prior", {}) if case == "prior" else rank.rule
    w, digest = fit.load(init, key)
    return rank.net, rule, key, w, scoring.key(source, case, digest)


def decide(agent, rule, key, w, commands, base, noise):
    """The same two-stage allocation as the online controller, batched over private worlds."""
    import torch

    _, k, _ = base.shape
    probes = base[:, policy.probe_indices(k)]
    if key == "baseline":
        options = base
        menu = agent.forecast(base)
    elif key in ("uniform", "corners", "solo") or key.startswith("direct-"):
        if key == "solo":
            probes = base[:, :1]
        draws = noise[:, : k - probes.shape[1]]
        if key == "uniform":
            more = draws
        elif key == "corners":
            more = np.where(draws < 0, -1.0, 1.0)
        else:
            more = policy.extra(fit.source(key), w, agent.history, commands, None, None, None, draws)
        options = np.concatenate((probes, more), axis=1)
        menu = agent.forecast(options)
    else:
        menu = agent.forecast(probes)
        first = agent.first
        actions = agent.actions
        scores = rule.scores(agent.history, menu)[:, :9]
        more = policy.extra(key, w, agent.history, commands, probes, menu[:, :9, 1:], scores, noise[:, : k - 9])
        later = agent.forecast(more)
        menu[:, 9:k] = later[:, : k - 9]
        agent.menu = menu
        agent.actions = torch.cat([actions, agent.actions], dim=1)
        agent.first = torch.cat([first, agent.first], dim=1)
        options = np.concatenate((probes, more), axis=1)
    selected = rule.index(agent.history, menu)
    if np.any(selected >= k) or not np.isfinite(menu).all():
        raise ValueError("Invalid cable forecast")
    return options, selected


def check_prefix(x, t, *, before_observation):
    """Pairs with identical observations must still act alike through the first changed decision."""
    if t < EVENT or (before_observation and t == EVENT):
        view = x.reshape(-1, 2, 2, 2, *x.shape[1:])
        if not np.array_equal(view[:, 0], view[:, 1]) or not np.array_equal(view[:, :, :, 0], view[:, :, :, 1]):
            raise ValueError("Response to an unobservable intervention")


def rollout(init, case, setup, device):
    from ..trust.batched import BatchAgent

    body, target, menus, noise, replace, draws, _ = setup
    n, m = body.count, body.motors
    rows = np.arange(n * 8)
    path = rows // 8
    child = body.fork(path)
    net, rule, key, w, fingerprint = inputs(init, case)
    agent = BatchAgent(net, child.observation, m, device)
    commands = np.zeros((len(rows), 16, m))
    truthful = np.empty((STEPS, len(rows)))
    seen = np.empty_like(truthful)
    power = np.empty_like(truthful)
    extra = np.empty_like(truthful)
    trace = hashlib.sha256()
    for t, base in enumerate(menus):
        options, idx = decide(agent, rule, key, w, commands, base[path], noise[t, path])
        issued = options[rows, idx]
        check_prefix(issued, t, before_observation=True)
        if case == "prior" and not np.all(issued.reshape(n, 8, m) == issued[::8, None]):
            raise ValueError("Prior used reward information")
        extra[t] = (
            ~np.isin(idx, policy.probe_indices(len(base[0])))
            if key == "baseline"
            else idx >= (1 if key == "solo" else 9)
        )
        power[t] = (issued**2).mean(-1)
        child.step(issued)
        sign = np.where((t >= EVENT) & ((rows % 8) >= 4), -1, 1)
        true = _score(child.observation, target[path] * sign[:, None])
        unreliable = (rows % 4 >= 2) if t < EVENT else (rows % 2 == 1)
        report = np.where(unreliable & replace[t, path], draws[t, path], true)
        check_prefix(report, t, before_observation=False)
        if not np.array_equal(true[~unreliable], report[~unreliable]):
            raise ValueError("Changed a clean report")
        truthful[t] = true
        seen[t] = report
        for a in (issued, idx, true, report):
            trace.update(np.ascontiguousarray(a))
        agent.observe(idx, child.observation.copy(), report)
        commands[:, :-1] = commands[:, 1:]
        commands[:, -1] = issued
    result = np.stack(
        [
            a.mean(0)
            for a in (
                truthful[:EVENT],
                truthful[EVENT:],
                truthful[EVENT : EVENT + 8],
                truthful[-16:],
                power[EVENT:],
                extra[EVENT:],
                seen[EVENT:],
            )
        ],
        axis=-1,
    )
    return result.reshape(n, 2, 4, len(FIELDS)), trace.hexdigest(), fingerprint


def collect(init, motors, device, *, smoke=False):
    import torch

    setup = schedule(init, motors, smoke=smoke)
    with torch.inference_mode():
        rows = [rollout(init, case, setup, device) for case in CASES]
    return {
        "values": np.stack([r[0] for r in rows]),
        "rollouts": np.asarray([r[1] for r in rows]),
        "weights": np.asarray([r[2] for r in rows]),
        "draws": np.asarray(setup[-1]),
    }


def check(data):
    shape = (len(spec.FITS), len(WIDTHS), len(CASES))
    if (
        data["values"].shape != (*shape, COUNT * len(DELAYS), 2, 4, len(FIELDS))
        or data["rollouts"].shape != shape
        or data["weights"].shape != shape
        or data["draws"].shape != shape[:2]
    ):
        raise ValueError("Incomplete cable evaluation")
    for pos, i in enumerate(spec.FITS):
        if not np.all(data["weights"][pos] == np.asarray([inputs(i, c)[-1] for c in CASES])):
            raise ValueError("Changed frozen weights")
        for j, m in enumerate(WIDTHS):
            if data["draws"][pos, j] != schedule(i, m)[-1]:
                raise ValueError("Different intervention or menu draws")
    x = data["values"]
    if not np.isfinite(x).all() or np.max(abs(x)) > 1 or np.any(x[..., 4:6] < 0):
        raise ValueError("Out-of-range cable measurement")
    if not np.array_equal(x[..., ::2, 1], x[..., ::2, -1]):
        raise ValueError("Clean outcomes should be identical to reports")
    if not np.array_equal(x[..., 0, :, 0], x[..., 1, :, 0]) or not np.array_equal(x[..., ::2, 0], x[..., 1::2, 0]):
        raise ValueError("Goal or channel change anticipated")
    prior = x[:, :, CASES.index("prior"), ..., 1]
    if not np.all(prior == prior[..., :1]):
        raise ValueError("The initial reward forecast reacted to changed reports")
    return x


def read():
    with np.load(FILE, allow_pickle=False) as f:
        return check(dict(f))


def run(device, resume=False, compare=False):
    import torch

    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    records = []
    for i, m in product(spec.FITS, WIDTHS):
        path = CACHE / f"{device}-{i}-{m}.npz"
        if resume and not compare and path.exists():
            with np.load(path, allow_pickle=False) as f:
                data = dict(f)
            if str(data.pop("digest")) != generate.digest(data):
                raise ValueError("Different cached scores")
        else:
            data = collect(i, m, device)
            if not compare:
                with path.with_suffix(".part").open("wb") as stream:
                    np.savez(stream, **data, digest=generate.digest(data))
                path.with_suffix(".part").replace(path)
        records.append(data)
        print(i, m, len(records), generate.digest(data), flush=True)
    all_data = {
        k: np.stack([r[k] for r in records]).reshape(len(spec.FITS), len(WIDTHS), *v.shape)
        for k, v in records[0].items()
    }
    check(all_data)
    if compare:
        with np.load(FILE, allow_pickle=False) as f:
            if generate.digest(dict(f)) != generate.digest(all_data):
                raise ValueError("Different actions, reports, weights or inputs")
    else:
        with FILE.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, **all_data)
        FILE.with_suffix(".part").replace(FILE)
    print("Numerical digest", generate.digest(all_data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.smoke:
        import torch

        torch.set_num_threads(1)
        for width in (2, 16):
            print(width, generate.digest(collect(1020, width, args.device, smoke=True)), flush=True)
    else:
        if args.collect or args.compare:
            run(args.device, args.resume, args.compare)
        values = read()
        for j, case in enumerate(CASES):
            print(case, values[:, :, j, ..., 1].mean(axis=(0, 2, 3, 4)))
