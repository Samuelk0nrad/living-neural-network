"""Replay all final selectors on unchanged menus and measure a ceiling for per-command blending."""

import argparse
from functools import partial
from itertools import product

import numpy as np

from ..attention import transfer_audit, transfer_confirm
from ..decisions import audit
from ..trust import generate, relative
from . import fit, paired, policy, rerank, spec

OUTPUT = spec.DATA / "selection.npz"
START = 220000
COUNT = 2
SOURCES = rerank.SOURCES
SHAPE = (len(spec.FITS), len(spec.BODIES), len(audit.DELAYS), COUNT, len(audit.CHECKS))
RULES = (*rerank.SCORERS, "ceiling", "best")
BUDGETS = ("full", "eleven")


def record(rows, body, agents, step):
    options = np.stack([a.last_options for a in agents])
    k, m = options.shape[1:]
    chosen = np.array([a.last_index for a in agents])
    menus = np.stack([a.last_menu for a in agents])
    if not np.all(options[1:, :9] == options[0, policy.probe_indices(k)]):
        raise ValueError("Different initial probes")
    actions, reverse = np.unique(options.reshape(-1, m), axis=0, return_inverse=True)
    index = reverse.reshape(len(agents), k)
    # No alternative outcome is used by the driver or by any of the trained selectors.
    after, values, _ = transfer_audit.branches(body, actions)
    reward = np.zeros(menus.shape[:2])
    reward[:, :k] = values.mean(1)[index]
    rows.append({"history": agents[0].history.copy(), "menus": menus, "returns": reward})
    j = index[0, chosen[0]]
    return chosen, after[j, 0], values[j, 0], generate.digest({"actions": options})


def trial(init, name, delay, seed):
    rows = []
    choices, digests, driver = paired.replay(init, name, seed, delay, cases=SOURCES, measure=partial(record, rows))
    return dict(
        driver=driver, original=choices, commands=digests, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}
    )


def targets():
    return [
        (init, name, delay, START + i * COUNT + s)
        for i, init in enumerate(spec.FITS)
        for name, delay, s in product(spec.BODIES, audit.DELAYS, range(COUNT))
    ]


def collect(jobs):
    tasks = targets()
    data = transfer_confirm.execute(trial, {t: t for t in tasks}, jobs)
    return dict(
        sources=np.array([[fit.load(i, k)[1] for k in SOURCES] for i in spec.FITS]),
        **{k: np.stack([data[t][k] for t in tasks]).reshape(*SHAPE[:-1], *v.shape) for k, v in data[tasks[0]].items()},
    )


def validate(data):
    for key, tail in (
        ("original", (4,)),
        ("commands", ()),
        ("history", (16, 8)),
        ("menus", (4, 21, 5)),
        ("returns", (4, 21)),
    ):
        x = data[key]
        if x.shape != (*SHAPE, *tail) or (key != "commands" and not np.isfinite(x).all()):
            raise ValueError("Selection study is incomplete")
    if data["sources"].tolist() != [[fit.load(i, k)[1] for k in SOURCES] for i in spec.FITS]:
        raise ValueError("Unexpected proposals or predictor")
    widths = 19 + 2 * (np.array(audit.CHECKS) % 2)
    if not np.all(data["menus"][..., 0] == (np.arange(21) < widths[:, None, None])):
        raise ValueError("Incorrect forecast budget")
    if data["driver"].shape != (*SHAPE[:-1], 4) or not np.isfinite(data["driver"]).all():
        raise ValueError("Missing or nonfinite baseline visit")
    if np.any(data["returns"] * (1 - data["menus"][..., 0])):
        raise ValueError("Nonzero outcome for a missing action")
    for t, k in enumerate(widths):
        indices = policy.probe_indices(k)
        rewards = data["returns"][..., t, :, :]
        forecasts = data["menus"][..., t, :, :, :]
        if not (rewards[..., 1:, :9] == rewards[..., :1, :][..., indices]).all():
            raise ValueError("Different common probe outcomes")
        if not np.allclose(forecasts[..., 1:, :9, :], forecasts[..., :1, :, :][..., indices, :], rtol=0, atol=1e-12):
            raise ValueError("Different common probe forecasts")


def eleven(menus, values):
    # Keep one more symmetric pair for the original sampler and two new draws for each alternative.
    counts = menus[:, 0, :, 0].sum(1)
    result = menus[:, :, :11].copy()
    outcomes = values[:, :, :11].copy()
    for k in (19, 21):
        positions = sorted([*policy.probe_indices(k), 5, k // 2 + 5])
        mask = counts == k
        result[mask, 0] = menus[mask, 0][:, positions]
        outcomes[mask, 0] = values[mask, 0][:, positions]
    return result, outcomes


def possible(prior, live, valid):
    """Generous bound. Choose each command's endpoints independently, resolving ties favorably."""
    floor = np.where(valid, np.minimum(prior, live), -np.inf).max(1, keepdims=True)
    return (valid > 0) & (np.maximum(prior, live) >= floor - 1e-14)


def assess(init, history, menus, values):
    n, c, k, _ = menus.shape
    x = menus.reshape(n * c, k, 5)
    y = values.reshape(n * c, k)
    h = np.repeat(history, c, axis=0)
    _, _, p, q, valid = relative._inputs(h, x)
    can_win = possible(p, q, valid)
    chosen = np.stack([rerank.load(init, key)[0].index(h, x) for key in rerank.SCORERS], axis=1)
    rows = np.arange(n * c)
    if not valid[rows[:, None], chosen].all() or not can_win[rows[:, None], chosen[:, :3]].all():
        raise ValueError("A blend issued an impossible command")
    actual = y[rows[:, None], chosen]
    best = np.where(valid, y, -np.inf).max(1)
    ceiling = np.where(can_win, y, -np.inf).max(1)
    return np.column_stack((actual, ceiling, best)).reshape(n, c, len(RULES)), chosen.reshape(n, c, -1)


def evaluate(data):
    validate(data)
    blocks = []
    for i, init in enumerate(spec.FITS):
        h = data["history"][i].reshape(-1, 16, 8)
        m = data["menus"][i].reshape(-1, len(SOURCES), 21, 5)
        y = data["returns"][i].reshape(-1, len(SOURCES), 21)
        scores, actions = assess(init, h, m, y)
        if not np.array_equal(actions[:, :, 0], data["original"][i].reshape(-1, len(SOURCES))):
            raise ValueError("Different winner in online and batched scoring")
        reduced, _ = assess(init, h, *eleven(m, y))
        blocks.append(np.stack((scores, reduced), axis=1))
    out = np.stack(blocks).reshape(*SHAPE, len(BUDGETS), len(SOURCES), len(RULES))
    if (out[..., 1, :, -1] > out[..., 0, :, -1]).any():
        raise ValueError("Reduced menu was not nested")
    return out


def read():
    with np.load(OUTPUT, allow_pickle=False) as raw:
        return evaluate(dict(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.collect or args.compare:
        data = collect(args.jobs)
        validate(data)
        if args.compare:
            with np.load(OUTPUT, allow_pickle=False) as store:
                if generate.digest(dict(store)) != generate.digest(data):
                    raise ValueError("Different selection histories or outcomes")
        else:
            with OUTPUT.with_suffix(".part").open("wb") as file:
                np.savez_compressed(file, **data)
            OUTPUT.with_suffix(".part").replace(OUTPUT)
    print(RULES)
    print(read()[:, :7].mean((0, 1, 2, 3, 4)))
