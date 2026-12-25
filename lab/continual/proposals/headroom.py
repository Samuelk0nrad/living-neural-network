"""Separate proposal coverage from imperfect ranking on the same frozen histories."""

import argparse
from itertools import product

import numpy as np

from .. import motion_check, proposal_sampling, timing_check
from ..attention import transfer_audit, transfer_confirm
from ..decisions import audit
from ..trust import generate
from . import spec

OUTPUT = spec.DATA / "headroom.npz"
CUTS = audit.CHECKS
EXTRA_PAIRS = (0, 10, 54)
WIDTHS = (21, 41, 129)
START = 200000
STREAM = 11001


def widen(options, rng):
    x = rng.uniform(-1, 1, (EXTRA_PAIRS[-1], options.shape[1]))
    x *= np.max(abs(x), axis=1, keepdims=True)
    return np.concatenate([options, np.stack((x, -x), axis=1).reshape(-1, x.shape[1])])


def replay(init, name, delay):
    seed = START + spec.PILOTS.index(init)
    rng = np.random.default_rng([STREAM, seed, spec.BODIES.index(name), delay])
    body = motion_check.body(name, seed)
    if delay:
        body = timing_check.Delay(body)
    rank, source = spec.rank(init)
    agent = rank.make_agent(seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    out = []
    for step, options in enumerate(proposal_sampling.menus(seed, body.motors, "radius-square")):
        issued = agent.choose(before, options, horizon=2)
        if step in CUTS:
            candidates = widen(options, rng)
            follow, fit = transfer_audit.forecast(agent, before, candidates[len(options) :])
            live = transfer_audit.score(agent.model, fit, follow)
            prior = agent.model._features(follow, fit[2])[0]
            m = np.concatenate([agent.last_menu[: len(options)], np.column_stack([np.ones(len(live)), prior, live])])
            selected = [agent.last_index]
            for count in EXTRA_PAIRS[1:]:
                selected.append(agent.rule.index(agent.history[None], m[None, : len(options) + 2 * count])[0])
            # Commit the predictions before any branch is scored.
            obs, rewards, failures = transfer_audit.branches(body, candidates)
            y = rewards.mean(axis=1)
            out.append(
                {
                    "selected": selected,
                    "returns": np.pad(y, (0, 129 - len(y))),
                    "failures": np.pad(failures, (0, 129 - len(y))),
                    "motors": body.motors,
                    "source": source,
                    "commands": generate.digest({"actions": candidates}),
                }
            )
        reward = body.step(issued, ticks=4)
        after = np.append(body.observation, reward)
        if step in CUTS and (rewards[selected[0], 0] != reward or not np.array_equal(obs[selected[0], 0], after[:-1])):
            raise ValueError("A branch changed the actual outcome")
        agent.observe(issued, after - before, before=before)
        before = after
        if step == CUTS[-1]:
            break
    return {k: np.stack([r[k] for r in out]) for k in out[0]}


def run(jobs):
    args = list(product(spec.PILOTS, spec.BODIES, audit.DELAYS))
    items = transfer_confirm.execute(replay, {i: i for i in args}, jobs)
    data = {
        k: np.stack([items[i][k] for i in args]).reshape(len(spec.PILOTS), len(spec.BODIES), 2, len(CUTS), *v.shape[1:])
        for k, v in items[args[0]].items()
    }
    verify(data)
    with OUTPUT.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, **data)
    OUTPUT.with_suffix(".tmp").replace(OUTPUT)


def verify(data):
    shape = (len(spec.PILOTS), len(spec.BODIES), 2, len(CUTS))
    for k, tail in (
        ("returns", (129,)),
        ("failures", (129,)),
        ("selected", (3,)),
        ("motors", ()),
        ("source", ()),
        ("commands", ()),
    ):
        if data[k].shape != shape + tail:
            raise ValueError("Incomplete paired sample")
    if (
        not np.isfinite(data["returns"]).all()
        or np.any(data["failures"] < 0)
        or data["selected"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid recorded command or reward")
    for pos, init in enumerate(spec.PILOTS):
        if not np.all(data["source"][pos] == spec.rank(init)[1]):
            raise ValueError("Unexpected predictor")
    widths = (19 + 2 * (np.array(CUTS) % 2))[:, None] + 2 * np.array(EXTRA_PAIRS)
    if np.any((data["selected"] < 0) | (data["selected"] >= widths)):
        raise ValueError("Unscored candidate")
    invalid = np.arange(129) >= widths[:, [-1]]
    if np.any(data["returns"][:, :, :, invalid]) or np.any(data["failures"][:, :, :, invalid]):
        raise ValueError("Nonzero padding")
    best = np.stack(
        [np.where(np.arange(129) < w[:, None], data["returns"], -np.inf).max(-1) for w in widths.T], axis=-1
    )
    actual = np.take_along_axis(data["returns"], data["selected"], axis=-1)
    return best, actual


def summary(data):
    best, actual = verify(data)
    groups = {"Main": slice(0, 7), "Transfer": slice(7, None)}
    groups.update({b: slice(i, i + 1) for i, b in enumerate(spec.BODIES)})
    out = {}
    for name, inds in groups.items():
        b, a = best[:, inds], actual[:, inds]
        out[name] = {
            "motors": np.unique(data["motors"][:, inds]).tolist(),
            "count": b[..., 0].size,
            "ranking": float((b[..., 0] - a[..., 0]).mean()),
            "options": (b - b[..., :1]).mean((0, 1, 2, 3)).tolist(),
            "gained": (a - a[..., :1]).mean((0, 1, 2, 3)).tolist(),
            "wins": int(((a[..., 2] - a[..., 0]).mean((1, 2, 3)) > 0).sum()),
            "opportunities": float(((b[..., 2] - b[..., 0]) > 1e-10).mean()),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.run:
        run(args.jobs)
    with np.load(OUTPUT, allow_pickle=False) as f:
        for k, r in summary(dict(f)).items():
            print(k, r)
