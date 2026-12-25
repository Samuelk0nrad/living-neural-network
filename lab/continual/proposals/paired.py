"""Audit proposal content and the deployed winner before feedback can change the next state."""

import argparse
import json
from itertools import product

import numpy as np

from .. import motion_check, proposal_sampling, timing_check
from ..attention import transfer_audit, transfer_confirm
from ..decisions import audit
from ..trust import generate
from . import controller, fit, policy, spec, visits

FOLDER = spec.CACHE / "paired"
FILE = spec.DATA / "paired.npz"
FIELDS = (
    "selected",
    "best",
    "predicted",
    "predicted_gain",
    "gain",
    "initial_best",
    "additional",
    "failed",
    "power",
    "saturated",
    "distinct",
    "probe_won",
)
SHAPE = (len(spec.FITS), len(spec.BODIES), 2, 8, len(audit.CHECKS), len(fit.CASES))
CONDITIONS = ("trials", "delayed")


def record(body, agents, step):
    options = np.stack([a.last_options for a in agents])
    k, m = options.shape[1:]
    selected = np.array([a.last_index for a in agents])
    menus = np.stack([a.last_menu for a in agents])
    driver = agents[0]
    history = np.broadcast_to(driver.history, (len(agents), *driver.history.shape))
    scores = driver.rule.scores(history, menus)[:, :k]
    if not np.array_equal(scores.argmax(1), selected):
        raise ValueError("Changed a decision during scoring")
    shared = policy.probe_indices(k)
    anchor = policy.ranked(driver.rule, history[:1], menus[:1, shared, 1:]).argmax()
    common = options[0, shared]
    for j, key in enumerate(fit.CASES[1:], 1):
        if key != "solo" and not np.array_equal(options[j, :9], common):
            raise ValueError("Wrong common probes")
    # Commit all methods, then score the union in isolated copies of the physical state.
    actions, reverse = np.unique(options.reshape(-1, m), axis=0, return_inverse=True)
    index = reverse.reshape(len(agents), k)
    afters, rewards, failures = transfer_audit.branches(body, actions)
    utility = rewards.mean(1)[index]
    out = []
    for i, case in enumerate(fit.CASES):
        j = selected[i]
        prefix = 1 if case == "solo" else 9
        if i == 0:
            anchor_index = shared[anchor]
            probe = j in shared
            extra = np.delete(options[0], shared, axis=0)
        else:
            anchor_index = 0 if case == "solo" else anchor
            probe = j < prefix
            extra = options[i, prefix:]
        out.append(
            (
                utility[i, j],
                utility[i].max(),
                scores[i, j],
                scores[i, j] - scores[i, anchor_index],
                utility[i, j] - utility[i, anchor_index],
                utility[0, shared].max(),
                not probe,
                failures[index[i, j]],
                np.mean(options[i, j] ** 2),
                np.mean(abs(extra) >= 0.99),
                len(np.unique(index[i])),
                j == anchor_index,
            )
        )
    issued = index[0, selected[0]]
    return (
        np.asarray(out),
        afters[issued, 0],
        rewards[issued, 0],
        generate.digest({"actions": options, "winner": selected}),
    )


def replay(init, name, seed, delay, *, cases=fit.CASES, measure=record):
    body = motion_check.body(name, seed)
    if delay:
        body = timing_check.Delay(body)
    before = np.append(body.observation, 0.0)
    agents = [controller.load(init, case)[0].make_agent(seed) for case in cases]
    driver = agents[0]
    for a in agents:
        a.connect(len(before), body.motors)
    cells, hashes, actual = [], [], []
    for t, base in enumerate(proposal_sampling.menus(seed, body.motors, "radius-square")):
        issued = driver.choose(before, base, horizon=2)
        if t in audit.CHECKS:
            for a in agents[1:]:
                # Force the complete, unmodified Rank prefix. These observers never act in this world.
                a.history = driver.history
                a.commands = driver.commands
                a.past = driver.past
                a.memory = driver.memory
                a.choose(before, base, horizon=2)
                a.pending = None
            values, x, r, h = measure(body, agents, t)
            hashes.append(h)
            cells.append(values)
        else:
            # Advance the independent noise streams as on a full visit.
            for a in agents[1:]:
                a.noise.uniform(-1, 1, (1, len(base) - (1 if a.case == "solo" else 9), body.motors))
        reward = body.step(issued, ticks=4)
        after = np.append(body.observation, reward)
        if t in audit.CHECKS and (r != reward or not np.array_equal(x, after[:-1])):
            raise ValueError("Counterfactual branch changed the real visit")
        driver.observe(issued, after - before, before=before)
        before = after
        actual.append(reward)
    ticks = np.repeat(actual, 4)
    return (
        np.stack(cells),
        np.asarray(hashes),
        np.array([np.mean(actual), np.mean(ticks[:250]), np.mean(ticks[500:]), body.crashes]),
    )


def identity(init, name):
    return json.dumps(
        [1, init, name, list(visits.P.seeds(init)), audit.CHECKS, [(k, fit.load(init, k)[1]) for k in fit.CASES]]
    )


def checked(path, init, name):
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    if str(d.pop("identity")) != identity(init, name) or str(d.pop("sha")) != generate.digest(d):
        raise ValueError("Changed paired measurements or weight identity")
    return d


def collect(init, name, resume):
    path = FOLDER / f"{init}-{name}.npz"
    if resume and path.exists():
        checked(path, init, name)
        return
    trials = [replay(init, name, s, d) for d, s in product(audit.DELAYS, visits.P.seeds(init))]
    data = {
        name_: np.stack(items).reshape(2, 8, *items[0].shape)
        for name_, items in zip(("values", "commands", "driver"), zip(*trials, strict=True), strict=True)
    }
    with path.with_suffix(".part").open("wb") as file:
        np.savez(file, **data, identity=np.array(identity(init, name)), sha=np.array(generate.digest(data)))
    path.with_suffix(".part").replace(path)


def assemble():
    blocks = [checked(FOLDER / f"{i}-{n}.npz", i, n) for i, n in product(spec.FITS, spec.BODIES)]
    arrays = {k: np.stack([b[k] for b in blocks]).reshape(*SHAPE[:2], *v.shape) for k, v in blocks[0].items()}
    arrays["identity"] = np.asarray([identity(i, n) for i, n in product(spec.FITS, spec.BODIES)])
    return arrays


def check(d, raw=None):
    if (
        d["values"].shape != (*SHAPE, len(FIELDS))
        or d["driver"].shape != (*SHAPE[:4], 4)
        or d["commands"].shape != SHAPE[:5]
        or not np.isfinite(d["values"]).all()
        or d["identity"].tolist() != [identity(i, n) for i, n in product(spec.FITS, spec.BODIES)]
    ):
        raise ValueError("Incomplete fixed histories or different methods")
    values = {k: d["values"][..., j] for j, k in enumerate(FIELDS)}
    if not np.all(values["initial_best"] == values["initial_best"][..., :1]):
        raise ValueError("The best common probe differs between experiments")
    if np.any(values["selected"] > values["best"]) or np.any(values["predicted_gain"] < -1e-12):
        raise ValueError("Impossible choice on fixed records")
    shared = [j for j, k in enumerate(fit.CASES) if k != "solo"]
    if (values["initial_best"][..., shared] > values["best"][..., shared]).any():
        raise ValueError("A retained probe is better than the recorded maximum")
    anchored = (values["selected"] - values["gain"])[..., shared]
    if not np.allclose(anchored, anchored[..., :1], atol=1e-13, rtol=0):
        raise ValueError("Different common probe")
    if raw is not None:
        for i, init in enumerate(spec.FITS):
            for j, name in enumerate(spec.BODIES):
                for di, field in enumerate(CONDITIONS):
                    rows = [r for r in raw["baseline", init][field] if r["body"] == name]
                    actual = np.array([[r[k] for k in ("mean", "early", "late", "crashes")] for r in rows])
                    if not np.array_equal(d["driver"][i, j, di], actual):
                        raise ValueError("The fixed records changed the baseline trajectory")
    return values


def read(raw=None):
    with np.load(FILE, allow_pickle=False) as f:
        return check(dict(f), raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.collect:
        FOLDER.mkdir(parents=True, exist_ok=True)
        transfer_confirm.execute(
            collect, {(i, n): (i, n, args.resume) for i, n in product(spec.FITS, spec.BODIES)}, args.jobs
        )
    if args.publish:
        d = assemble()
        check(d)
        with FILE.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **d)
        FILE.with_suffix(".part").replace(FILE)
    data = read(visits.read() if visits.ARCHIVE.exists() else None)
    for j, case in enumerate(fit.CASES):
        print(case, {k: float(v[:, :7, ..., j].mean()) for k, v in data.items()})
