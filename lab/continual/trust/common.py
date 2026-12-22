"""Collect shared controller inputs separately from counterfactual evaluation targets."""

import argparse
import json
from itertools import product

import numpy as np

from .. import motion_check, proposal_sampling, timing_check
from ..attention import transfer_audit, transfer_confirm
from ..context import ContextAgent
from ..decisions import audit
from . import generate, scoring, spec, visits

FOLDER = spec.CACHE / "common"
P = visits.protocol(visits.BASELINES)


def replay(nets, name, seed, delay, checks=audit.CHECKS):
    body = motion_check.body(name, seed)
    if delay:
        body = timing_check.Delay(body)
    driver = scoring.Agent(nets["original"], scoring.Rule("original", {}), seed)
    other = ContextAgent(nets["fit-cross"], "frozen", seed) if "fit-cross" in nets else None
    agents = (driver, other) if other is not None else (driver,)
    before = np.append(body.observation, 0.0)
    for agent in agents:
        agent.connect(len(before), body.motors)
    rewards, cells = [], []
    for t, options in enumerate(proposal_sampling.menus(seed, body.motors, "radius-square")):
        action = driver.choose(before, options, horizon=2)
        if t in checks:
            # Commit the command and every input used by the observers before forking.
            cell = {"history": driver.history.copy(), "menu": driver.last_menu.copy(), "live": driver.last_index}
            if other is not None:
                cross = other.forecasts(before, options, horizon=2).mean(axis=1)
                cell["cross"] = int(cross.argmax())
            afters, returns, failures = transfer_audit.branches(body, options)
            cost = returns.mean(1)
            cell["rewards"] = np.pad(cost, (0, spec.WIDTH - len(cost)))
            cell["failures"] = np.pad(failures, (0, spec.WIDTH - len(cost)))
            cells.append(cell)
        reward = body.step(action, ticks=4)
        after = np.append(body.observation, reward)
        if t in checks:
            j = driver.last_index
            if reward != returns[j, 0] or not np.array_equal(after[:-1], afters[j, 0]):
                raise ValueError("A simulated alternative changed the driver's next observation")
        for agent in agents:
            agent.observe(action, after - before, before=before)
        before = after
        rewards.append(reward)
    ticks = np.repeat(rewards, 4)
    if len(rewards) != 250 or len(cells) != len(checks):
        raise ValueError("The fixed visit budget changed")
    result = {
        "mean": float(np.mean(rewards)),
        "early": float(ticks[:250].mean()),
        "late": float(ticks[500:].mean()),
        "crashes": body.crashes,
        "decisions": len(rewards),
    }
    return cells, result


def verified(init, name, seed, delay, actual, *, folder=visits.FOLDER):
    file = folder / f"original-{init}-{seed}.json"
    doc = json.loads(file.read_text())
    field = "delayed" if delay else "trials"
    original = next(row for row in doc[field] if row["body"] == name)
    if original != {"body": name, "seed": seed, "proposals": 5000, **actual}:
        raise ValueError(f"Visit mismatch for {init}, {name}, {seed}, {delay}")


def collect(init, name, resume):
    path = FOLDER / f"{init}-{name}.npz"
    nets, hashes = {}, {}
    for case in spec.SOURCES:
        nets[case], hashes[case] = spec.base(init, case)
    identity = json.dumps([init, name, list(P.seeds(init)), hashes, audit.DELAYS, audit.CHECKS])
    if resume and path.exists():
        with np.load(path) as arrays:
            if str(arrays["identity"]) != identity:
                raise ValueError("Unexpected older visit cache")
        return
    rows = []
    for delay, seed in product(audit.DELAYS, P.seeds(init)):
        cells, stats = replay(nets, name, seed, delay)
        verified(init, name, seed, delay, stats)
        rows.extend(cells)
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, identity=np.array(identity), sha256=np.array(generate.digest(data)), **data)
    path.with_suffix(".part").replace(path)


def load(init):
    files = []
    hashes = {k: spec.base(init, k)[1] for k in spec.SOURCES}
    for name in P.BODIES:
        with np.load(FOLDER / f"{init}-{name}.npz", allow_pickle=False) as store:
            data = dict(store)
        metadata = str(data.pop("identity"))
        if metadata != json.dumps([init, name, list(P.seeds(init)), hashes, audit.DELAYS, audit.CHECKS]):
            raise ValueError("Unexpected identity or data order")
        if str(data.pop("sha256")) != generate.digest(data) or len(data["live"]) != 128:
            raise ValueError("Incomplete or corrupt common histories")
        files.append(data)
    result = {k: np.concatenate([r[k] for r in files]) for k in files[0]}
    menu = result["menu"]
    if not np.array_equal(scoring.choose(menu, scoring.endpoints(menu)[1]), result["live"]):
        raise ValueError("Cannot reproduce driver choices from the stored forecasts")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inits", nargs="+", type=int, default=spec.FITS, choices=spec.FITS)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = {(i, b): (i, b, args.resume) for i, b in product(args.inits, P.BODIES)}
    transfer_confirm.execute(collect, jobs, args.jobs)
