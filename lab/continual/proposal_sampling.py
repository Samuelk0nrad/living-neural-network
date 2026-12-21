"""Change only command magnitudes on the six mixed-latency selection fits."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    demo,
    latency_selection,
    screen,
    selection,
    timing_check,
    transfer_check,
)
from .context import ContextAgent
from .lifetime import visit_body

ARCHIVES = screen.ROOT / "latency-selection"
DATA = Path(__file__).resolve().parents[2] / "research" / "round-6" / "data"
REFERENCE = DATA / "latency-selection.json"
OUTPUT = DATA / "proposal-sampling.json"
TICKS = 4
MODES = ("uniform", "square", "root", "radius-square", "radius-root", "flat-radius", "mixture")
CONDITIONS = ("trials", "delayed")


def transform(menu, mode):
    """Reuse the original random draws and their signs. No controller state enters the map."""
    if mode not in MODES:
        raise ValueError(f"Unknown proposal distribution {mode!r}")
    if mode == "uniform":
        return menu
    n = len(menu) // 2
    x = menu[1 : n + 1]
    if mode == "square":
        mapped = x * np.abs(x)
    elif mode == "root":
        mapped = np.copysign(np.sqrt(np.abs(x)), x)
    else:
        radius = np.max(np.abs(x), axis=1, keepdims=True)
        if mode == "radius-square":
            mapped = x * radius
        elif mode == "flat-radius":
            # Under independent uniform coordinates, P(max(abs(x)) <= r) = r**motors.
            mapped = x * radius ** (x.shape[1] - 1)
        else:
            outer = x / np.sqrt(np.where(radius == 0, 1, radius))
            mapped = outer
            if mode == "mixture":
                # One of each per triple. Leave an extra pair uniform in the 21-option menu.
                mapped[::3] = x[::3]
                mapped[1::3] = x[1::3] * radius[1::3]
    return np.concatenate((menu[:1], mapped, -mapped))


def menus(seed, motors, mode):
    for menu in command_interval.proposals(seed, motors, TICKS, "budget"):
        yield transform(menu, mode)


def visit(model, body, seed, mode):
    """Record command statistics after the choice. Never pass them back to the planner."""
    draws = [(False, menu[0], menu) for menu in menus(seed, body.motors, mode)]
    agent = ContextAgent(model, "frozen", seed)
    rewards, commands = [], []

    class Held:
        @property
        def observation(self):
            return body.observation

        @property
        def crashes(self):
            return body.crashes

        def step(self, action):
            return body.step(action, ticks=TICKS)

    def record(agent, before, action, random, reward, crashes):
        commands.append(action)
        rewards.append(reward)

    metrics, _ = visit_body(agent, Held(), draws, horizon=2, reward=True, last_reward=0, observer=record)
    window = np.repeat(rewards, TICKS)
    length = command_interval.DURATION
    result = {
        "mean": metrics["mean"],
        "early": float(window[: length // 4].mean()),
        "late": float(window[length // 2 :].mean()),
        "crashes": metrics["crashes"],
        "decisions": len(draws),
        "proposals": sum(len(menu) for _, _, menu in draws),
    }
    chosen = np.asarray(commands)
    return result, float(np.mean(chosen**2)), int(np.count_nonzero(~np.any(chosen, axis=1)))


def load(init, archives=ARCHIVES):
    latency_selection.seeds(init)
    model = demo.load(Path(archives) / f"ends-{TICKS}-{init}.npz", centered=True)
    if sum(w.size for w in model.weights) != 4058:
        raise ValueError("Unexpected parameter count")
    return selection.configure(model, transfer_check.CALIBRATION)


def encode(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()


def evaluate(init, mode, archives=ARCHIVES):
    seeds = latency_selection.seeds(init)
    if mode not in MODES:
        raise ValueError("Expected a prespecified proposal distribution")
    model = load(init, archives)
    row = {"init": init, "mode": mode}
    for key in CONDITIONS:
        trials, energy, zeros = [], [], []
        for name, seed in product(screen.BODIES, seeds):
            body = screen.body(name, seed)
            if key == "delayed":
                body = timing_check.Delay(body)
            result, power, count = visit(model, body, seed, mode)
            trials.append({"body": name, "seed": seed, **result})
            energy.append(power)
            zeros.append(count)
        row[key] = trials
        row[key + "_commands"] = {"power": float(np.mean(energy)), "zero": sum(zeros)}
    return row


def references():
    data = json.loads(REFERENCE.read_text())
    if (
        data["calibration"] != transfer_check.CALIBRATION
        or data["delay"] != timing_check.DELAY
        or data["duration"] != command_interval.DURATION
        or data["dt"] != DT
        or data["variants"]["ends"] != [1, 0, 1]
        or tuple(data["bodies"]) != screen.BODIES
        or data["lives"] != selection.LIVES
    ):
        raise ValueError("Selection inputs changed")
    runs = [r for r in data["runs"] if r["variant"] == "ends" and r["ticks"] == TICKS]
    if [r["init"] for r in runs] != list(selection.INITS) or any(r["updates"] != 8192 for r in runs):
        raise ValueError("Unexpected selection fits")
    return {r["init"]: r for r in runs}


def paired(data):
    """Validate all pairings and compare the uniform records with the original measurements."""
    refs = references()
    if (
        tuple(data["inits"]) != selection.INITS
        or tuple(data["bodies"]) != screen.BODIES
        or tuple(data["modes"]) != MODES
        or data["variant"] != "ends"
        or data["lives"] != selection.LIVES
        or data["duration"] != command_interval.DURATION
        or data["dt"] != DT
        or data["ticks"] != TICKS
        or data["delay"] != timing_check.DELAY
        or data["calibration"] != transfer_check.CALIBRATION
    ):
        raise ValueError("Unexpected selection protocol")
    runs = {}
    for row in data["runs"]:
        mode, i = row["mode"], row["init"]
        if (mode, i) in runs or mode not in MODES:
            raise ValueError("Unexpected or duplicate proposal run")
        for key in CONDITIONS:
            trials = row[key]
            if [(t["body"], t["seed"]) for t in trials] != list(product(screen.BODIES, latency_selection.seeds(i))):
                raise ValueError("Unpaired body or simulation seed")
            for t in trials:
                if t["decisions"] * TICKS != command_interval.DURATION or t["proposals"] != 5000:
                    raise ValueError("Changed duration or proposal count")
                if (
                    type(t["crashes"]) is not int
                    or t["crashes"] < 0
                    or (t["crashes"] and t["body"] not in transfer_check.FAILURES)
                ):
                    raise ValueError("Invalid failure count")
                if not all(-1 <= t[metric] <= 1 for metric in ("early", "mean", "late")):
                    raise ValueError("Invalid trial score")
            if mode == "uniform" and encode(trials) != encode(refs[i][key]):
                raise ValueError("Uniform control differs from the original selection runs")
        runs[mode, i] = row
    if set(runs) != set(product(MODES, selection.INITS)):
        raise ValueError("Incomplete proposal study")
    return runs


def summarize(data):
    """Return one condition at a time, keeping independent fit blocks and failures separate."""
    runs = paired(data)
    for mode, key in product(MODES, CONDITIONS):
        block = [runs[mode, i] for i in selection.INITS]
        trials = [r[key] for r in block]
        baseline = [runs["uniform", i][key] for i in selection.INITS]
        scores = np.asarray([[t["mean"] for t in row] for row in trials])
        diff = scores - np.asarray([[t["mean"] for t in row] for row in baseline])
        fit = diff.mean(axis=1)
        body = diff.reshape(len(fit), len(screen.BODIES), selection.LIVES).mean(axis=(0, 2))
        commands = [r[key + "_commands"] for r in block]
        yield {
            "mode": mode,
            "condition": key,
            "mean": float(scores.mean()),
            "gain": float(fit.mean()),
            "wins": int((diff > 0).sum()),
            "visits": int(diff.size),
            "fits": int((fit > 0).sum()),
            "by_fit": fit.tolist(),
            "by_body": dict(zip(screen.BODIES, body.tolist(), strict=True)),
            "failures": {
                name: sum(t["crashes"] for row in trials for t in row if t["body"] == name)
                for name in transfer_check.FAILURES
            },
            "power": float(np.mean([c["power"] for c in commands])),
            "zero": sum(c["zero"] for c in commands),
        }


def study(archives, jobs):
    refs = references()
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(evaluate, i, name, archives) for name, i in product(MODES, selection.INITS)]
        for future in tasks:
            row = future.result()
            results.append(row)
            means = []
            for key in CONDITIONS:
                if row["mode"] == "uniform" and encode(row[key]) != encode(refs[row["init"]][key]):
                    raise ValueError("Uniform control differs from the original selection runs")
                means.append(float(np.mean([t["mean"] for t in row[key]])))
            print(row["mode"], row["init"], *means, flush=True)
    return {
        "numpy": np.__version__,
        "inits": list(selection.INITS),
        "bodies": list(screen.BODIES),
        "lives": selection.LIVES,
        "duration": command_interval.DURATION,
        "dt": DT,
        "ticks": TICKS,
        "delay": timing_check.DELAY,
        "calibration": transfer_check.CALIBRATION,
        "variant": "ends",
        "modes": list(MODES),
        "runs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    data = study(args.archives, args.jobs)
    paired(data)
    encoded = encode(data)
    if args.check:
        if encoded != args.output.read_bytes():
            raise SystemExit("Results differ from the stored run")
        print("Reproduced all", len(encoded), "bytes")
    else:
        args.output.write_bytes(encoded)
