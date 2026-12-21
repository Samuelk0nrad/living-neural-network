"""Audit rover motion and reward forecasts offline on the saved development visits."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from math import cos, sin
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    control_check,
    control_selection,
    demo,
    latency_selection,
    proposal_sampling,
    selection,
    timing_check,
)
from .context import ContextAgent
from .core import advance
from .rover import TRACK, Rover

CASES = {"candidate": control_check.CANDIDATE, "original": control_check.ORIGINAL}
CONDITIONS = ("trials", "delayed")
ARCHIVES = proposal_sampling.ARCHIVES
REFERENCE = proposal_sampling.DATA / "control-selection.json"
OUTPUT = proposal_sampling.DATA / "rover-diagnosis.json"
TAIL_TICKS = 20  # 400 ms from the decision, including the two held commands.
NEAR = 0.1


def record(model, body, seed, ticks, mode):
    """Run the unchanged controller to completion. Record copies only after each choice."""
    agent = ContextAgent(model, "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    snapshots, rewards = [], []
    for raw in command_interval.proposals(seed, body.motors, ticks, "budget"):
        menu = control_selection.transform(raw, mode)
        action = agent.choose(before, menu, horizon=2)
        snapshots.append((deepcopy(body), agent.past.copy(), agent.memory.copy(), before, menu, action, raw))
        reward = body.step(action, ticks=ticks)
        after = np.append(body.observation, reward)
        agent.observe(action, after - before, before=before)
        before = after
        rewards.append(reward)
    return snapshots, np.asarray(rewards)


def predict(model, past, memory, before, menu):
    """Replay the two held steps with one adjustment fitted to real past outcomes."""
    adjustment = model.adjust(memory, past)
    x = before[:-1]
    endpoints, scores = [], []
    for i in range(2):
        change = model.dynamics.predict(past, menu)
        x = x + change
        endpoints.append(x)
        scores.append(model.score(x, adjustment))
        if not i:
            past = advance(past, menu, change)
    return np.stack(endpoints, axis=1), np.stack(scores, axis=1), adjustment


def rover(body):
    return body.body if isinstance(body, timing_check.Delay) else body


def branches(body, menu, ticks):
    """Repeat each proposal twice from one snapshot. Coast to 400 ms under zero commands."""
    if ticks not in (4, 5) or menu.ndim != 2 or menu.shape[1] != 2 or not len(menu) or np.any(menu[0]):
        raise ValueError("Expected 80 or 100 ms and a two-wheel menu starting at neutral")
    n = len(menu)
    endpoints = np.empty((n, 2, 2))
    rewards = np.empty((n, TAIL_TICKS // ticks))
    headings = np.empty(n)
    for i, action in enumerate(menu):
        branch = deepcopy(body)
        for t in range(rewards.shape[1]):
            rewards[i, t] = branch.step(action if t < 2 else menu[0], ticks=ticks)
            if t < 2:
                endpoints[i, t] = branch.observation
            if t == 1:
                headings[i] = rover(branch)._heading
    return endpoints, rewards, headings


def geometry(body):
    """Offline grouping only. Either end can lead on a reversible differential drive."""
    robot = rover(body)
    dx, dy = robot.observation
    distance = np.hypot(dx, dy)
    bearing = np.arctan2(dy, dx)
    angle = bearing - robot._heading
    alignment = cos(angle)
    left, right = robot._speed
    forward = (left + right) / 2
    omega = (right - left) / TRACK
    # Hold the current goal direction fixed to isolate the effect of turning.
    return {
        "distance": distance,
        "bearing": bearing,
        "alignment": alignment,
        "speed": abs(forward),
        "approach": forward * alignment,
        "turn": np.sign(alignment) * sin(angle) * omega,
    }


def endpoint_score(x):
    """Instantaneous distance reward on the two endpoints, not an interval mean."""
    return (1 - 2 * np.tanh(np.linalg.norm(x, axis=-1) / 0.4)).mean(axis=1)


def audit(model, paired, snapshot, reward, ticks):
    body, past, memory, before, menu, action, raw = snapshot
    forecast, predicted, adjustment = predict(model, past, memory, before, menu)
    scores = predicted.mean(axis=1)
    pick = scores.argmax()
    if not np.array_equal(action, menu[pick]):
        raise RuntimeError("Forecast replay changed the recorded command")
    # This is deliberately off-clock for the other fit. A common prefix,
    # proposal set and physical continuation test the weights in isolation.
    paired_pick = predict(paired, past, memory, before, menu)[1].mean(axis=1).argmax()
    # Keep the direction draws fixed and score the original, unscaled menu
    # on the very same state. Only this extra shadow choice needs simulation.
    choices = menu
    shadow = pick
    if not np.array_equal(menu, raw):
        unscaled = predict(model, past, memory, before, raw)[1].mean(axis=1).argmax()
        choices = np.vstack((menu, raw[unscaled]))
        shadow = len(menu)
    actual, rewards, headings = branches(body, choices, ticks)
    if rewards[pick, 0] != reward:
        raise RuntimeError("Branch failed to reproduce the actual first reward")
    unscaled_gain = rewards[shadow, :2].mean() - rewards[pick, :2].mean()
    n = len(menu)
    actual, rewards = actual[:n], rewards[:n]
    values = rewards[:, :2].mean(axis=1)
    extended = rewards.mean(axis=1)
    best = values.max()
    truth = values.argmax()

    # Cross measured vs forecast motion with learned vs exact endpoint scoring.
    def rescore(offsets):
        return np.mean([model.score(offsets[:, i], adjustment) for i in range(2)], axis=0).argmax()

    exact_motion = rescore(actual)
    exact_coast = rescore(actual[:1] + (forecast - forecast[:1]))
    exact_effect = rescore(forecast[:1] + (actual - actual[:1]))
    exact_score = endpoint_score(forecast).argmax()
    both = endpoint_score(actual).argmax()
    # Subtract coasting under zero command, including wheel inertia and any queued action.
    effect = actual[pick, 1] - actual[0, 1]
    estimate = forecast[pick, 1] - forecast[0, 1]
    dot = effect @ estimate
    scale = np.linalg.norm(effect) * np.linalg.norm(estimate)
    state = geometry(body)
    direction = state.pop("bearing")
    aim = np.abs(np.cos(direction - headings))
    return {
        **state,
        "reward": reward,
        "active": int(pick != 0),
        "predicted_gain": scores[pick] - scores[0],
        "gain": values[pick] - values[0],
        "immediate": rewards[pick, 0] - rewards[0, 0],
        "predicted_immediate": predicted[pick, 0] - predicted[0, 0],
        "gap": best - values[pick],
        "paired_gap": best - values[paired_pick],
        "true_motion_gap": best - values[exact_motion],
        "true_coast_gap": best - values[exact_coast],
        "true_effect_gap": best - values[exact_effect],
        "true_score_gap": best - values[exact_score],
        "both_gap": best - values[both],
        "effect": np.linalg.norm(effect),
        "effect_error": np.linalg.norm(estimate - effect),
        "coast_error": np.linalg.norm(actual[0, 1] - forecast[0, 1]),
        "cosine": dot / scale if scale else np.nan,
        "aim": aim[pick] - aim[0],
        "paired_aim": aim[paired_pick] - aim[0],
        "unscaled_aim": aim[shadow] - aim[pick],
        "best_aim": aim[truth] - aim[0],
        "turn_room": aim[:n].max() - aim[0],
        "extended_gain": extended[pick] - extended[0],
        "extended_gap": extended.max() - extended[pick],
        "horizon_gap": extended.max() - extended[values >= best - 1e-12].max(),
        "unscaled_gain": unscaled_gain,
    }


def load(init, case, archives):
    latency_selection.seeds(init)
    family, ticks, variant, _ = CASES[case]
    base = demo.load(archives / f"{family}-{ticks}-{init}.npz", centered=True)
    return selection.configure(base, variant)


def measure(job):
    init, case, condition, archives = job
    draws = latency_selection.seeds(init)
    if condition not in CONDITIONS or case not in CASES:
        raise ValueError("Expected a development controller and ordinary or 40 ms conditions")
    _, ticks, _, mode = CASES[case]
    model = load(init, case, archives)
    paired = load(init, "candidate" if case == "original" else "original", archives)
    results = []
    for seed in draws:
        body = Rover(seed)
        if condition == "delayed":
            body = timing_check.Delay(body)
        snapshots, rewards = record(model, body, seed, ticks, mode)
        rows = [audit(model, paired, s, r, ticks) for s, r in zip(snapshots, rewards, strict=True)]
        results.append({k: np.array([row[k] for row in rows]) for k in rows[0]})
    return init, case, condition, {k: np.stack([r[k] for r in results]) for k in results[0]}


def verify(results):
    """Every real trajectory must match the development record before pooling decisions."""
    source = json.loads(REFERENCE.read_text())
    verified = set()
    for case, recipe in CASES.items():
        key = control_check.CHOSEN if case == "candidate" else "original"
        if source["cases"][key] != list(recipe):
            raise ValueError("Development recipe changed")
        for run in source["runs"]:
            if run["case"] != key:
                continue
            for condition in CONDITIONS:
                init = run["init"]
                rewards = results[init, case, condition]["reward"]
                expected = {r["seed"]: r for r in run[condition] if r["body"] == "rover"}
                verified.add((init, case, condition))
                for seed, row in zip(latency_selection.seeds(init), rewards, strict=True):
                    ticks = recipe[1]
                    series = np.repeat(row, ticks)
                    stats = {"mean": row.mean(), "early": series[:250].mean(), "late": series[500:].mean()}
                    changed = any(v != expected[seed][k] for k, v in stats.items())
                    if len(series) != command_interval.DURATION or changed:
                        raise ValueError("Development trajectory changed")
    if verified != set(product(selection.INITS, CASES, CONDITIONS)) or verified != set(results):
        raise ValueError("Missing or unexpected development visits")


def masks(data):
    """Descriptive slices only. No labels are available to the controllers."""
    out = data["distance"] >= NEAR
    axis = np.abs(data["alignment"])
    return {
        "all": np.ones_like(out),
        "near": ~out,
        "outside": out,
        "sideways": out & (axis < 0.5),
        "aligned": out & (axis >= 0.5),
        "approaching": out & (data["approach"] > 0.02),
        "receding": out & (data["approach"] < -0.02),
        "turning_in": out & (data["turn"] > 0.1),
        "turning_out": out & (data["turn"] < -0.1),
        "slow": out & (data["speed"] < 0.05),
        "moving": out & (data["speed"] >= 0.05),
    }


def average(values):
    return round(float(np.mean(values)), 7) if len(values) else None


def diagnostic(data, mask, full):
    fields = ["predicted_gain", "gain", "gap", "true_motion_gap", "true_score_gap", "true_effect_gap"]
    if full:
        fields.extend(
            (
                "reward",
                "immediate",
                "predicted_immediate",
                "paired_gap",
                "true_coast_gap",
                "both_gap",
                "effect",
                "effect_error",
                "coast_error",
                "aim",
                "paired_aim",
                "best_aim",
                "turn_room",
                "unscaled_gain",
                "unscaled_aim",
                "extended_gain",
                "extended_gap",
                "horizon_gap",
            )
        )
    valid = mask & np.isfinite(data["cosine"])
    return {
        "n": int(mask.sum()),
        "active": int(data["active"][mask].sum()),
        "below_zero_command": int((data["gain"][mask] < 0).sum()),
        "effect_cosine": average(data["cosine"][valid]),
        **{key: average(data[key][mask]) for key in fields},
    }


def summarize(results, case, condition):
    """Keep fit-level timing and approach errors, pool equal-duration visits for profiles."""
    rows = [results[i, case, condition] for i in selection.INITS]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    subset = masks(data)
    before = np.cumsum(subset["near"], axis=-1) == 0
    step = CASES[case][1] * DT
    first = before.sum(axis=-1) * step
    side = (before & subset["sideways"]).sum(axis=-1) * step
    fits = []
    for j, init in enumerate(selection.INITS):
        outside = subset["outside"][j]
        fits.append(
            {
                "init": init,
                "mean": average(data["reward"][j]),
                "first_s": average(first[j]),
                "side_before_s": average(side[j]),
                **{
                    key: average(data[key][j][outside])
                    for key in ("gap", "true_motion_gap", "true_effect_gap", "true_score_gap")
                },
            }
        )

    def side_seconds(angle):
        sideways = np.abs(data["alignment"]) < cos(np.deg2rad(angle))
        return average((before & sideways).sum(axis=-1) * step)

    return {
        "visits": int(first.size),
        "reached": int(subset["near"].any(axis=-1).sum()),
        "first_s": average(first),
        "side_before_s": average(side),
        "side_before_s_45": side_seconds(45),
        "side_before_s_75": side_seconds(75),
        "before_reward": average(data["reward"][before]),
        "after_reward": average(data["reward"][~before]),
        "fits": fits,
        "profiles": {
            key: diagnostic(data, mask, key in ("all", "near", "outside", "sideways", "aligned"))
            for key, mask in subset.items()
        },
    }


def report(results):
    verify(results)
    return {
        "numpy": np.__version__,
        "cases": CASES,
        "dt": DT,
        "delay_ticks": timing_check.DELAY,
        "coast_end_ticks": TAIL_TICKS,
        "near_m": NEAR,
        "seeds": {str(i): list(latency_selection.seeds(i)) for i in selection.INITS},
        **{d: {k: summarize(results, k, d) for k in CASES} for d in CONDITIONS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    jobs = product(selection.INITS, CASES, CONDITIONS, [args.archives])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = {(i, k, d): row for i, k, d, row in pool.map(measure, jobs)}
    data = report(results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(proposal_sampling.encode(data))
    for condition, case in product(CONDITIONS, CASES):
        result = data[condition][case]
        p = result["profiles"]
        print(
            condition,
            case,
            "reward",
            p["all"]["reward"],
            "first (s)",
            result["first_s"],
            "outside regret",
            p["outside"]["gap"],
            "with measured effects",
            p["outside"]["true_effect_gap"],
        )


if __name__ == "__main__":
    main()
