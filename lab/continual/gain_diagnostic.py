"""Replay one wire-probe fit and compare both gain inputs on identical real histories."""

import argparse
import json
from copy import copy
from statistics import median

import numpy as np

from .context import ContextAgent
from .generalize import make_body
from .lifetime import STEPS, schedule, visit_body
from .results import read
from .units import UnitBody
from .wire_probe import INITS, fit


def gain_check(agent):
    """Reconstruct the original gain independently of the model's preprocessing."""
    memory = agent.memory
    if not np.all(memory[:, -1] == 1):
        raise ValueError("Expected eight completed opening actions before planning")
    values = memory[:, :-1].copy()
    if agent.model.mode == "reversed":
        values[:, -1] = values[::-1, -1].copy()
    values -= values[0].copy()
    std = values.std(axis=0)
    z = np.divide(values - values.mean(axis=0), std, out=np.zeros_like(values), where=std > 0)
    inputs = z[:, :-1] * z[:, -1:]
    w, b, out = agent.model.importance
    expected = 1 + np.tanh(np.tanh(inputs.T @ w + b) @ out)
    actual = agent.model.adjust(memory, agent.past)[-1][:, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    return inputs, actual


def diagnose(model, reference):
    """Use only the original policy's actions. The alternative never steps the body."""
    if model.mode != "reward" or reference["mode"] != "reward":
        raise ValueError("Expected the original reward-conditioned model and saved scores")
    alternative = model.diagnostic()
    rows, first = [], {}

    def observe(agent, before, action, random, reward, crashes):
        if random:
            return
        step = agent.learning.seen
        proposals = commands[step][2]
        other = copy(agent)
        other.model = alternative
        left, right = (a.forecasts(before, proposals, horizon=2).sum(axis=1) for a in (agent, other))
        np.testing.assert_array_equal(action, proposals[left.argmax()])
        (x, gain), (y, altered) = gain_check(agent), gain_check(other)
        margin = float(np.diff(np.sort(left)[-2:])[0])
        rows.append(
            {
                "input_change": float(abs(x - y).max()),
                "gain_change": float(abs(gain - altered).max()),
                "gain_min": float(gain.min()),
                "gain_max": float(gain.max()),
                "gain_span": float(np.ptp(gain)),
                "total_change": float(abs(left - right).max()),
                "margin": margin,
                "relative_span": float(np.ptp(left - right)) / margin if margin else None,
                "changed_order": not np.array_equal(left.argsort(), right.argsort()),
                "changed_command": not np.array_equal(action, proposals[right.argmax()]),
            }
        )
        if not first:
            first.update(
                seed=seed,
                body=record["body"],
                test=record.get("test", "native"),
                decision=step + 1,
                input_change=rows[-1]["input_change"],
                gain=gain.tolist(),
                reversed_gain=altered.tolist(),
            )

    records = reference["trials"] + reference["native"]
    for record in records:
        name, seed = record["body"], record["seed"]
        body = UnitBody(name, seed, record["test"]) if "test" in record else make_body(name, seed)
        commands = schedule(seed, 0, body.motors, STEPS, grid=False)
        agent = ContextAgent(model, "frozen", seed)
        result, _ = visit_body(agent, body, commands, horizon=2, reward=True, last_reward=0, observer=observe)
        if any(record[key] != value for key, value in result.items()):
            raise ValueError(f"Original trial did not reproduce for {name} {seed} {record.get('test', 'native')}")

    medians = ("input_change", "gain_change", "gain_span", "total_change", "margin")
    return {
        "init": reference["init"],
        "verified_visits": len(records),
        "plans": len(rows),
        "first": first,
        "gain_min": min(r["gain_min"] for r in rows),
        "gain_max": max(r["gain_max"] for r in rows),
        **{key + "_median": median(r[key] for r in rows) for key in medians},
        "max_relative_span": max((r["relative_span"] for r in rows if r["margin"]), default=None),
        "ties": sum(r["margin"] == 0 for r in rows),
        **{key: sum(r[key] for r in rows) for key in ("changed_order", "changed_command")},
        **{"changed_" + k: sum(r[k + "_change"] > 0 for r in rows) for k in ("input", "gain", "total")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=int, choices=INITS, default=90)
    init = parser.parse_args().init
    saved = next(r for r in read("wire-probe")["runs"] if r["init"] == init and r["mode"] == "reward")
    trained, _ = fit(init, "reward")
    print(json.dumps(diagnose(trained, saved), allow_nan=False, indent=2))
