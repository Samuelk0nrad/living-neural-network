"""An inspectable packet stream for the first hidden reversal, reproduced by the installed controller."""

import numpy as np

from .. import timed_goals
from . import cohort, live_files, policy, preference, utility

KEY = "r12-changing"
FAMILY = "slide"
CYCLES = 250
TICKS = 2


def record(net, seed, cls):
    """Observe the controller before advancing physics. No counterfactual signal can enter the actor."""
    body = cls(FAMILY, seed)
    body.world.ticks = 1
    held = timed_goals._Held(body)
    live = live_files.Live(KEY, net, seed)
    live.connect(len(body.observation) + 1, body.motors)
    if not live.full or not live.online or not net.attention or live.paths or live.private:
        raise ValueError("Expected the installed full-rate goal controller")
    d = live.driver
    agent = d.agent
    sent, seen, signal, scores, change, weights, evidence = [], [], [], [], [], [], []
    feedback = 0.0
    for j in range(2 * CYCLES):
        before = agent.h.copy()
        reading = body.observation[None]
        command = d.middle(reading, [feedback]) if j % 2 else d.start(reading, [feedback], requests=[True])
        seen.append(agent.x[0].copy())
        signal.append(feedback)
        sent.append(command[0].copy())
        change.append(np.sqrt(np.mean((agent.h - before) ** 2, axis=(1, 3)))[0])
        weights.append(policy.softmax(agent.out[..., 7], 1)[0].T)
        evidence.append(agent.out[0, :, :, 0].T.copy())
        feedback = held.step(command[0], ticks=TICKS)
        scores.append(body.body.scores[-1])
    rows = {
        k: np.asarray(v)
        for k, v in {
            "x": seen,
            "r": signal,
            "u": sent,
            "actual": scores,
            "change": change,
            "weight": weights,
            "value": evidence,
        }.items()
    }
    np.testing.assert_array_equal(rows["u"], np.tanh((rows["weight"] * rows["value"]).sum(-1)))
    if not all(np.isfinite(v).all() for v in rows.values()):
        raise ValueError("Nonfinite recorded decision")
    return rows, np.asarray(body.body.scores)


def example():
    i = utility.FITS[0]
    spec = live_files.SPECS[KEY]
    seed = utility.seeds(i)[0]
    if spec["seed"] != i or spec["sha256"] != utility.identity("changing", i):
        raise ValueError("The live example must use the first published file")
    net = live_files.load(KEY, cohort.FOLDER)
    a, one = record(net, seed, timed_goals._Reversal)
    b, two = record(net, seed, preference.Previous)
    np.testing.assert_array_equal(np.stack((one, two)), preference.reversal_traces(net, "changing", seed, FAMILY))
    split = timed_goals.CUT // TICKS
    for k in a:
        # The changed goal first affects the reward after command 250.
        # Only packet 251 can communicate that reward to the next command.
        np.testing.assert_array_equal(a[k][: split + 1], b[k][: split + 1])
    np.testing.assert_array_equal(a["x"][split + 1], b["x"][split + 1])
    np.testing.assert_array_equal(a["r"][1:], a["actual"][:-1])
    if a["r"][split + 1] == b["r"][split + 1]:
        raise ValueError("Example no longer isolates the first feedback difference")

    def compact(row):
        return {k: x.astype(float).round(6).tolist() for k, x in row.items()}

    return {
        "body": "hidden-" + FAMILY,
        "model": KEY,
        "file": spec["sha256"],
        "fit": i,
        "seed": seed,
        "motor_count": a["u"].shape[1],
        "sensor_count": a["x"].shape[1],
        "width": net.width,
        "parameters": net.count,
        "ms": 40,
        "split": split,
        "current": compact(a),
        "old": compact(b),
    }
