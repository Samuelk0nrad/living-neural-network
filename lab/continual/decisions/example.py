"""Show one matched 21-action decision by six controllers before the simulator reveals results."""

import numpy as np

from ..attention import transfer_audit
from . import audit, live_files, selection

SEED = 44004
STEP = 32
BODY = "rover"
DRIVER = "r8-original"


def inspect(models, owner, body, seen, actions, menus, targets, recent_failure, actual_command):
    menu, before = menus[0], seen[-1]
    if len(menu) != 21 or len(actions) + 1 != STEP:
        raise ValueError("Expected the thirty-second decision with 21 alternatives")
    forecasts = {}
    for key, net in models.items():
        agent = transfer_audit._restore(net, seen, actions)
        predicted, adjust = transfer_audit.forecast(agent, before, menu)
        rewards = transfer_audit.score(net, adjust, predicted)
        forecasts[key] = {
            "label": live_files.SPECS[key]["label"],
            "chosen": int(rewards.mean(1).argmax()),
            "rewards": rewards.tolist(),
            "movement": (predicted - before[:-1]).tolist(),
        }
    chosen = forecasts[owner]["chosen"]
    if not np.array_equal(menu[chosen], actual_command):
        raise ValueError("The reconstructed driver chose another action")
    endpoints, rewards, _ = transfer_audit.branches(body, menu)
    shared = {
        "actions": menu.tolist(),
        "readings": before[:-1].tolist(),
        "rewards": rewards.tolist(),
        "best": int(rewards.mean(1).argmax()),
        "movement": (endpoints - before[:-1]).tolist(),
    }
    return shared, forecasts, endpoints[chosen, 0], rewards[chosen, 0]


def current():
    models = {k: live_files.load(k) for k in live_files.RECIPES}
    (driver,) = [row for row in selection.original_runs() if row["sha256"] == live_files.SPECS[DRIVER]["sha256"]]
    result = {
        "step": STEP,
        "seed": SEED,
        "body": BODY,
        "driver": DRIVER,
        "init": live_files.INIT,
        "model": live_files.PREDICTOR,
    }
    for delay, field in zip(audit.DELAYS, ("trials", "delayed"), strict=True):
        visit, _, [(measured, observers)] = transfer_audit.visit(
            models, DRIVER, BODY, SEED, delay, inspect=inspect, checks=(STEP - 1,)
        )
        (expected,) = [v for v in driver[field] if (v["seed"], v["body"]) == (SEED, BODY)]
        if visit != expected:
            raise ValueError("The entire 20-second example must reproduce its original visit")
        result[field] = {**measured, "observers": observers}
    return result
