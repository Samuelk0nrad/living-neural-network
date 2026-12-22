"""Show a matched 21-action decision by frozen controllers before the simulator reveals results."""

import numpy as np

from .. import motion_check
from ..attention import transfer_audit
from . import audit, live_files, selection

SEED = 44004
STEP = 32
BODY = "rover"
DRIVER = "r8-original"


def inspect(
    models,
    owner,
    body,
    seen,
    actions,
    menus,
    targets,
    recent_failure,
    actual_command,
    *,
    specs=live_files.SPECS,
    explain=None,
):
    menu, before = menus[0], seen[-1]
    if len(menu) != 21:
        raise ValueError("Expected 21 alternatives")
    forecasts = {}
    for key, net in models.items():
        agent = transfer_audit._restore(net, seen, actions)
        predicted, adjust = transfer_audit.forecast(agent, before, menu)
        rewards = transfer_audit.score(net, adjust, predicted)
        forecasts[key] = {
            "label": specs[key]["label"],
            "chosen": int(rewards.mean(1).argmax()),
            "rewards": rewards.tolist(),
            "movement": (predicted - before[:-1]).tolist(),
        }
        if explain is not None:
            forecasts[key]["adaptation"] = explain(agent, predicted, adjust)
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
    (row,) = paired(models, driver, SEED, DRIVER, live_files.INIT, live_files.PREDICTOR)
    return row


def paired(models, driver, seed, owner, init, model, *, body=BODY, steps=(STEP,), inspector=inspect):
    """Reuse the full recorded visit for every requested checkpoint, in both timings."""
    if not steps or tuple(sorted(set(steps))) != steps:
        raise ValueError("Expected ordered, distinct checkpoints")
    rows = [{"step": j, "seed": seed, "body": body, "driver": owner, "init": init, "model": model} for j in steps]
    for delay, field in zip(audit.DELAYS, ("trials", "delayed"), strict=True):
        visit, _, cells = transfer_audit.visit(
            models,
            owner,
            body,
            seed,
            delay,
            inspect=inspector,
            checks=tuple(j - 1 for j in steps),
            factory=motion_check.body,
        )
        (expected,) = [v for v in driver[field] if (v["seed"], v["body"]) == (seed, body)]
        if visit != expected:
            raise ValueError("The entire 20-second example must reproduce its original visit")
        for item, (measured, observers) in zip(rows, cells, strict=True):
            item[field] = {**measured, "observers": observers}
    return rows
