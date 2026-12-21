"""Show the ninth rover decision of fit 460, after eight measured outcomes."""

from copy import deepcopy
from itertools import islice

import numpy as np

from ..worlds.base import DT
from . import (
    candidates,
    command_interval,
    control_check,
    control_selection,
    demo,
    screen,
    selection,
    transfer_results,
)
from .context import ContextAgent


def current():
    """Replay the ninth rover decision. Fork only after the network commits."""
    init = control_check.INITS[0]
    seed = control_check.seeds(init).start
    family, ticks, variant, mode = control_check.CANDIDATE
    path = transfer_results.FOLDER / control_check.checkpoint(family, init)
    model = selection.configure(demo.load(path, centered=True), variant)
    body = screen.body("rover", seed)
    agent = ContextAgent(model, "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    menus = command_interval.proposals(seed, body.motors, ticks, "budget")
    draws = (control_selection.transform(values, mode) for values in menus)
    for options in islice(draws, model.history):
        command = agent.choose(before, options, horizon=2, reward=True)
        reward = body.step(command, ticks=ticks)
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
    proposals = next(draws)
    predictions = agent.forecasts(before, proposals, horizon=2)
    chosen = int(predictions.sum(axis=1).argmax())
    initial = deepcopy(body)
    observed = body.step(proposals[chosen], ticks=ticks)
    measured = candidates.evaluate_candidates(initial, proposals, ticks=ticks)
    if observed != measured[chosen, 0]:
        raise ValueError("A simulator fork failed to reproduce the selected command")
    return {
        "body": "rover",
        "model": "candidate",
        "ms": round(1000 * DT * ticks),
        "seed": seed,
        "file": path.name,
        "history": model.history,
        "step": model.history + 1,
        "parameters": sum(w.size for w in model.weights),
        "readings": before[:-1].tolist(),
        "next": body.observation.tolist(),
        "previous": float(before[-1]),
        "proposals": proposals.tolist(),
        "forecasts": predictions.tolist(),
        "chosen": chosen,
        "observed": float(observed),
        "alternatives": measured.tolist(),
        "gains": model.adjust(agent.memory, agent.past)[-1][:, 0].tolist(),
        "frozen": True,
    }
