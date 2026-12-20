"""Paired first-encounter control for learning across independent bodies."""

from __future__ import annotations

from copy import deepcopy

from ..transfer.heldout import Trial
from .lifetime import schedule, visit_body


def progression(agent, seed, *, count=6, steps=200):
    """Compare a continuing learner with an isolated birth copy on each new arm.

    The supplied agent is the continuing learner. Its untouched birth copy is
    used independently for every fresh comparison. Each pair gets the same body
    seed and command schedule, including eight random warmup transitions.
    """
    if count < 1 or steps < 8:
        raise ValueError("count must be positive and steps must include the eight-command warmup")

    birth = deepcopy(agent)
    rows = []
    for visit in range(count):
        name = "arm" if (seed + visit) % 2 == 0 else "delayed_arm"
        body_seed = seed + 100_000 * visit
        draws = schedule(seed, visit, 2, steps, grid=True)
        draws = [
            (True if index < 8 else explore, command, candidates)
            for index, (explore, command, candidates) in enumerate(draws)
        ]
        options = {"horizon": 2, "reward": False, "last_reward": 0.0}

        carried_scores, _ = visit_body(agent, Trial(name, body_seed), draws, **options)
        fresh_scores, _ = visit_body(deepcopy(birth), Trial(name, body_seed), draws, **options)
        rows.append({"body": name, "seed": body_seed, "carried": carried_scores, "fresh": fresh_scores})
    return rows
